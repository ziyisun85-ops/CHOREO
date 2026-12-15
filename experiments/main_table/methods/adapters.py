"""Formal CHOREO adapter and explicit N/A adapters for blocked baselines."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Mapping

from experiments.main_table.methods.base import LanguageToMotionMethod, MethodExecutionResult


ROOT = Path(__file__).resolve().parents[3]
RESOURCE_MARKERS = ("memoryerror", "bad allocation", "paging file", "cuda out of memory")


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if type(value).__module__.startswith("numpy"):
        return value.tolist() if hasattr(value, "tolist") else value.item()
    if isinstance(value, Path):
        return str(value)
    return value


class _AdaptivePairRegistry:
    """Keep official pair specs; let the existing planner handle unseen pairs."""

    def __init__(self, base: Any, spec_type: Any) -> None:
        self.base = base
        self.spec_type = spec_type
        self.specs = base.specs
        self.fallback_pairs: set[tuple[str, str]] = set()

    def get(self, from_skill: str, to_skill: str) -> Any:
        try:
            return self.base.get(from_skill, to_skill)
        except KeyError:
            self.fallback_pairs.add((from_skill, to_skill))
            return self.spec_type(
                from_skill=from_skill,
                to_skill=to_skill,
                mode="interpolation",
                reason="adaptive_planner_unseen_pair_fallback",
            )


class ChoreoMethod(LanguageToMotionMethod):
    """Prompt -> TaskPlanAgent -> resolver -> runtime -> frozen GMT."""

    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.registry: Any = None
        self.resolver: Any = None
        self.runner: Any = None
        self.orchestrator: Any = None
        self.agent: Any = None
        self.initial_state: Any = None
        self.robot_state_type: Any = None
        self.plan_cache: dict[str, Any] = {}
        self.plan_cache_path: Path | None = None
        self.seed = 0

    def prepare(self, config: Mapping[str, Any]) -> None:
        import yaml
        from execution_runtime.orchestrator import HarnessOrchestrator
        from execution_runtime.robot_state import RobotState
        from execution_runtime.skill_resolver import SkillResolver
        from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
        from execution_runtime.transition.registry import TransitionRegistry, TransitionSpec
        from task_plan.agent import TaskPlanAgent
        from task_plan.planner import RealLLMPlanner
        from task_plan.skill_registry import SkillRegistry
        from task_plan.skill_plan import SkillPlan, SkillPlanItem

        self.config = dict(config)
        self.robot_state_type = RobotState
        harness_path = ROOT / self.config.get("harness_config", "configs/harness.yaml")
        harness = yaml.safe_load(harness_path.read_text(encoding="utf-8"))
        harness["runtime"]["output_root"] = str(
            ROOT / self.config.get("runtime_output_root", "experiments/main_table/outputs/choreo/runtime")
        )
        harness["runtime"]["stop_on_failure"] = True
        self.registry = SkillRegistry.from_yaml(ROOT / self.config.get("skills_config", "configs/skills.yaml"))
        transitions = _AdaptivePairRegistry(
            TransitionRegistry.from_yaml(
                ROOT / self.config.get("transitions_config", "configs/transitions.yaml")
            ),
            TransitionSpec,
        )
        self.resolver = SkillResolver(library_root=harness["skill"]["library_root"])
        planner = RealLLMPlanner(
            repo_root=ROOT,
            timeout=float(self.config.get("planner_timeout_s", 60.0)),
        )
        self.agent = TaskPlanAgent(
            planner,
            self.registry,
            generate_missing=False,
        )
        cache_path = self.config.get("plan_cache_path")
        if cache_path:
            self.plan_cache_path = ROOT / cache_path
            self.plan_cache_path.parent.mkdir(parents=True, exist_ok=True)
            if self.plan_cache_path.exists():
                for line in self.plan_cache_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    cached = json.loads(line)
                    plan = cached["plan"]
                    self.plan_cache[cached["prompt"]] = SkillPlan(
                        task_id=plan["task_id"],
                        sequence=[SkillPlanItem(**item) for item in plan["sequence"]],
                    )
        self.runner = GMTTrackingRunner(
            gmt_root=ROOT / harness["gmt"]["root"],
            robot=harness["gmt"].get("robot", "g1"),
            device=self.config.get("device", harness["gmt"].get("device", "auto")),
            model_path=ROOT / harness["gmt"]["model_path"],
            policy_path=ROOT / harness["gmt"]["policy_path"],
            fall_config=harness.get("fall_detection"),
            render=bool(self.config.get("render", False)),
        )
        self.orchestrator = HarnessOrchestrator(
            runner=self.runner,
            skill_registry=self.registry,
            transition_registry=transitions,
            motion_adapter=None,
            config=harness,
        )

    def reset(self, seed: int, initial_state: Any) -> None:
        if self.runner is None:
            raise RuntimeError("prepare() must be called before reset()")
        import numpy as np

        self.seed = int(seed)
        random.seed(self.seed)
        np.random.seed(self.seed & 0xFFFFFFFF)
        self.runner.initialize()
        if self.initial_state is None:
            state = self.runner.get_robot_state()
            self.initial_state = self.robot_state_type(**{
                field.name: getattr(state, field.name).copy()
                for field in dataclasses.fields(self.robot_state_type)
            })
        state = (
            initial_state
            if isinstance(initial_state, self.robot_state_type)
            else self.initial_state
        )
        self.runner.reset_to_robot_state(state)

    def execute_prompt(self, prompt: str) -> MethodExecutionResult:
        if not all((self.agent, self.registry, self.resolver, self.orchestrator)):
            raise RuntimeError("prepare() must be called before execute_prompt()")
        started = time.perf_counter()
        cache_enabled = bool(self.config.get("cache_temperature_zero_plans", False))
        cache_hit = cache_enabled and prompt in self.plan_cache
        plan = self.plan_cache[prompt] if cache_hit else self.agent.plan(prompt)
        if cache_enabled and not cache_hit:
            self.plan_cache[prompt] = plan
            if self.plan_cache_path is not None:
                with self.plan_cache_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(
                        {"prompt": prompt, "plan": dataclasses.asdict(plan)},
                        separators=(",", ":"),
                    ) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
        predicted = [item.action_id for item in plan.sequence]
        try:
            self.resolver.ensure_available(
                skill_registry=self.registry,
                skill_plan=plan,
                transition_registry=self.orchestrator.transition_registry,
                config=self.orchestrator.config,
            )
            results = self.orchestrator.execute(plan)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            category = (
                "resource_failure"
                if any(marker in message.lower() for marker in RESOURCE_MARKERS)
                else "runtime_failure"
            )
            return MethodExecutionResult(
                method="choreo",
                prompt=prompt,
                task_id=plan.task_id,
                predicted_action_ids=predicted,
                semantic_events=[{"planned_action_ids": predicted}],
                termination_reason=category,
                wall_time_s=time.perf_counter() - started,
                method_log={
                    "failure_category": category,
                    "failure_message": message,
                    "planner_cache_hit": cache_hit,
                    "adaptive_fallback_pairs": sorted(
                        self.orchestrator.transition_registry.fallback_pairs
                    ),
                    "test_time_gradient_updates": 0,
                },
            )
        skill_positions = [
            (index, item)
            for index, item in enumerate(results)
            if item.segment_type == "skill" and item.action_id
        ]
        skills = [item for _, item in skill_positions]
        action_events = [
            {
                "action_id": item.action_id,
                "asset_id": item.asset_id,
                "success": bool(item.success),
                "stable": bool(item.success) and item.failed_reason not in {"fall_detected", "persistent_fall"},
                "duration_s": float(item.num_frames) / float(self.orchestrator.reference_fps),
                "finite_state": not bool((item.diagnostics or {}).get("nonfinite_state", False)),
                "execution_complete": bool(item.success),
                "persistent_fall": item.failed_reason in {"fall_detected", "persistent_fall"},
                "diagnostics": _plain(item.diagnostics or {}),
            }
            for item in skills
        ]
        transition_events = []
        for boundary in range(max(0, len(predicted) - 1)):
            if boundary + 1 < len(skill_positions):
                left = skill_positions[boundary][0]
                right, target = skill_positions[boundary + 1]
                between = [
                    item
                    for item in results[left + 1:right]
                    if item.segment_type in {"transition", "bridge", "recovery"}
                ]
                successful = all(item.success for item in between) and bool(target.success)
                stable = successful and all(
                    item.failed_reason not in {"fall_detected", "persistent_fall"}
                    for item in [*between, target]
                )
                transition_events.append({
                    "success": successful,
                    "stable": stable,
                    "target_action_id": target.action_id,
                    "target_correct": target.action_id == predicted[boundary + 1],
                    "latency_s": sum(float(item.num_frames) for item in between)
                    / float(self.orchestrator.reference_fps),
                    "sustain_s": action_events[boundary + 1]["duration_s"] if target.success else 0.0,
                    "diagnostics": [_plain(item.diagnostics or {}) for item in between],
                    "transition_plan": [_plain(item.transition_plan or {}) for item in between],
                })
            else:
                transition_events.append({
                    "success": False,
                    "stable": False,
                    "target_action_id": None,
                    "target_correct": False,
                    "latency_s": float(self.config.get("max_switch_latency_s", 2.0)) + 1e-6,
                    "sustain_s": 0.0,
                    "diagnostics": [{"reason": "target_action_not_reached"}],
                    "transition_plan": [],
                })
        runtime_events = _plain(self.orchestrator.runtime_events)
        fall_events = [
            event for event in runtime_events
            if "fall" in str(event.get("event_type") or event.get("type") or event.get("name") or "").lower()
        ]
        fall_events.extend(
            {"action_id": item.action_id, "reason": item.failed_reason}
            for item in skills
            if item.failed_reason in {"fall_detected", "persistent_fall"}
        )
        failed = next((item.failed_reason or "runtime_failure" for item in results if not item.success), None)
        return MethodExecutionResult(
            method="choreo",
            prompt=prompt,
            task_id=plan.task_id,
            predicted_action_ids=predicted,
            executed_action_ids=[str(item.action_id) for item in skills],
            asset_ids=[str(item.asset_id) for item in skills if item.asset_id],
            semantic_events=[{"planned_action_ids": predicted}],
            action_events=action_events,
            transition_events=transition_events,
            runtime_events=runtime_events,
            fall_events=_plain(fall_events),
            termination_reason=failed or "completed",
            simulated_time_s=sum(float(item.num_frames) for item in results) / float(self.orchestrator.reference_fps),
            wall_time_s=time.perf_counter() - started,
            frame_log=[],
            method_log={
                "seed": self.seed,
                "asset_selections": _plain(self.orchestrator.asset_selections),
                "transition_diagnostics": _plain(self.orchestrator.transition_diagnostics),
                "recovery_events": _plain(self.orchestrator.recovery_events),
                "adaptive_fallback_pairs": sorted(
                    self.orchestrator.transition_registry.fallback_pairs
                ),
                "planner_cache_hit": cache_hit,
                "planner_thinking_mode": self.agent.planner.thinking_mode,
                "test_time_gradient_updates": 0,
            },
        )

    def close(self) -> None:
        if self.orchestrator is not None:
            self.orchestrator.close()


def _split_omg_prompt(prompt: str) -> list[str]:
    """Split benchmark sequence syntax without splitting actions containing 'and then'."""
    return [part.strip().rstrip(".") for part in re.split(r",\s*then\s+", prompt, flags=re.IGNORECASE)]


class OmgMethod(LanguageToMotionMethod):
    """Official OMG 50M planner + HoloMotion v1.3.2 + frozen official evaluator."""

    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.planner: Any = None
        self.runner: Any = None
        self.motion_encoder: Any = None
        self.kinematics: Any = None
        self.label_embeddings: Any = None
        self.labels: list[str] = []
        self.seed_qpos: Any = None
        self.seed_fps = 30.0
        self.seed = 0
        self.output_root: Path | None = None

    def prepare(self, config: Mapping[str, Any]) -> None:
        import numpy as np
        import torch
        from omg.benchmarks.evaluator.motion_encoder import MotionEncoder
        from omg.pipeline import OnnxDiffusionPlanner
        from omg.robots.g1.kinematics import G1Kinematics
        from omg.tracking.holomotion.io import load_reference_motion
        from omg.tracking.holomotion.runner import HoloMotionRolloutRunner

        self.config = dict(config)
        diffusion = ROOT / self.config.get(
            "omg_diffusion_onnx",
            "external_baselines/omg/models/generation/onnx/50m/last_denoiser_step.onnx",
        )
        holomotion = ROOT / self.config.get(
            "omg_holomotion_onnx",
            "external_baselines/omg/models/holomotion/motion_tracking/model.onnx",
        )
        t5_base = ROOT / self.config.get(
            "omg_t5_base",
            "external_baselines/omg/models/t5-base-local",
        )
        evaluator_path = ROOT / self.config.get(
            "omg_evaluator_checkpoint",
            "external_baselines/omg/evaluator/step_004000.pt",
        )
        label_cache_path = ROOT / self.config.get(
            "omg_label_embeddings",
            "external_baselines/omg/evaluator/table1_label_embeddings.pt",
        )
        kinematics_path = ROOT / self.config.get(
            "omg_kinematics",
            "external_baselines/omg/assets/robots/g1/g1_kinematics.json",
        )
        reference = load_reference_motion(
            ROOT / self.config.get(
                "omg_seed_motion",
                "experiments/main_table/inputs/omg_seed_default.npz",
            )
        )
        self.seed_qpos = reference.qpos_36
        self.seed_fps = float(reference.fps)
        self.output_root = ROOT / self.config.get(
            "runtime_output_root",
            "experiments/main_table/outputs/omg/runtime",
        )
        self.output_root.mkdir(parents=True, exist_ok=True)

        self.planner = OnnxDiffusionPlanner(
            diffusion,
            providers=["CUDAExecutionProvider"],
            text_encoder_model=str(t5_base),
            torch_device="cpu",
            seed=0,
            compile_history_encoder=False,
            dit_cache=False,
        )
        self.runner = HoloMotionRolloutRunner(
            holomotion_onnx=holomotion,
            providers="CUDAExecutionProvider",
            target_fps=50.0,
            video=False,
        )

        checkpoint = torch.load(evaluator_path, map_location="cpu", weights_only=False)
        evaluator_config = checkpoint["config"]
        self.motion_encoder = MotionEncoder(
            input_dim=90,
            movement_dim=int(evaluator_config["movement_dim"]),
            hidden_dim=int(evaluator_config["hidden_dim"]),
            output_dim=int(evaluator_config["embedding_dim"]),
            movement_mode=str(evaluator_config["movement_mode"]),
            temporal_kind=str(evaluator_config["temporal_kind"]),
            num_layers=int(evaluator_config["num_layers"]),
            num_heads=int(evaluator_config["num_heads"]),
            mlp_ratio=float(evaluator_config["mlp_ratio"]),
            dropout=float(evaluator_config["dropout"]),
        )
        self.motion_encoder.load_state_dict(checkpoint["motion_encoder"], strict=True)
        self.motion_encoder.to("cuda").eval()
        self.kinematics = G1Kinematics(kinematics_path=kinematics_path).to("cuda")

        label_cache = torch.load(label_cache_path, map_location="cpu", weights_only=False)
        if label_cache.get("checkpoint_step") != int(checkpoint["step"]):
            raise ValueError("OMG Table 1 label cache does not match the evaluator checkpoint")
        self.labels = [str(label) for label in label_cache["labels"]]
        if len(self.labels) != 100 or len(set(self.labels)) != 100:
            raise ValueError("OMG Table 1 evaluator requires exactly 100 unique canonical labels")
        self.label_embeddings = label_cache["embeddings"].float().to("cuda")
        if tuple(self.label_embeddings.shape) != (100, int(evaluator_config["embedding_dim"])):
            raise ValueError(f"unexpected OMG label embedding shape: {tuple(self.label_embeddings.shape)}")
        if not torch.isfinite(self.label_embeddings).all():
            raise ValueError("OMG label embeddings contain non-finite values")
        self.label_embeddings = torch.nn.functional.normalize(self.label_embeddings, dim=-1)
        del checkpoint, label_cache
        np.set_printoptions(precision=6, suppress=True)

    def reset(self, seed: int, initial_state: Any) -> None:
        if self.planner is None or self.runner is None:
            raise RuntimeError("prepare() must be called before reset()")
        import numpy as np
        import torch

        self.seed = int(seed)
        random.seed(self.seed)
        np.random.seed(self.seed & 0xFFFFFFFF)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.planner.rng = np.random.default_rng(self.seed)
        self.runner.clear_rollout_buffers(reset_initialized=True)

    def _classify(self, qpos_36: Any) -> tuple[str, float]:
        import torch
        from omg.benchmarks.evaluator.representation import canonical_body_positions_from_qpos

        qpos = torch.as_tensor(qpos_36, dtype=torch.float32, device="cuda").unsqueeze(0)
        with torch.inference_mode():
            body_pos = canonical_body_positions_from_qpos(qpos, self.kinematics)
            motion_embedding = self.motion_encoder(body_pos)
            scores = motion_embedding @ self.label_embeddings.T
        score, index = scores[0].max(dim=0)
        score_value = float(score.item())
        threshold = float(self.config.get("omg_motion_label_min_cosine", 0.0))
        return (self.labels[int(index.item())] if score_value >= threshold else "__unsupported__"), score_value

    @staticmethod
    def _persistent_fall(qpos_36: Any, frames: int = 5) -> tuple[bool, int]:
        import numpy as np

        qpos = np.asarray(qpos_36, dtype=np.float64)
        quat = qpos[:, 3:7]
        quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-9)
        up_z = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
        fallen = (qpos[:, 2] < 0.20) | (up_z < -0.5)
        consecutive = maximum = 0
        for value in fallen:
            consecutive = consecutive + 1 if bool(value) else 0
            maximum = max(maximum, consecutive)
        return maximum >= int(frames), maximum

    def execute_prompt(self, prompt: str) -> MethodExecutionResult:
        if any(item is None for item in (self.planner, self.runner, self.motion_encoder, self.kinematics)):
            raise RuntimeError("prepare() must be called before execute_prompt()")
        import numpy as np

        started = time.perf_counter()
        clauses = _split_omg_prompt(prompt)
        current_seed = np.asarray(self.seed_qpos, dtype=np.float32)
        plans = []
        planning_events = []
        for clause in clauses:
            plan_started = time.perf_counter()
            plan = self.planner.plan(
                seed_qpos_36=current_seed,
                text=clause,
                fps=self.seed_fps,
                num_frames=self.planner.sequence_length,
            )
            plans.append(plan)
            planning_events.append({
                "clause": clause,
                "wall_time_s": time.perf_counter() - plan_started,
                "timing_ms": _plain(plan.metadata.get("timing_ms", {})),
            })
            current_seed = np.concatenate([current_seed, plan.qpos_36], axis=0)[
                -self.planner.num_prev_states:
            ].astype(np.float32, copy=False)

        executed_segments = []
        action_events = []
        fall_events = []
        tracker_started = time.perf_counter()
        for index, (clause, plan) in enumerate(zip(clauses, plans)):
            chunk = self.runner.run_reference_chunk(
                plan.qpos_36,
                reference_fps=plan.fps,
                plan_id=index,
                plan_start=0,
                overlay_text=clause,
            )
            executed = np.asarray(chunk.qpos_36, dtype=np.float32)
            executed_segments.append(executed)
            finite = bool(
                np.isfinite(executed).all()
                and np.isfinite(plan.qpos_36).all()
                and np.isfinite(np.asarray(self.runner.actions[-chunk.frames:])).all()
            )
            persistent_fall, fall_frames = self._persistent_fall(
                executed,
                frames=int(self.config.get("persistent_fall_frames", 5)),
            )
            if persistent_fall:
                fall_events.append({
                    "event_type": "persistent_fall",
                    "persistent": True,
                    "consecutive_frames": fall_frames,
                    "segment_index": index,
                })
            action_events.append({
                "stable": finite and not persistent_fall,
                "duration_s": float(plan.qpos_36.shape[0]) / float(plan.fps),
                "finite_state": finite,
                "execution_complete": int(chunk.frames) > 0,
                "persistent_fall": persistent_fall,
                "tracker_frames": int(chunk.frames),
                "minimum_root_height_m": float(executed[:, 2].min()),
            })
        tracker_seconds = time.perf_counter() - tracker_started

        predictions = []
        scores = []
        for plan in plans:
            label, score = self._classify(plan.qpos_36)
            predictions.append(label)
            scores.append(score)
        for event, label in zip(action_events, predictions):
            event["action_id"] = label
        transitions = [
            {
                "success": action_events[index + 1]["execution_complete"],
                "stable": action_events[index + 1]["stable"],
                "target_action_id": predictions[index + 1],
                "target_correct": True,
                "latency_s": 0.0,
                "sustain_s": action_events[index + 1]["duration_s"],
            }
            for index in range(len(predictions) - 1)
        ]

        reference_qpos = np.concatenate([plan.qpos_36 for plan in plans], axis=0)
        executed_qpos = np.concatenate(executed_segments, axis=0)
        output_key = hashlib.sha256(f"{self.seed}\n{prompt}".encode("utf-8")).hexdigest()[:20]
        output_path = self.output_root / f"{output_key}.npz"
        np.savez_compressed(
            output_path,
            reference_qpos_36=reference_qpos,
            executed_qpos_36=executed_qpos,
            reference_fps=np.asarray([self.seed_fps], dtype=np.float32),
            tracker_fps=np.asarray([50.0], dtype=np.float32),
            clauses=np.asarray(clauses),
            predicted_action_ids=np.asarray(predictions),
            evaluator_scores=np.asarray(scores, dtype=np.float32),
        )
        return MethodExecutionResult(
            method="omg",
            prompt=prompt,
            predicted_action_ids=predictions,
            executed_action_ids=predictions,
            asset_ids=[str(output_path.relative_to(ROOT))],
            semantic_events=[
                {"clause": clause, "predicted_action_id": label, "cosine": score}
                for clause, label, score in zip(clauses, predictions, scores)
            ],
            action_events=action_events,
            transition_events=transitions,
            fall_events=fall_events,
            termination_reason="completed",
            simulated_time_s=sum(event["duration_s"] for event in action_events),
            wall_time_s=time.perf_counter() - started,
            method_log={
                "seed": self.seed,
                "prompt_clauses": clauses,
                "planning_events": planning_events,
                "tracker_wall_time_s": tracker_seconds,
                "motion_evaluator_checkpoint": "external_baselines/omg/evaluator/step_004000.pt",
                "motion_evaluator_label_cache": "external_baselines/omg/evaluator/table1_label_embeddings.pt",
                "motion_evaluator_input": "60-frame body_pos_local",
                "motion_evaluator_min_cosine": float(self.config.get("omg_motion_label_min_cosine", 0.0)),
                "official_repository_commit": "61e196010b332acbace223b2c449e25f454ea0a3",
                "holomotion_revision": "ad1765db87c5191c08778c74b0973b5f1086ef2d",
                "test_time_gradient_updates": 0,
            },
        )

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()


class UnavailableBaselineMethod(LanguageToMotionMethod):
    def __init__(self, method: str, reasons: list[str]) -> None:
        self.method = method
        self.reasons = list(reasons)

    def prepare(self, config: Mapping[str, Any]) -> None:
        return None

    def reset(self, seed: int, initial_state: Any) -> None:
        return None

    def execute_prompt(self, prompt: str) -> MethodExecutionResult:
        return MethodExecutionResult(
            method=self.method,
            prompt=prompt,
            termination_reason="integration_unavailable",
            method_log={
                "failure_category": "integration_unavailable",
                "blocking_reasons": self.reasons,
                "test_time_gradient_updates": 0,
            },
        )


def method_factory(method: str, readiness_path: str | Path | None = None) -> LanguageToMotionMethod:
    if method == "choreo":
        return ChoreoMethod()
    path = Path(readiness_path or ROOT / "experiments/main_table/results/baseline_readiness.json")
    readiness = json.loads(path.read_text(encoding="utf-8"))
    records = [readiness[name] for name in (("ardy", "sonic") if method == "ardy_sonic" else (method,))]
    if any("integration_blocked" in record["states"] for record in records):
        reasons = [
            reason
            for record in records
            for reason in record["blocking_reasons"]
        ]
        return UnavailableBaselineMethod(method, reasons)
    if method == "omg":
        return OmgMethod()
    raise NotImplementedError(f"{method} became available; implement its official adapter before evaluation")
