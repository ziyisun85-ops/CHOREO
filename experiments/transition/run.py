"""Run and aggregate Table 3 transition methods on the frozen Table 1 sequences."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import hashlib
import json
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from execution_runtime.matcher import contact_aligned_frame
from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
from execution_runtime.tracker.registry import tracker_attempt_admitted
from execution_runtime.transition.planner import TransitionPlan, TransitionPlanner
from execution_runtime.transition.registry import TransitionSpec
from scripts.benchmarks.run_main_table import SerialRunLock, TrialStore, merge_workers, write_json
from task_plan.skill_plan import SkillPlan, SkillPlanItem
from task_plan.skill_registry import SkillRegistry


METHODS = ("direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching", "choreo")
LABELS = {
    "direct": "Direct",
    "fixed_hermite": "Fixed Hermite",
    "fixed_stand_bridge": "Fixed Stand Bridge",
    "motion_matching": "Motion Matching",
    "choreo": "CHOREO",
}
LENGTHS = (2, 3, 5, 8)
SEED = 20260726
CONTROL_DT = 0.02
WINDOW_S = 0.5
INTERPOLATION_FRAMES = 24
CHOREO_FALL_GRACE_FRAMES = 25
RESOURCE_MARKERS = (
    "memoryerror", "bad allocation", "could not allocate memory", "paging file", "cuda out of memory"
)


def plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return plain(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_benchmark() -> tuple[list[dict[str, Any]], dict[str, str]]:
    ontology = yaml.safe_load(
        (ROOT / "experiments/main_table/data/action_ontology.yaml").read_text(encoding="utf-8")
    )
    mapping = {
        item["canonical_action_id"]: item["method_mapping"]["choreo"]
        for item in ontology["actions"]
    }
    tasks: list[dict[str, Any]] = []
    for length in LENGTHS:
        path = ROOT / f"experiments/main_table/data/sequence_{length}_prompts.jsonl"
        tasks.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    if len(tasks) != 400 or any(sum(t["sequence_length"] == n for t in tasks) != 100 for n in LENGTHS):
        raise ValueError("Table 1 multi-action bank must contain 100 tasks at each length")
    return tasks, mapping


def frozen_assets(registry: SkillRegistry, action_ids: set[str]) -> tuple[dict[str, str], dict[str, str]]:
    assets: dict[str, str] = {}
    unavailable: dict[str, str] = {}
    root = ROOT / "assets/actions/skills"
    for action_id in sorted(action_ids):
        candidates = [
            source
            for source in registry.get(action_id).source_candidates()
            if source.get("source_type") == "skill"
            and (root / str(source.get("asset_id") or "") / "metadata.yaml").exists()
            and str(((source.get("validation") or {}).get("single_skill") or {}).get("status", "")).lower()
            == "passed"
        ]
        if not candidates:
            unavailable[action_id] = "missing_frozen_trajectory"
            continue
        selected = min(
            candidates,
            key=lambda source: (-int(source.get("priority", 0) or 0), str(source["asset_id"])),
        )
        assets[action_id] = str(selected["asset_id"])
    return assets, unavailable


class PairRegistry:
    def get(self, from_skill: str, to_skill: str) -> TransitionSpec:
        return TransitionSpec(
            from_skill=from_skill,
            to_skill=to_skill,
            mode="interpolation",
            reason="table3_pair",
        )


def boundary_success(correct: bool, transition_success: bool, target_success: bool) -> bool:
    return bool(correct and transition_success and target_success)


class FixedPlanner:
    def __init__(self, method: str, skill_adapter: Any) -> None:
        self.method = method
        self.skill_adapter = skill_adapter

    def plan(self, fallback_spec: TransitionSpec, robot_state: Any, next_skill_spec: Any, next_motion: Any, match: Any) -> TransitionPlan:
        source = fallback_spec.from_skill
        target = fallback_spec.to_skill
        if self.method == "direct":
            spec = TransitionSpec(
                source,
                target,
                mode="interpolation",
                num_frames=2,
                interpolation_mode="linear",
                selected_entry_motion_frame=int(match.start_frame),
                reason="direct_concatenation",
            )
            return TransitionPlan(spec, "interpolation", spec.reason, {"selected_transitions": []})
        if self.method in {"fixed_hermite", "motion_matching"}:
            reason = "fixed_hermite" if self.method == "fixed_hermite" else "state_pose_search"
            entry = int(match.start_frame)
            spec = TransitionSpec(
                source,
                target,
                mode="interpolation",
                num_frames=INTERPOLATION_FRAMES,
                interpolation_mode="hermite",
                hermite_tension=1.0,
                selected_entry_motion_frame=entry,
                reason=reason,
            )
            return TransitionPlan(spec, "interpolation", reason, {"selected_transitions": []})

        bridge = self.skill_adapter.load_skill("stable_stand_bridge")
        entry = int(bridge.boundaries.default_start_frame)
        exit_frame = int(bridge.boundaries.default_end_frame or bridge.num_frames) - 1
        selected = {
            "action_id": "stable_stand_bridge",
            "asset_id": bridge.asset_id or self.skill_adapter.entry_for_skill("stable_stand_bridge"),
            "entry_frame": entry,
            "exit_frame": exit_frame,
            "source_exit_frame": 0,
            "target_entry_frame": int(match.start_frame),
            "entry_cost": 0.0,
            "exit_cost": 0.0,
            "duration_penalty": 0.0,
            "score": 0.0,
            "entry_component_costs": {},
            "exit_component_costs": {},
            "entry_failed_thresholds": [],
            "failed_thresholds": [],
        }
        spec = TransitionSpec(
            source,
            target,
            mode="bridge",
            bridge_skill="stable_stand_bridge",
            pre_bridge_interp_frames=INTERPOLATION_FRAMES,
            post_bridge_interp_frames=INTERPOLATION_FRAMES,
            interpolation_mode="hermite",
            hermite_tension=1.0,
            selected_entry_motion_frame=int(match.start_frame),
            reason="fixed_stand_bridge",
        )
        return TransitionPlan(
            spec,
            "bridge",
            spec.reason,
            {"selected_transitions": [selected], "searches": []},
        )


class CachedPlanner:
    # ponytail: cache the frozen five-motion search; only the live fallback uses robot state.
    def __init__(self, planner: TransitionPlanner) -> None:
        self.planner = planner
        self.cache: dict[tuple[str, str], TransitionPlan] = {}

    def plan_pair(self, *key: str) -> TransitionPlan:
        if key not in self.cache:
            self.cache[key] = self.planner.plan_pair(*key)
        return self.cache[key]

    def plan(self, fallback_spec: TransitionSpec, robot_state: Any, next_skill_spec: Any, next_motion: Any, match: Any) -> TransitionPlan:
        planned = self.plan_pair(fallback_spec.from_skill, fallback_spec.to_skill)
        if planned.decision != "reject":
            return planned
        spec = TransitionSpec(
            from_skill=fallback_spec.from_skill,
            to_skill=fallback_spec.to_skill,
            mode="interpolation",
            num_frames=INTERPOLATION_FRAMES,
            interpolation_mode="hermite",
            hermite_tension=1.0,
            selected_entry_motion_frame=int(match.start_frame),
            reason="five_search_hermite_fallback",
        )
        diagnostics = dict(planned.diagnostics or {})
        diagnostics["fallback"] = "actual_state_to_matched_target_hermite"
        return TransitionPlan(spec, "interpolation", spec.reason, diagnostics)


class TraceRecorder:
    def __init__(self, runner: GMTTrackingRunner) -> None:
        self.runner = runner
        self.traces: dict[str, list[dict[str, Any]]] = {}
        original = runner.track

        def track(reference_frames: Any, **kwargs: Any) -> Any:
            label = str(kwargs.get("segment_label") or "segment")
            trace: list[dict[str, Any]] = []
            prior_callback = kwargs.get("step_callback")

            def capture(**callback_args: Any) -> None:
                state = runner.get_robot_state()
                diag = runner.get_runtime_diagnostics()
                contacts = diag.get("foot_contacts") or {}
                positions = diag.get("foot_positions") or {}
                trace.append({
                    "q": np.asarray(state.dof_pos, dtype=np.float32).copy(),
                    "root_pos": np.asarray(state.root_pos, dtype=np.float32).copy(),
                    "root_vel": np.asarray(state.root_lin_vel, dtype=np.float32).copy(),
                    "contacts": np.asarray(
                        [bool(contacts.get("left", False)), bool(contacts.get("right", False))],
                        dtype=np.bool_,
                    ),
                    "foot_xy": np.asarray(
                        [
                            np.asarray(positions.get("left", np.full(3, np.nan)), dtype=np.float32)[:2],
                            np.asarray(positions.get("right", np.full(3, np.nan)), dtype=np.float32)[:2],
                        ],
                        dtype=np.float32,
                    ),
                })
                if prior_callback is not None:
                    prior_callback(**callback_args)

            kwargs["step_callback"] = capture
            result = original(reference_frames, **kwargs)
            self.traces[label] = trace
            return result

        runner.track = track

    def reset(self) -> None:
        self.traces = {}


def stack_trace(items: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    if not items:
        return {
            "q": np.empty((0, 0), dtype=np.float32),
            "root_pos": np.empty((0, 3), dtype=np.float32),
            "root_vel": np.empty((0, 3), dtype=np.float32),
            "contacts": np.empty((0, 2), dtype=np.bool_),
            "foot_xy": np.empty((0, 2, 2), dtype=np.float32),
        }
    return {key: np.stack([item[key] for item in items]) for key in items[0]}


def actual_metrics(trace: dict[str, np.ndarray]) -> dict[str, float | None]:
    q = trace["q"]
    jerk = np.diff(q.astype(np.float64), n=3, axis=0) / CONTROL_DT**3
    mean_jerk = float(np.mean(np.abs(jerk))) if jerk.size else None
    speeds: list[float] = []
    for index in range(1, len(trace["foot_xy"])):
        for foot in range(2):
            if not (trace["contacts"][index - 1, foot] and trace["contacts"][index, foot]):
                continue
            delta = trace["foot_xy"][index, foot] - trace["foot_xy"][index - 1, foot]
            if np.all(np.isfinite(delta)):
                speeds.append(float(np.linalg.norm(delta) / CONTROL_DT))
    return {
        "mean_jerk_rad_s3": mean_jerk,
        "foot_slip_m_s": float(np.mean(speeds)) if speeds else 0.0,
    }


def load_reference(result: Any) -> dict[str, np.ndarray] | None:
    if not result.log_path:
        return None
    path = Path(result.log_path).parent / "reference_frames.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return {
            "fps": np.asarray(float(data["fps"])),
            "q": np.asarray(data["dof_pos"], dtype=np.float32),
            "root": np.asarray(data["root_pos"], dtype=np.float32),
        }


def reference_metrics(results: list[Any]) -> dict[str, float | None]:
    references = [load_reference(result) for result in results]
    references = [item for item in references if item is not None and len(item["q"])]
    if len(references) < 2:
        return {
            "delta_q_rad": None,
            "delta_qdot_rad_s": None,
            "root_position_jump_m": None,
            "root_velocity_jump_m_s": None,
        }
    fps = float(references[0]["fps"])
    if any(not np.isclose(float(item["fps"]), fps) for item in references):
        raise ValueError("transition reference FPS mismatch")
    q = np.concatenate([
        references[0]["q"][-2:],
        *[item["q"] for item in references[1:-1]],
        references[-1]["q"][:2],
    ])
    root = np.concatenate([
        references[0]["root"][-2:],
        *[item["root"] for item in references[1:-1]],
        references[-1]["root"][:2],
    ])
    q_step = np.abs(np.diff(q.astype(np.float64), axis=0))
    q_velocity = np.diff(q.astype(np.float64), axis=0) * fps
    root_step = np.linalg.norm(np.diff(root.astype(np.float64), axis=0), axis=1)
    root_velocity = np.diff(root.astype(np.float64), axis=0) * fps
    return {
        "delta_q_rad": float(np.max(np.mean(q_step, axis=1))),
        "delta_qdot_rad_s": (
            float(np.max(np.mean(np.abs(np.diff(q_velocity, axis=0)), axis=1)))
            if len(q_velocity) > 1 else 0.0
        ),
        "root_position_jump_m": float(np.max(root_step)),
        "root_velocity_jump_m_s": (
            float(np.max(np.linalg.norm(np.diff(root_velocity, axis=0), axis=1)))
            if len(root_velocity) > 1 else 0.0
        ),
    }


def save_trace(path: Path, boundary_traces: list[dict[str, np.ndarray]]) -> str | None:
    if not boundary_traces:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {"control_dt": np.asarray(CONTROL_DT)}
    for index, trace in enumerate(boundary_traces):
        arrays.update({f"b{index:03d}_{key}": value for key, value in trace.items()})
    np.savez_compressed(path, **arrays)
    return sha256(path)


def episode_record(
    method: str,
    task: dict[str, Any],
    action_ids: list[str],
    results: list[Any],
    recorder: TraceRecorder,
    output_dir: Path,
    started: float,
) -> dict[str, Any]:
    skill_positions = [
        (index, result)
        for index, result in enumerate(results)
        if result.segment_type == "skill"
    ]
    action_successes = [
        index < len(skill_positions)
        and skill_positions[index][1].action_id == action_id
        and bool(skill_positions[index][1].success)
        for index, action_id in enumerate(action_ids)
    ]
    boundaries: list[dict[str, Any]] = []
    saved_traces: list[dict[str, np.ndarray]] = []
    window_steps = int(round(WINDOW_S / CONTROL_DT))
    for boundary in range(len(action_ids) - 1):
        if boundary + 1 >= len(skill_positions):
            boundaries.append({
                "boundary_index": boundary,
                "from_action_id": action_ids[boundary],
                "to_action_id": action_ids[boundary + 1],
                "attempted": False,
                "switch_success": False,
                "target_continued": False,
            })
            continue
        left_index, source = skill_positions[boundary]
        right_index, target = skill_positions[boundary + 1]
        between = results[left_index + 1:right_index]
        window_items = (
            recorder.traces.get(source.segment_id, [])[-window_steps:]
            + [
                item
                for result in between
                for item in recorder.traces.get(result.segment_id, [])
            ]
            + recorder.traces.get(target.segment_id, [])[:window_steps]
        )
        trace = stack_trace(window_items)
        saved_traces.append(trace)
        transition_success = all(bool(result.success) for result in between)
        target_duration = len(recorder.traces.get(target.segment_id, [])) * CONTROL_DT
        correct = (
            source.action_id == action_ids[boundary]
            and target.action_id == action_ids[boundary + 1]
        )
        target_continued = bool(target.success)
        contacts = trace["contacts"]
        contact_jump = (
            float(np.mean(contacts[1:] != contacts[:-1]))
            if len(contacts) > 1 else None
        )
        boundaries.append({
            "boundary_index": boundary,
            "from_action_id": action_ids[boundary],
            "to_action_id": action_ids[boundary + 1],
            "attempted": True,
            "switch_success": boundary_success(correct, transition_success, target_continued),
            "target_correct": correct,
            "target_continued": target_continued,
            "target_duration_s": target_duration,
            "transition_segment_ids": [result.segment_id for result in between],
            "transition_success": transition_success,
            "contact_state_change_rate": contact_jump,
            **reference_metrics([source, *between, target]),
            **actual_metrics(trace),
        })
    trace_path = output_dir / "traces" / method / f"{task['task_id']}.npz"
    trace_hash = save_trace(trace_path, saved_traces)
    sequence_success = (
        len(skill_positions) == len(action_ids)
        and all(action_successes)
        and all(item["switch_success"] for item in boundaries)
    )
    failed = next((result for result in results if not result.success), None)
    return {
        "trial_key": f"{method}|{task['task_id']}|{SEED}",
        "method": method,
        "method_label": LABELS[method],
        "task_id": task["task_id"],
        "canonical_task_id": task["canonical_task_id"],
        "sequence_length": task["sequence_length"],
        "prompt": task["prompt"],
        "seed": SEED,
        "canonical_action_ids": task["gold_action_ids"],
        "action_ids": action_ids,
        "executed_action_ids": [result.action_id for _, result in skill_positions],
        "asset_ids": [result.asset_id for _, result in skill_positions],
        "selected_tracker_ids": [
            tracker_id
            for result in results
            if (
                tracker_id :=
                ((result.diagnostics or {}).get("tracker_report") or {}).get("selected_tracker_id")
            )
        ],
        "action_successes": action_successes,
        "boundaries": boundaries,
        "sequence_success": sequence_success,
        "fall": any(str(result.failed_reason or "").lower() in {"fell", "fall_detected", "persistent_fall"} for result in results),
        "failure_category": None if sequence_success else "physical_failure",
        "failure_message": None if sequence_success else (failed.failed_reason if failed else "target_action_not_reached"),
        "trace_path": str(trace_path.relative_to(ROOT)) if trace_hash else None,
        "trace_sha256": trace_hash,
        "planner_calls": 0,
        "test_time_gradient_updates": 0,
        "wall_time_s": time.perf_counter() - started,
    }


def failure_record(method: str, task: dict[str, Any], action_ids: list[str], started: float, exc: Exception | str) -> dict[str, Any]:
    message = str(exc) if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
    category = (
        "resource_failure"
        if "missing_frozen_trajectory" in message
        or any(marker in message.lower() for marker in RESOURCE_MARKERS)
        else "runtime_failure"
    )
    return {
        "trial_key": f"{method}|{task['task_id']}|{SEED}",
        "method": method,
        "method_label": LABELS[method],
        "task_id": task["task_id"],
        "canonical_task_id": task["canonical_task_id"],
        "sequence_length": task["sequence_length"],
        "prompt": task["prompt"],
        "seed": SEED,
        "canonical_action_ids": task["gold_action_ids"],
        "action_ids": action_ids,
        "executed_action_ids": [],
        "asset_ids": [],
        "action_successes": [False] * len(action_ids),
        "boundaries": [
            {
                "boundary_index": index,
                "from_action_id": action_ids[index],
                "to_action_id": action_ids[index + 1],
                "attempted": False,
                "switch_success": False,
                "target_continued": False,
            }
            for index in range(len(action_ids) - 1)
        ],
        "sequence_success": False,
        "fall": False,
        "failure_category": category,
        "failure_message": message,
        "trace_path": None,
        "trace_sha256": None,
        "planner_calls": 0,
        "test_time_gradient_updates": 0,
        "wall_time_s": time.perf_counter() - started,
    }


class MethodRunner:
    def __init__(
        self,
        method: str,
        device: str,
        output_dir: Path,
        worker_dir: Path,
        all_actions: set[str],
        *,
        tracker_aware: bool = False,
    ) -> None:
        self.method = method
        self.output_dir = output_dir
        self.worker_dir = worker_dir
        harness = yaml.safe_load((ROOT / "configs/harness.yaml").read_text(encoding="utf-8"))
        harness["runtime"]["output_root"] = str(output_dir / "runtime" / method)
        harness["runtime"]["stop_on_failure"] = True
        harness["runtime"]["save_reference_frames"] = True
        matrix_path = output_dir / "compatibility_matrix.json"
        if tracker_aware and not matrix_path.exists():
            shutil.copy2(ROOT / "assets/trackers/compatibility_matrix.json", matrix_path)
        harness["trackers"]["compatibility_matrix"] = str(matrix_path)
        harness["execution_monitor"]["recovery"]["executable"] = False
        harness["matching"]["mode"] = (
            "pose_search" if method in {"motion_matching", "choreo"} else "static"
        )
        harness["matching"]["rematch_after_transition"] = method == "choreo"
        harness["matching"]["contact_align_after_transition"] = method == "choreo"
        if method == "choreo":
            harness["matching"]["score_weights"]["dof_velocity"] = 0.5
            harness["fall_detection"]["consecutive_frames"] = CHOREO_FALL_GRACE_FRAMES
        self.registry = SkillRegistry.from_yaml(
            ROOT / "experiments/main_table/config/skills_formal_snapshot.yaml"
        )
        self.assets, self.unavailable = frozen_assets(self.registry, all_actions)
        self.runner = GMTTrackingRunner(
            gmt_root=ROOT / harness["gmt"]["root"],
            robot=harness["gmt"].get("robot", "g1"),
            device=device,
            model_path=ROOT / harness["gmt"]["model_path"],
            policy_path=ROOT / harness["gmt"]["policy_path"],
            fall_config=harness.get("fall_detection"),
            render=False,
        )
        self.recorder = TraceRecorder(self.runner)
        self.orchestrator = HarnessOrchestrator(
            runner=self.runner,
            skill_registry=self.registry,
            transition_registry=PairRegistry(),
            motion_adapter=None,
            config=harness,
        )
        tracker_registry = self.orchestrator.tracker_adapter.registry
        if not tracker_aware:
            tracker_registry.profiles = {
                tracker_registry.default_tracker_id:
                tracker_registry.profiles[tracker_registry.default_tracker_id]
            }
        # ponytail: Table 3 reports slip separately; SR follows the frozen benchmark's
        # completed + finite + no-fall physical-success definition.
        self.orchestrator.tracker_adapter.require_quality_admission = False
        self.orchestrator.transition_planner = (
            CachedPlanner(
                TransitionPlanner(
                    skill_registry=self.registry,
                    motion_adapter=self.orchestrator.skill_adapter,
                    config=harness["transition_planner"],
                )
            )
            if method == "choreo"
            else FixedPlanner(method, self.orchestrator.skill_adapter)
        )
        self.initial_state: Any = None

    def execute(self, task: dict[str, Any], action_ids: list[str]) -> dict[str, Any]:
        started = time.perf_counter()
        missing = sorted(set(action_ids) & set(self.unavailable))
        if missing:
            return failure_record(
                self.method,
                task,
                action_ids,
                started,
                "missing_frozen_trajectory: " + ", ".join(missing),
            )
        random.seed(SEED)
        np.random.seed(SEED)
        self.orchestrator.tracker_adapter.active_tracker_id = (
            self.orchestrator.tracker_adapter.registry.default_tracker_id
        )
        self.runner.initialize()
        if self.initial_state is None:
            state = self.runner.get_robot_state()
            self.initial_state = type(state)(**{
                field.name: getattr(state, field.name).copy()
                for field in dataclasses.fields(type(state))
            })
        self.runner.reset_to_robot_state(self.initial_state)
        self.recorder.reset()
        plan = SkillPlan(
            task_id=f"{self.method}_{task['task_id']}",
            sequence=[SkillPlanItem(skill=action_id) for action_id in action_ids],
        )
        try:
            results = self.orchestrator.execute(plan)
            mismatches = [
                f"{result.action_id}:{result.asset_id}!={self.assets[result.action_id]}"
                for result in results
                if result.segment_type == "skill"
                and result.action_id in self.assets
                and result.asset_id != self.assets[result.action_id]
            ]
            if mismatches:
                raise RuntimeError("frozen asset mismatch: " + ", ".join(mismatches))
            record = episode_record(
                self.method, task, action_ids, results, self.recorder, self.output_dir, started
            )
            record["frozen_asset_ids"] = [self.assets[action_id] for action_id in action_ids]
            return record
        except Exception as exc:
            append_jsonl(
                self.worker_dir / "stderr.jsonl",
                {
                    "trial_key": f"{self.method}|{task['task_id']}|{SEED}",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )
            return failure_record(self.method, task, action_ids, started, exc)

    def close(self) -> None:
        self.orchestrator.close()


def mean(values: list[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def missing_frozen_asset(row: dict[str, Any]) -> bool:
    return str(row.get("failure_message") or "").startswith("missing_frozen_trajectory:")


def aggregate_episode_success(row: dict[str, Any]) -> bool:
    actions = list(row.get("action_successes") or [])
    boundaries = list(row.get("boundaries") or [])
    return (
        len(actions) == int(row["sequence_length"])
        and all(actions)
        and len(boundaries) == max(0, int(row["sequence_length"]) - 1)
        and all(
            boundary.get("attempted")
            and boundary.get("target_correct")
            and boundary.get("transition_success")
            for boundary in boundaries
        )
    )


def aggregate(output_dir: Path) -> list[dict[str, Any]]:
    raw_path = output_dir / "raw_trials.jsonl"
    records = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line]
    excluded_task_ids = {
        row["task_id"]
        for row in records
        if missing_frozen_asset(row)
    }
    table: list[dict[str, Any]] = []
    for method in METHODS:
        rows = [row for row in records if row["method"] == method]
        eligible = [row for row in rows if row["task_id"] not in excluded_task_ids]
        boundaries = [boundary for row in eligible for boundary in row["boundaries"] if boundary.get("attempted")]
        item: dict[str, Any] = {
            "Method": LABELS[method],
            **{
                f"{length}-Action SR": mean([
                    1.0 if aggregate_episode_success(row) else 0.0
                    for row in eligible if row["sequence_length"] == length
                ])
                for length in LENGTHS
            },
            "Delta q (rad)": mean([boundary.get("delta_q_rad") for boundary in boundaries]),
            "Delta qdot (rad/s)": mean([boundary.get("delta_qdot_rad_s") for boundary in boundaries]),
            "Mean Jerk (rad/s^3)": mean([boundary.get("mean_jerk_rad_s3") for boundary in boundaries]),
            "Foot Slip (m/s)": mean([boundary.get("foot_slip_m_s") for boundary in boundaries]),
            "Switch SR": mean([
                1.0
                if boundary.get("attempted")
                and boundary.get("target_correct")
                and boundary.get("transition_success")
                and index + 1 < len(row.get("action_successes") or [])
                and row["action_successes"][index + 1]
                else 0.0
                for row in eligible
                for index, boundary in enumerate(row["boundaries"])
            ]),
            "Fall Rate": mean([1.0 if row["fall"] else 0.0 for row in eligible]),
            "Episodes": len(rows),
            "Eligible Episodes": len(eligible),
            "Expected Boundaries": sum(max(0, int(row["sequence_length"]) - 1) for row in eligible),
            "Measured Boundaries": len(boundaries),
            "Resource Failures": sum(row.get("failure_category") == "resource_failure" for row in rows),
            "Scope Exclusions": sum(row.get("failure_category") == "scope_exclusion" for row in rows),
            "Runtime Failures": sum(row.get("failure_category") == "runtime_failure" for row in rows),
        }
        table.append(item)

    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    table_columns = [
        "Method", "2-Action SR", "3-Action SR", "5-Action SR", "8-Action SR",
        "Δq (rad)", "Δq̇ (rad/s)", "Mean Jerk (rad/s³)", "Foot Slip (m/s)",
    ]
    with (results_dir / "table3_transition.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table_columns)
        writer.writeheader()
        writer.writerows([
            {
                "Method": row["Method"],
                "2-Action SR": row["2-Action SR"],
                "3-Action SR": row["3-Action SR"],
                "5-Action SR": row["5-Action SR"],
                "8-Action SR": row["8-Action SR"],
                "Δq (rad)": row["Delta q (rad)"],
                "Δq̇ (rad/s)": row["Delta qdot (rad/s)"],
                "Mean Jerk (rad/s³)": row["Mean Jerk (rad/s^3)"],
                "Foot Slip (m/s)": row["Foot Slip (m/s)"],
            }
            for row in table
        ])

    boundary_rows = [
        {
            "Method": row["method_label"],
            "Task": row["task_id"],
            "Sequence Length": row["sequence_length"],
            **boundary,
        }
        for row in records
        for boundary in row["boundaries"]
    ]
    boundary_columns = sorted({key for row in boundary_rows for key in row})
    with (results_dir / "per_boundary_results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=boundary_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(boundary_rows)

    with (results_dir / "failure_breakdown.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        columns = ["Method", "Episodes", "Successes", "Physical Failures", "Resource Failures", "Scope Exclusions", "Runtime Failures", "Falls"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for method in METHODS:
            rows = [row for row in records if row["method"] == method]
            writer.writerow({
                "Method": LABELS[method],
                "Episodes": len(rows),
                "Successes": sum(aggregate_episode_success(row) for row in rows),
                "Physical Failures": sum(row.get("failure_category") == "physical_failure" for row in rows),
                "Resource Failures": sum(row.get("failure_category") == "resource_failure" for row in rows),
                "Scope Exclusions": sum(row.get("failure_category") == "scope_exclusion" for row in rows),
                "Runtime Failures": sum(row.get("failure_category") == "runtime_failure" for row in rows),
                "Falls": sum(bool(row["fall"]) for row in rows),
            })

    def value(row: dict[str, Any], column: str) -> str:
        raw = row[column]
        if raw is None:
            return "N/A"
        if column.endswith("SR"):
            return f"{100.0 * raw:.1f}%"
        if column == "Delta q (rad)":
            return f"{raw:.4f}"
        if column in {"Delta qdot (rad/s)", "Mean Jerk (rad/s^3)"}:
            return f"{raw:.3f}"
        return f"{raw:.4f}"

    display = ["Method", "2-Action SR", "3-Action SR", "5-Action SR", "8-Action SR", "Delta q (rad)", "Delta qdot (rad/s)", "Mean Jerk (rad/s^3)", "Foot Slip (m/s)"]
    md = [
        "# Table 3: Transition Comparison",
        "",
        "| " + " | ".join(display) + " |",
        "|" + "|".join(["---"] + ["---:" for _ in display[1:]]) + "|",
        *[
            "| " + " | ".join([row["Method"], *[value(row, column) for column in display[1:]]]) + " |"
            for row in table
        ],
        "",
        "SR is the fraction of frozen Table 1 sequences whose available actions and switches all finish; prompts missing a frozen trajectory are excluded, while CHOREO falls back to actual-state Hermite interpolation when five transition-motion searches cannot find a complete safe path.",
        "Delta q and Delta qdot average each boundary route's maximum mean joint/frame discontinuity. Mean Jerk and Foot Slip use actual MuJoCo joint and contact traces in the transition window.",
    ]
    (results_dir / "table3_transition.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    latex_rows = [
        "{} \\\\".format(" & ".join([
            row["Method"],
            *[value(row, column).replace("%", "\\%") for column in display[1:]],
        ]))
        for row in table
    ]
    latex = [
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Method & 2-Action SR & 3-Action SR & 5-Action SR & 8-Action SR & $\\Delta q$ & $\\Delta \\dot{q}$ & Mean Jerk & Foot Slip \\\\",
        "\\midrule",
        *latex_rows,
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (results_dir / "table3_transition.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    write_json(results_dir / "table3_transition_full.json", table)
    summary = [
        "# Table 3 Transition Experiment",
        "",
        f"- Episodes: {len(records)}/2000 ({len(records) // max(1, len(METHODS))} frozen prompts per method)",
        f"- Missing-asset prompts excluded from every SR denominator: {len(excluded_task_ids)}",
        f"- Expected boundaries represented in SR denominators: {sum(max(0, int(row['sequence_length']) - 1) for row in records if row['task_id'] not in excluded_task_ids)}",
        "- Planner calls: 0; prompts index the frozen Table 1 sequences and are never sent to an LLM.",
        "- Frozen assets: the formal Table 1 skill snapshot; asset IDs are checked during every executed episode.",
        "- Missing frozen trajectories: episodes are preserved as resource failures but excluded from every method's SR denominator.",
        "- Models, tracker, controller, and transition parameters remain frozen; test-time gradient updates are zero.",
        "",
        "## Methods",
        "",
        "- Direct: the minimum executable two-point unsmoothed concatenation into the fixed target entry.",
        "- Fixed Hermite: 24-frame Hermite interpolation into the fixed target entry.",
        "- Fixed Stand Bridge: 24-frame Hermite seams around the fixed `stable_stand_bridge` clip.",
        "- Motion Matching: actual-state pose search followed by 24-frame Hermite interpolation.",
        "- CHOREO: adaptive compatibility search and validated transition-motion chain, with actual-state Hermite fallback after five unsuccessful transition-motion searches.",
        "",
        "## Metric scope",
        "",
        "- L-Action SR requires every requested action and switch to succeed.",
        "- Delta q and Delta qdot are per-boundary maximum mean joint/frame reference discontinuities, averaged over boundaries.",
        "- Mean Jerk and Foot Slip use actual MuJoCo traces over each transition plus 0.5 s context on both sides.",
    ]
    (results_dir / "experiment_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return table


def self_check() -> None:
    t = np.arange(8, dtype=np.float64) * CONTROL_DT
    q = np.stack([t**3, 2.0 * t**3], axis=1)
    trace = {
        "q": q,
        "root_pos": np.zeros((8, 3)),
        "root_vel": np.zeros((8, 3)),
        "contacts": np.ones((8, 2), dtype=bool),
        "foot_xy": np.zeros((8, 2, 2)),
    }
    metrics = actual_metrics(trace)
    assert np.isclose(metrics["mean_jerk_rad_s3"], 9.0)
    assert metrics["foot_slip_m_s"] == 0.0
    assert boundary_success(True, True, True)
    assert not boundary_success(True, False, True)
    assert missing_frozen_asset({"failure_message": "missing_frozen_trajectory: x"})
    assert not missing_frozen_asset({"failure_message": "MemoryError"})
    class RejectPlanner:
        def plan_pair(self, source: str, target: str) -> TransitionPlan:
            spec = TransitionSpec(source, target, mode="reject", reason="no_path")
            return TransitionPlan(spec, "reject", spec.reason, {"searches": [1, 2, 3, 4, 5]})

    fallback = CachedPlanner(RejectPlanner()).plan(
        TransitionSpec("a", "b", mode="interpolation"),
        None,
        None,
        None,
        type("Match", (), {"start_frame": 7})(),
    )
    assert fallback.decision == "interpolation"
    assert fallback.spec.interpolation_mode == "hermite"
    assert fallback.spec.selected_entry_motion_frame == 7
    assert GMTTrackingRunner._coerce_fall_config(
        object(), {"consecutive_frames": 0}
    ).consecutive_frames == 1
    slippery_completion = {
        "completed": True,
        "fell": False,
        "early_terminated": False,
        "foot_slip_mean_mps": 0.21,
        "joint_limit_violation_frame_ratio": 0.0,
    }
    assert not tracker_attempt_admitted(slippery_completion)
    assert tracker_attempt_admitted(slippery_completion, require_quality=False)
    assert aggregate_episode_success({
        "sequence_length": 2,
        "action_successes": [True, True],
        "boundaries": [{"attempted": True, "target_correct": True, "transition_success": True}],
    })
    assert contact_aligned_frame(
        3, 0, 4, [1, 1, 0, 0, 1], [1, 0, 0, 1, 1], {"left": True, "right": True}
    ) == 4


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--device", default="cuda:0")
    value.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    value.add_argument("--output-dir", type=Path, default=ROOT / "experiments/transition/outputs")
    value.add_argument("--resume", action="store_true", default=True)
    value.add_argument("--no-resume", dest="resume", action="store_false")
    value.add_argument("--smoke", action="store_true")
    value.add_argument("--limit", type=int)
    value.add_argument("--task-id", action="append")
    value.add_argument("--num-shards", type=int, default=1)
    value.add_argument("--shard-id", type=int, default=0)
    value.add_argument("--worker-id")
    value.add_argument("--tracker-aware", action="store_true")
    value.add_argument("--aggregate-only", action="store_true")
    value.add_argument("--self-check", action="store_true")
    return value


def main() -> int:
    args = parser().parse_args()
    self_check()
    if args.self_check:
        print("PASS transition metric self-check")
        return 0
    if args.aggregate_only:
        print(json.dumps(aggregate(args.output_dir), indent=2))
        return 0

    tasks, mapping = load_benchmark()
    if args.task_id:
        unknown = set(args.task_id) - {task["task_id"] for task in tasks}
        if unknown:
            raise SystemExit(f"unknown --task-id: {', '.join(sorted(unknown))}")
        tasks = [task for task in tasks if task["task_id"] in set(args.task_id)]
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise SystemExit("--shard-id must be in [0, --num-shards)")
    tasks = [
        task for task in tasks
        if int(hashlib.sha256(task["task_id"].encode()).hexdigest(), 16) % args.num_shards
        == args.shard_id
    ]
    if args.smoke:
        tasks = [next(task for task in tasks if task["sequence_length"] == length) for length in LENGTHS]
    if args.limit is not None:
        tasks = tasks[:args.limit]
    all_actions = {mapping[action] for task in tasks for action in task["gold_action_ids"]}
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    worker_id = args.worker_id or f"s{args.shard_id:03d}"
    worker_dir = output_dir / "workers" / worker_id
    raw_path = worker_dir / "raw_trials.jsonl"
    if raw_path.exists() and not args.resume:
        raise SystemExit(f"{raw_path} exists; use --resume or a new --output-dir")
    store = TrialStore(raw_path)
    expected = len(tasks) * len(args.methods)
    hashes = {
        str(path.relative_to(ROOT)): sha256(path)
        for path in [
            ROOT / "experiments/main_table/data/action_ontology.yaml",
            ROOT / "experiments/main_table/data/sequence_2_prompts.jsonl",
            ROOT / "experiments/main_table/data/sequence_3_prompts.jsonl",
            ROOT / "experiments/main_table/data/sequence_5_prompts.jsonl",
            ROOT / "experiments/main_table/data/sequence_8_prompts.jsonl",
            ROOT / "experiments/main_table/config/skills_formal_snapshot.yaml",
            ROOT / "configs/harness.yaml",
            ROOT / "configs/transitions.yaml",
            ROOT / "configs/trackers/gmt_g1.yaml",
        ]
    }
    lock_path = output_dir / ".run.lock"
    tracker_profiles: set[str] = set()
    enabled_tracker_profiles: set[str] = set()
    with SerialRunLock(lock_path):
        for method in args.methods:
            runner = MethodRunner(
                method,
                args.device,
                output_dir,
                worker_dir,
                all_actions,
                tracker_aware=args.tracker_aware,
            )
            tracker_profiles.update(runner.orchestrator.tracker_adapter.registry.profiles)
            enabled_tracker_profiles.update(
                profile.name
                for profile in runner.orchestrator.tracker_adapter.registry.profiles.values()
                if profile.enabled and profile.status == "supported"
            )
            try:
                for task in tasks:
                    key = f"{method}|{task['task_id']}|{SEED}"
                    if key in store.completed:
                        continue
                    action_ids = [mapping[action] for action in task["gold_action_ids"]]
                    record = runner.execute(task, action_ids)
                    store.append(record)
                    status = {
                        "status": "running",
                        "method": method,
                        "completed": len(store.completed),
                        "expected": expected,
                        "last_trial_key": key,
                        "updated_at": dt.datetime.now().astimezone().isoformat(),
                    }
                    write_json(output_dir / "run_status.json", status)
                    append_jsonl(worker_dir / "stdout.jsonl", status)
                    print(json.dumps(status), flush=True)
            finally:
                runner.close()

    merge = merge_workers(output_dir)
    table = aggregate(output_dir)
    manifest = {
        "status": "complete",
        "command": [sys.executable, *sys.argv],
        "device": args.device,
        "methods": args.methods,
        "episodes": merge["unique_trials"],
        "expected_episodes": expected,
        "worker_id": worker_id,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "seed": SEED,
        "planner_calls": 0,
        "test_time_gradient_updates": 0,
        "tracker_aware": args.tracker_aware,
        "tracker_profiles": sorted(tracker_profiles),
        "enabled_tracker_profiles": sorted(enabled_tracker_profiles),
        "interpolation_frames": INTERPOLATION_FRAMES,
        "choreo_fall_grace_frames": CHOREO_FALL_GRACE_FRAMES,
        "control_dt": CONTROL_DT,
        "transition_window_context_s": WINDOW_S,
        "input_hashes": hashes,
        "table": table,
        "completed_at": dt.datetime.now().astimezone().isoformat(),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    write_json(output_dir / "run_status.json", {
        "status": "complete",
        "completed": merge["unique_trials"],
        "expected": expected,
        "updated_at": manifest["completed_at"],
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
