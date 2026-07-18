"""Run and report the six reproducible HumaSkill experiments."""
from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterable

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.reference_ops import (
    interpolate_reference_frames,
    reanchor_reference_frames,
    slice_motion_to_reference_frames,
)
from execution_runtime.robot_state import KinematicFrame, RobotState
from execution_runtime.skill_resolver import SkillResolver, SkillResolveRecord
from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
from execution_runtime.transition.registry import TransitionRegistry, TransitionSpec
from source_adapter.diffusion.diffusion_motion import (
    DiffusionMotionAdapter,
    DiffusionSourceConfig,
)
from source_adapter.qpos.qpos_clip import QposClipAdapter
from source_adapter.skill import load_skill, save_skill
from task_plan.skill_plan import SkillPlan, SkillPlanItem
from task_plan.skill_registry import SkillRegistry, SkillSpec


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def _failure_category(exc: BaseException | str) -> str:
    text = str(exc).lower()
    checks = [
        ("timeout", "timeout"), ("retarget", "retarget"),
        ("shape", "shape"), ("dimension", "shape"),
        ("schema", "schema"), ("parse", "parse"),
        ("format", "parse"), ("fell", "fall"), ("fall", "fall"),
        ("tracker", "tracker"), ("mujoco", "tracker"),
        ("checkpoint", "missing_asset"), ("not found", "missing_asset"),
        ("missing", "missing_asset"),
    ]
    return next((category for token, category in checks if token in text), "runtime")


def _percentile95(values: Iterable[float]) -> float | None:
    data = sorted(float(v) for v in values)
    if not data:
        return None
    return data[max(0, math.ceil(0.95 * len(data)) - 1)]


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float | None]:
    if total <= 0:
        return [None, None]
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    radius = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _continuous(values: Iterable[float], seed: int = 0) -> dict:
    data = np.asarray([float(v) for v in values if v is not None and np.isfinite(v)], dtype=float)
    if data.size == 0:
        return {"mean": None, "std": None, "ci95": [None, None]}
    if data.size == 1:
        value = float(data[0])
        return {"mean": value, "std": 0.0, "ci95": [value, value]}
    rng = np.random.default_rng(seed)
    samples = rng.choice(data, size=(2000, data.size), replace=True).mean(axis=1)
    return {
        "mean": float(np.mean(data)),
        "std": float(np.std(data, ddof=1)),
        "ci95": [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))],
    }


class TrialStore:
    def __init__(self, path: Path, resume: bool) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []
        self.keys: set[str] = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # ponytail: tolerate one truncated final append on resume.
                self.rows.append(row)
                self.keys.add(str(row["trial_key"]))
            if self.rows and not resume:
                raise FileExistsError(f"{path} already contains trials; pass --resume")

    def has(self, key: str) -> bool:
        return key in self.keys

    def append(self, row: dict) -> None:
        key = str(row["trial_key"])
        if key in self.keys:
            return
        payload = json.dumps(_jsonable(row), ensure_ascii=False, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(payload + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.rows.append(json.loads(payload))
        self.keys.add(key)


class ExperimentSuite:
    def __init__(self, config_path: Path, *, resume: bool) -> None:
        self.config_path = config_path
        self.config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        self.config_digest = _config_hash(self.config)
        self.paths = self.config["paths"]
        self.base_seed = int(self.config.get("base_seed", 20260718))
        self.run_dir = REPO_ROOT / self.paths["output_root"] / str(self.config["run_id"])
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.store = TrialStore(self.run_dir / "raw_trials.jsonl", resume)
        self.runner: GMTTrackingRunner | None = None
        self.multi_asset_ids: list[str] = []
        self._write_manifest(resume)

    def _write_manifest(self, resume: bool) -> None:
        path = self.run_dir / "manifest.json"
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous.get("config_sha256") != self.config_digest:
                raise ValueError("resume refused: experiment config hash changed")
            changed = False
            inputs = self._manifest_inputs()
            if previous.get("inputs") != inputs:
                previous["inputs"] = inputs
                changed = True
            environment = previous.setdefault("environment", {})
            requested_device = (self._harness().get("gmt") or {}).get("device", "auto")
            if environment.get("device_requested") != requested_device:
                environment["device_requested"] = requested_device
                changed = True
            if changed:
                path.write_text(json.dumps(previous, indent=2, ensure_ascii=False), encoding="utf-8")
            return
        harness = REPO_ROOT / self.paths["harness"]
        tracker = REPO_ROOT / "assets/trackers/gmt_g1/pretrained.pt"
        diffusion = REPO_ROOT / "external/motion_sources/diffusion_models/mdm/checkpoints/humanml_enc_512_50steps/model000750000.pt"
        manifest = {
            "run_id": self.config["run_id"],
            "config": str(self.config_path.relative_to(REPO_ROOT)),
            "config_sha256": self.config_digest,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
            "environment": {
                "platform": platform.platform(),
                "python": sys.version,
                "numpy": np.__version__,
                "processor": platform.processor(),
            },
            "hashes": {
                "harness": _sha256(harness),
                "tracker_checkpoint": _sha256(tracker),
                "diffusion_checkpoint": _sha256(diffusion),
            },
            "seeds": {
                "base": self.base_seed,
                "formal_trials": int(self.config["formal_trials"]),
                "recovery_trials": int(self.config["recovery_trials"]),
            },
            "inputs": self._manifest_inputs(),
            "resume": bool(resume),
        }
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    def _manifest_inputs(self) -> dict:
        return {
            "qpos": list(self.config.get("qpos_inputs") or [])
                + list(self.config.get("qpos_skill_fallbacks") or []),
            "multi_asset_sources": list(self.config.get("multi_asset", {}).get("source_asset_ids") or []),
            "sequences": self.config.get("sequences") or {},
            "rl_config": self.paths.get("rl_source"),
            "diffusion_config": self.paths.get("diffusion_source"),
        }

    def _harness(self) -> dict:
        config = yaml.safe_load((REPO_ROOT / self.paths["harness"]).read_text(encoding="utf-8"))
        config = copy.deepcopy(config or {})
        config.setdefault("runtime", {})["output_root"] = str(self.run_dir / "runtime")
        config["runtime"]["stop_on_failure"] = True
        config.setdefault("gmt_tracker_audit", {})["capture_step_trace"] = bool(
            self.config.get("runtime", {}).get("capture_step_trace", True)
        )
        config.setdefault("asset_selection", {})["strategy"] = "full"
        return config

    def _runner(self) -> GMTTrackingRunner:
        if self.runner is None:
            config = self._harness()
            gmt = config["gmt"]
            self.runner = GMTTrackingRunner(
                gmt_root=gmt["root"], robot=gmt.get("robot", "g1"),
                device=gmt.get("device", "auto"), model_path=gmt.get("model_path"),
                policy_path=gmt.get("policy_path"), fall_config=config.get("fall_detection"),
                render=False,
            )
            self.runner.initialize()
        return self.runner

    def _safe_trial(
        self, experiment: str, condition: str, seed: int,
        fn: Callable[[], dict], *, suffix: str = "",
    ) -> None:
        key = f"{experiment}|{condition}|{seed}|{suffix}"
        if self.store.has(key):
            return
        started = time.perf_counter()
        base = {"trial_key": key, "experiment": experiment, "condition": condition, "seed": seed}
        try:
            row = fn()
            row.setdefault("success", True)
            row.setdefault("failure_category", None)
            row.setdefault("failure_message", None)
        except Exception as exc:
            row = {
                "success": False,
                "failure_category": _failure_category(exc),
                "failure_message": f"{type(exc).__name__}: {exc}",
            }
        row.setdefault("wall_time_s", time.perf_counter() - started)
        self.store.append({**base, **row})

    def _track_skill(self, skill, initial_state: RobotState | None = None, max_seconds: float = 3.0) -> dict:
        runner = self._runner()
        motion = skill.to_gmt_motion()
        end = min(motion.num_frames, max(2, int(round(max_seconds * motion.fps))))
        frames = slice_motion_to_reference_frames(motion, 0, end)
        if initial_state is None:
            runner.reset_to_reference_frame(frames)
        else:
            runner.reset_to_robot_state(initial_state)
            frames = reanchor_reference_frames(
                frames, initial_state,
                {"root_reference_mode": "absolute_root", "reanchor_yaw_only": True},
            )
        started = time.perf_counter()
        result = runner.track(frames, capture_step_trace=True, segment_label="experiment_single")
        failure_message = result.failed_reason if not result.success else None
        return {
            "tracker_success": bool(result.success),
            "tracker_time_s": time.perf_counter() - started,
            "fell": str(result.failed_reason or "") == "fell",
            "tracking_error": float(result.metrics.maje) if result.metrics else None,
            "foot_sliding": float(result.metrics.foot_sliding) if result.metrics else None,
            "tracker_failure": result.failed_reason,
            "failure_category": _failure_category(failure_message) if failure_message else None,
            "failure_message": failure_message,
        }

    def experiment_1(self) -> None:
        out_root = self.run_dir / "sources"
        qpos_root = out_root / "qpos"
        qpos_root.mkdir(parents=True, exist_ok=True)
        adapter = QposClipAdapter(motions_root=str(REPO_ROOT))
        qpos_inputs = list(self.config.get("qpos_inputs") or [])
        fallbacks = list(self.config.get("qpos_skill_fallbacks") or [])
        for index in range(10):
            seed = self.base_seed + index

            def convert_qpos(index=index) -> dict:
                started_ns = time.perf_counter_ns()
                if index < len(qpos_inputs):
                    action_id = f"experiment_qpos_{index:02d}"
                    spec = SkillSpec(action_id=action_id, motion_file=qpos_inputs[index])
                    motion = adapter.convert(spec)
                    input_path = qpos_inputs[index]
                else:
                    source_id = fallbacks[index - len(qpos_inputs)]
                    motion = load_skill(self.paths["skill_library"], source_id)
                    action_id = f"experiment_qpos_{index:02d}"
                    input_path = f"assets/actions/skills/{source_id}/qpos.npy"
                motion.name = action_id
                motion.asset_id = None
                motion.action_id = action_id
                entry = save_skill(motion, str(qpos_root))
                loaded = load_skill(str(qpos_root), entry.name)
                conversion_ns = time.perf_counter_ns() - started_ns
                tracked = self._track_skill(loaded)
                return {
                    "source": "qpos", "input": input_path,
                    "asset_id": entry.name, "conversion_success": True,
                    "processing_time_ms": conversion_ns / 1e6,
                    "success": tracked["tracker_success"], **tracked,
                }

            self._safe_trial("1", "qpos", seed, convert_qpos)

        rl_config = REPO_ROOT / self.paths["rl_source"]
        for index in range(10):
            seed = self.base_seed + index

            def convert_rl(seed=seed) -> dict:
                target = out_root / "rl" / str(seed)
                command = [
                    sys.executable, str(REPO_ROOT / "scripts/rollout_rl_policy_to_skill.py"),
                    "--config", str(rl_config), "--output", str(target),
                    "--seed", str(seed), "--initial-noise-std", "0.01",
                ]
                generated_started = time.perf_counter()
                result = subprocess.run(
                    command, cwd=REPO_ROOT, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                if result.returncode != 0:
                    raise RuntimeError(result.stdout[-2000:])
                match = re.search(r"CONVERSION_NS=(\d+)", result.stdout)
                metadata = list(target.glob("*/metadata.yaml"))
                if len(metadata) != 1:
                    raise RuntimeError(f"RL rollout exported {len(metadata)} skills")
                loaded = load_skill(str(target), metadata[0].parent.name)
                tracked = self._track_skill(loaded)
                return {
                    "source": "rl", "input": str(rl_config.relative_to(REPO_ROOT)),
                    "asset_id": metadata[0].parent.name,
                    "conversion_success": True,
                    "generation_time_s": time.perf_counter() - generated_started,
                    "processing_time_ms": int(match.group(1)) / 1e6 if match else None,
                    "success": tracked["tracker_success"], **tracked,
                }

            self._safe_trial("1", "rl", seed, convert_rl)

        diffusion_config_path = REPO_ROOT / self.paths["diffusion_source"]
        for seed in range(10, 20):

            def convert_diffusion(seed=seed) -> dict:
                config = DiffusionSourceConfig.from_yaml(str(diffusion_config_path))
                raw_path = out_root / "diffusion_raw" / f"seed_{seed}" / "results.npy"
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                command = list(config.generate_entrypoint)
                if "--seed" in command:
                    command[command.index("--seed") + 1] = str(seed)
                command.extend(["--out", str(raw_path)])
                generated_started = time.perf_counter()
                generated = subprocess.run(
                    command, cwd=REPO_ROOT, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                if generated.returncode != 0:
                    raise RuntimeError(generated.stdout[-2000:])
                library = out_root / "diffusion"
                status_dir = out_root / "diffusion_status" / str(seed)
                started_ns = time.perf_counter_ns()
                status = DiffusionMotionAdapter(config).convert_file(
                    str(raw_path), library_root=str(library), status_dir=str(status_dir)
                )
                conversion_ns = time.perf_counter_ns() - started_ns
                if status.get("status") != "converted":
                    raise RuntimeError(json.dumps(status, ensure_ascii=False))
                entry = Path(status["output_skill"])
                loaded = load_skill(str(library), entry.name)
                tracked = self._track_skill(loaded)
                return {
                    "source": "diffusion", "input": str(raw_path.relative_to(REPO_ROOT)),
                    "asset_id": entry.name, "conversion_success": True,
                    "generation_time_s": time.perf_counter() - generated_started,
                    "processing_time_ms": conversion_ns / 1e6,
                    "success": tracked["tracker_success"], **tracked,
                }

            self._safe_trial("1", "diffusion", seed, convert_diffusion)

    def _prepare_multi_asset_library(self) -> tuple[SkillRegistry, list[str]]:
        library = self.run_dir / "multi_asset_library"
        library.mkdir(parents=True, exist_ok=True)
        cfg = self.config["multi_asset"]
        ids = []
        for index, source_id in enumerate(cfg["source_asset_ids"]):
            marker = library / f"source_{index}.json"
            if marker.exists():
                ids.append(json.loads(marker.read_text(encoding="utf-8"))["asset_id"])
                continue
            motion = load_skill(self.paths["skill_library"], source_id)
            motion.name = f"walk_forward_variant_{index:02d}"
            motion.action_id = str(cfg["action_id"])
            motion.asset_id = None
            entry = save_skill(motion, str(library))
            marker.write_text(json.dumps({"asset_id": entry.name}), encoding="utf-8")
            ids.append(entry.name)
        sources = []
        for asset_id, priority in zip(ids, cfg["priorities"]):
            sources.append({
                "source_type": "skill", "asset_id": asset_id,
                "skills_root": str(library), "priority": int(priority),
                "validation": {
                    "single_skill": {"status": "passed"},
                    "stand_transition": {"status": "passed"},
                },
            })
        registry = SkillRegistry.from_yaml(REPO_ROOT / self.paths["skills"])
        registry.skills[str(cfg["action_id"])] = dataclasses.replace(
            registry.get(str(cfg["action_id"])), sources=sources
        )
        self.multi_asset_ids = ids
        return registry, ids

    @staticmethod
    def _state_from_skill(skill, frame: int) -> RobotState:
        index = max(0, min(int(frame), skill.num_frames - 1))
        qpos = np.asarray(skill.qpos[index], dtype=np.float32)
        qvel = np.asarray(skill.qvel[index], dtype=np.float32)
        x, y, z, w = qpos[3:7]
        return RobotState(
            root_pos=qpos[:3].copy(), root_quat=np.array([w, x, y, z], dtype=np.float32),
            dof_pos=qpos[7:].copy(), root_lin_vel=qvel[:3].copy(),
            root_ang_vel=qvel[3:6].copy(), dof_vel=qvel[6:].copy(),
        )

    @staticmethod
    def _noisy_state(state: RobotState, seed: int) -> RobotState:
        rng = np.random.default_rng(seed)
        return RobotState(
            root_pos=np.asarray(state.root_pos).copy(), root_quat=np.asarray(state.root_quat).copy(),
            dof_pos=np.asarray(state.dof_pos) + rng.normal(0.0, 0.01, len(state.dof_pos)),
            root_lin_vel=np.asarray(state.root_lin_vel) + rng.normal(0.0, 0.02, 3),
            root_ang_vel=np.asarray(state.root_ang_vel) + rng.normal(0.0, 0.01, 3),
            dof_vel=np.asarray(state.dof_vel) + rng.normal(0.0, 0.02, len(state.dof_vel)),
        )

    def experiment_2(self) -> None:
        registry, ids = self._prepare_multi_asset_library()
        cfg = self.config["multi_asset"]
        roots = {}
        for state_name, asset_id in cfg["initial_states"].items():
            skill = load_skill(self.paths["skill_library"], asset_id)
            frame = 0 if state_name == "stand" else min(skill.num_frames - 1, int(2.0 * skill.fps))
            roots[state_name] = self._state_from_skill(skill, frame)
        strategies = ["fixed", "priority", "state_match", "full"]
        resolver = SkillResolver(library_root=str(self.run_dir / "multi_asset_library"))
        trials = int(self.config["formal_trials"])
        for state_name, base_state in roots.items():
            for strategy in strategies:
                for index in range(trials):
                    seed = self.base_seed + index

                    def run_selection(
                        state_name=state_name, base_state=base_state,
                        strategy=strategy, seed=seed,
                    ) -> dict:
                        state = self._noisy_state(base_state, seed)
                        entry_state = {
                            "root_height": float(state.root_pos[2]),
                            "root_quat": state.root_quat.tolist(),
                            "dof_pos": state.dof_pos.tolist(),
                            "root_lin_vel": state.root_lin_vel.tolist(),
                        }
                        resolution = resolver.resolve_skill(
                            registry, cfg["action_id"], entry_state=entry_state,
                            strategy=strategy,
                            fixed_asset_id=ids[int(cfg["fixed_index"])],
                        )
                        if resolution.status != "available":
                            raise RuntimeError(resolution.message)
                        selected = load_skill(str(self.run_dir / "multi_asset_library"), resolution.asset_id)
                        tracked = self._track_skill(selected, initial_state=state)
                        return {
                            "initial_state": state_name, "strategy": strategy,
                            "selected_asset_id": resolution.asset_id,
                            "selection_reason": resolution.selection_reason,
                            "selection_time_ms": resolution.selection_elapsed_ns / 1e6,
                            "success": tracked["tracker_success"], **tracked,
                        }

                    condition = f"{state_name}/{strategy}"
                    self._safe_trial("2", condition, seed, run_selection)

    def _transition_registry(self, sequence: list[str], method: str) -> TransitionRegistry:
        raw = self.config["transition_methods"][method]
        specs = {}
        for previous, following in zip(sequence, sequence[1:]):
            spec = TransitionSpec(
                from_skill=previous, to_skill=following, mode=str(raw["mode"]),
                num_frames=raw.get("num_frames"), bridge_skill=raw.get("bridge_skill"),
                pre_bridge_interp_frames=20 if raw["mode"] == "bridge" else None,
                post_bridge_interp_frames=24 if raw["mode"] == "bridge" else None,
                interpolation_mode=str(raw.get("interpolation_mode", "linear")),
                hermite_tension=float(raw.get("hermite_tension", 1.0)),
                reason=f"experiment_{method}",
            )
            specs[(previous, following)] = spec
        return TransitionRegistry(specs)

    def _run_sequence(
        self, sequence: list[str], *, task_id: str, method: str = "retrieval",
        recovery: bool = True, perturbation: dict | None = None,
    ) -> dict:
        config = self._harness()
        config["execution_monitor"]["recovery"]["executable"] = bool(recovery)
        retrieval = bool(self.config["transition_methods"][method].get("retrieval", False))
        config.setdefault("transition_planner", {}).setdefault("bridge_retrieval", {})["enabled"] = retrieval
        config["experiment_perturbations"] = [perturbation] if perturbation else []
        registry, _ = self._prepare_multi_asset_library()
        plan = SkillPlan(
            task_id=task_id,
            sequence=[
                SkillPlanItem(
                    skill=action,
                    duration=(
                        float(self.config["runtime"]["locomotion_duration_s"])
                        if action in {"walk_forward", "sem_run_01"} else None
                    ),
                )
                for action in sequence
            ],
        )
        orchestrator = HarnessOrchestrator(
            runner=self._runner(), skill_registry=registry,
            transition_registry=self._transition_registry(sequence, method),
            motion_adapter=None, config=config,
        )
        started = time.perf_counter()
        results = orchestrator.execute(plan)
        wall = time.perf_counter() - started
        skill_results = [r for r in results if r.segment_type == "skill"]
        successful_skills = sum(bool(r.success) for r in skill_results)
        weighted_frames = sum(r.num_frames for r in skill_results if r.metrics is not None)
        weighted_maje = (
            sum(float(r.metrics.maje) * r.num_frames for r in skill_results if r.metrics is not None)
            / weighted_frames if weighted_frames else None
        )
        transition_results = [r for r in results if r.segment_type == "transition"]
        recovery_results = [r for r in results if r.segment_type == "recovery"]
        transition_metrics = []
        for result in results:
            if not result.log_path or not Path(result.log_path).exists():
                continue
            raw = json.loads(Path(result.log_path).read_text(encoding="utf-8"))
            if raw.get("transition_metrics"):
                transition_metrics.append(raw["transition_metrics"])
        direct_metrics = [
            item for item in orchestrator.transition_diagnostics if item.get("mode") == "direct"
        ]
        transition_metrics.extend(direct_metrics)
        injected_index = next(
            (i for i, event in enumerate(orchestrator.runtime_events)
             if event.get("event_type") == "perturbation_injected"),
            None,
        )
        post_injection = (
            orchestrator.runtime_events[injected_index + 1:] if injected_index is not None else []
        )
        detected = any(event.get("event_type") != "perturbation_injected" for event in post_injection)
        task_success = successful_skills == len(sequence) and all(r.success for r in skill_results)
        failure_reasons = [str(r.failed_reason) for r in results if not r.success and r.failed_reason]
        return {
            "success": task_success,
            "task_success": task_success,
            "failure_category": _failure_category("; ".join(failure_reasons)) if failure_reasons else None,
            "failure_message": "; ".join(failure_reasons) or None,
            "requested_skills": len(sequence),
            "completed_skills": successful_skills,
            "skill_completion_rate": successful_skills / len(sequence),
            "tracking_error": weighted_maje,
            "falls": sum(str(r.failed_reason or "") == "fell" for r in results),
            "simulated_time_s": sum(r.num_frames for r in results) * self._runner().control_dt,
            "wall_time_s": wall,
            "seams": max(0, len(sequence) - 1),
            "seam_successes": max(0, min(len(sequence) - 1, successful_skills - 1)),
            "foot_sliding": sum(
                float(r.metrics.foot_sliding) for r in transition_results if r.metrics is not None
            ),
            "transition_sim_time_s": sum(r.num_frames for r in transition_results) * self._runner().control_dt,
            "dof_position_jump_mean": self._mean_field(transition_metrics, "dof_position_jump_mean"),
            "dof_position_jump_max": self._max_field(transition_metrics, "dof_position_jump_max"),
            "dof_velocity_jump_mean": self._mean_field(transition_metrics, "dof_velocity_jump_mean"),
            "dof_velocity_jump_max": self._max_field(transition_metrics, "dof_velocity_jump_max"),
            "base_velocity_jump": self._mean_field(transition_metrics, "base_velocity_jump"),
            "detected": detected,
            "recovery_triggers": len(recovery_results),
            "recovery_successes": sum(bool(r.success) for r in recovery_results),
            "recovery_time_s": sum(r.num_frames for r in recovery_results) * self._runner().control_dt,
            "runtime_events": orchestrator.runtime_events,
            "asset_selections": orchestrator.asset_selections,
        }

    @staticmethod
    def _mean_field(rows: list[dict], key: str) -> float | None:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        return float(np.mean(values)) if values else None

    @staticmethod
    def _max_field(rows: list[dict], key: str) -> float | None:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        return max(values) if values else None

    def experiment_3(self) -> None:
        for length_text, sequence in self.config["sequences"].items():
            length = int(length_text)
            for index in range(int(self.config["formal_trials"])):
                seed = self.base_seed + index
                self._safe_trial(
                    "3", f"{length}_skills", seed,
                    lambda sequence=list(sequence), length=length, seed=seed: self._run_sequence(
                        sequence, task_id=f"experiment_3_{length}_{seed}",
                        method="retrieval", recovery=True,
                    ),
                )

    def experiment_4(self) -> None:
        sequence = list(self.config["sequences"][5] if 5 in self.config["sequences"] else self.config["sequences"]["5"])
        for method in self.config["transition_methods"]:
            for index in range(int(self.config["formal_trials"])):
                seed = self.base_seed + index
                self._safe_trial(
                    "4", method, seed,
                    lambda method=method, seed=seed: self._run_sequence(
                        sequence, task_id=f"experiment_4_{method}_{seed}",
                        method=method, recovery=False,
                    ),
                )

    def _calibrate_perturbations(self) -> dict[str, float]:
        path = self.run_dir / "perturbation_calibration.json"
        if path.exists():
            selected = {key: float(value) for key, value in json.loads(path.read_text(encoding="utf-8")).items()}
            self._record_calibration(selected)
            return selected
        sequence = list(self.config["sequences"][5] if 5 in self.config["sequences"] else self.config["sequences"]["5"])
        selected = {}
        for kind, raw in self.config["perturbations"].items():
            chosen = float(raw["candidates"][-1])
            for magnitude in raw["candidates"]:
                detections = failures = 0
                for index in range(int(self.config["pilot_trials"])):
                    seed = self.base_seed - 100 + index
                    direction = list(raw.get("direction") or raw.get("axis") or [1.0, 0.0, 0.0])
                    if index % 2:
                        direction = [-float(v) for v in direction]
                    perturbation = {
                        "kind": kind, "magnitude": float(magnitude), "boundary_index": 2,
                        "direction": direction, "axis": direction,
                        **{key: raw[key] for key in ("duration_s", "body_id") if key in raw},
                    }
                    result = self._run_sequence(
                        sequence, task_id=f"calibration_{kind}_{magnitude}_{seed}",
                        method="retrieval", recovery=False, perturbation=perturbation,
                    )
                    detections += int(result["detected"])
                    failures += int(not result["task_success"])
                if detections >= 2 and 1 <= failures <= 2:
                    chosen = float(magnitude)
                    break
            selected[kind] = chosen
        path.write_text(json.dumps(selected, indent=2), encoding="utf-8")
        self._record_calibration(selected)
        return selected

    def _record_calibration(self, selected: dict[str, float]) -> None:
        manifest_path = self.run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("perturbation_calibration") != selected:
            manifest["perturbation_calibration"] = selected
            manifest_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    def experiment_5(self) -> None:
        sequence = list(self.config["sequences"][5] if 5 in self.config["sequences"] else self.config["sequences"]["5"])
        calibrated = self._calibrate_perturbations()
        trials = int(self.config["recovery_trials"])
        for kind, magnitude in calibrated.items():
            raw = self.config["perturbations"][kind]
            for recovery in (False, True):
                for index in range(trials):
                    seed = self.base_seed + index
                    direction = list(raw.get("direction") or raw.get("axis") or [1.0, 0.0, 0.0])
                    if index % 2:
                        direction = [-float(v) for v in direction]
                    perturbation = {
                        "kind": kind, "magnitude": magnitude,
                        "boundary_index": index % 4 + 1,
                        "direction": direction, "axis": direction,
                        **{key: raw[key] for key in ("duration_s", "body_id") if key in raw},
                    }
                    condition = f"{kind}/recovery_{'on' if recovery else 'off'}"
                    self._safe_trial(
                        "5", condition, seed,
                        lambda recovery=recovery, perturbation=perturbation, seed=seed, kind=kind: {
                            **self._run_sequence(
                                sequence, task_id=f"experiment_5_{kind}_{recovery}_{seed}",
                                method="retrieval", recovery=recovery,
                                perturbation=perturbation,
                            ),
                            "perturbation": perturbation,
                            "recovery_enabled": recovery,
                        },
                    )

    def experiment_6(self) -> None:
        skills = [
            load_skill(self.paths["skill_library"], path.name)
            for path in sorted((REPO_ROOT / self.paths["skill_library"]).iterdir())
            if path.is_dir() and (path / "metadata.yaml").exists()
        ]
        if not skills:
            raise RuntimeError("no real skills available for efficiency experiment")
        raw = self.config["efficiency"]
        action_count = int(raw["action_count"])
        rng = np.random.default_rng(self.base_seed)
        base_state = self._state_from_skill(skills[0], 0)
        skill_by_id = {str(skill.asset_id): skill for skill in skills}
        for size in raw["sizes"]:
            records = []
            by_action: dict[str, list[dict]] = {}
            for index in range(int(size)):
                skill = skills[index % len(skills)]
                action = f"bench_{index % action_count:02d}"
                record = {
                    "catalog_id": f"catalog_{size}_{index:04d}",
                    "action_id": action, "asset_id": str(skill.asset_id),
                    "valid": bool(skill.quality.get("runtime_valid", True)),
                    "priority": int(100 - index % 7),
                    "entry_dof": np.asarray(skill.qpos[0, 7:], dtype=np.float32),
                    "entry_vel": np.asarray(skill.qvel[0, :3], dtype=np.float32),
                    "entry_height": float(skill.qpos[0, 2]),
                }
                records.append(record)
                by_action.setdefault(action, []).append(record)
            query_actions = [f"bench_{int(v):02d}" for v in rng.integers(0, action_count, size=int(raw["warmup"]) + int(raw["batches"]) * int(raw["queries_per_batch"]))]

            def query(action: str, timings: dict[str, list[int]]) -> None:
                started = time.perf_counter_ns(); candidates = by_action[action]
                timings["action_lookup"].append(time.perf_counter_ns() - started)
                started = time.perf_counter_ns(); eligible = [item for item in candidates if item["valid"]]
                timings["asset_filter"].append(time.perf_counter_ns() - started)
                started = time.perf_counter_ns()
                selected = min(
                    eligible,
                    key=lambda item: (
                        float(np.mean(np.abs(item["entry_dof"] - base_state.dof_pos)))
                        + 0.2 * float(np.linalg.norm(item["entry_vel"] - base_state.root_lin_vel))
                        + 0.8 * abs(item["entry_height"] - float(base_state.root_pos[2]))
                    ),
                )
                timings["state_match"].append(time.perf_counter_ns() - started)
                started = time.perf_counter_ns()
                skill = skill_by_id[selected["asset_id"]]
                motion = skill.to_gmt_motion()
                frames = slice_motion_to_reference_frames(motion, 0, min(motion.num_frames, 90))
                frames = reanchor_reference_frames(
                    frames, base_state,
                    {"root_reference_mode": "absolute_root", "reanchor_yaw_only": True},
                )
                timings["trajectory_prepare"].append(time.perf_counter_ns() - started)
                started = time.perf_counter_ns()
                target = KinematicFrame(
                    root_pos=frames.root_pos[0], root_quat=frames.root_rot[0],
                    dof_pos=frames.dof_pos[0], local_body_pos=None,
                )
                interpolate_reference_frames(target, target, 24, frames.fps)
                timings["transition_compute"].append(time.perf_counter_ns() - started)

            warmup_timings = {key: [] for key in (
                "action_lookup", "asset_filter", "state_match", "trajectory_prepare", "transition_compute"
            )}
            for action in query_actions[:int(raw["warmup"])]:
                query(action, warmup_timings)
            cursor = int(raw["warmup"])
            for batch in range(int(raw["batches"])):
                timings = {key: [] for key in warmup_timings}
                end_to_end = []
                gc_enabled = gc.isenabled()
                gc.disable()
                try:
                    for action in query_actions[cursor:cursor + int(raw["queries_per_batch"])]:
                        started = time.perf_counter_ns()
                        query(action, timings)
                        end_to_end.append(time.perf_counter_ns() - started)
                finally:
                    if gc_enabled:
                        gc.enable()
                cursor += int(raw["queries_per_batch"])
                timings["total_online"] = end_to_end
                for module, samples in timings.items():
                    self._safe_trial(
                        "6", f"{size}/{module}", self.base_seed + batch,
                        lambda size=size, module=module, batch=batch, samples=samples: {
                            "success": True, "asset_count": int(size), "module": module,
                            "batch": batch, "samples_ns": samples,
                            "mean_ms": float(np.mean(samples)) / 1e6,
                            "p95_ms": float(_percentile95(samples)) / 1e6,
                        },
                    )

    def run(self, experiment: str) -> None:
        selected = list("123456") if experiment == "all" else [experiment]
        for number in selected:
            getattr(self, f"experiment_{number}")()
            self.write_reports()

    def _summary(self) -> dict:
        rows = self.store.rows
        summary: dict[str, Any] = {"run_id": self.config["run_id"], "experiments": {}}
        for number in "123456":
            experiment_rows = [row for row in rows if row.get("experiment") == number]
            grouped: dict[str, list[dict]] = {}
            for row in experiment_rows:
                grouped.setdefault(str(row["condition"]), []).append(row)
            table = []
            for condition, items in sorted(grouped.items()):
                total = len(items)
                succeeded = sum(bool(item.get("success")) for item in items)
                row = {
                    "condition": condition, "successes": succeeded, "total": total,
                    "success_rate": succeeded / total if total else None,
                    "success_ci95": _wilson(succeeded, total),
                    "failures": self._failure_counts(items),
                }
                if number == "1":
                    converted = sum(bool(item.get("conversion_success")) for item in items)
                    tracker = sum(bool(item.get("tracker_success")) for item in items)
                    row.update({
                        "conversion_successes": converted,
                        "conversion_rate": converted / total if total else None,
                        "tracker_successes": tracker,
                        "tracker_rate": tracker / converted if converted else None,
                        "processing_time_ms": _continuous(item.get("processing_time_ms") for item in items),
                    })
                elif number == "2":
                    falls = sum(bool(item.get("fell")) for item in items)
                    row.update({
                        "falls": falls, "fall_rate": falls / total if total else None,
                        "tracking_error": _continuous(item.get("tracking_error") for item in items),
                        "selected_assets": self._counts(item.get("selected_asset_id") for item in items),
                    })
                elif number == "3":
                    completed = sum(int(item.get("completed_skills", 0)) for item in items)
                    # Failed trials still contribute their planned skills to the denominator.
                    requested = total * int(condition.split("_", 1)[0])
                    row.update({
                        "completed_skills": completed, "requested_skills": requested,
                        "skill_completion_rate": completed / requested if requested else None,
                        "falls": sum(int(item.get("falls", 0)) for item in items),
                        "tracking_error": _continuous(item.get("tracking_error") for item in items),
                        "wall_time_s": _continuous(item.get("wall_time_s") for item in items),
                        "simulated_time_s": _continuous(item.get("simulated_time_s") for item in items),
                    })
                elif number == "4":
                    # The fixed five-skill sequence always has four requested boundaries.
                    seams = total * 4
                    seam_successes = sum(int(item.get("seam_successes", 0)) for item in items)
                    row.update({
                        "seam_successes": seam_successes, "seams": seams,
                        "seam_success_rate": seam_successes / seams if seams else None,
                        **{key: _continuous(item.get(key) for item in items) for key in (
                            "dof_position_jump_mean", "dof_position_jump_max",
                            "dof_velocity_jump_mean", "dof_velocity_jump_max",
                            "base_velocity_jump", "tracking_error", "foot_sliding",
                            "transition_sim_time_s", "wall_time_s",
                        )},
                    })
                elif number == "5":
                    detected = sum(bool(item.get("detected")) for item in items)
                    triggers = sum(int(item.get("recovery_triggers", 0)) for item in items)
                    recovery_successes = sum(int(item.get("recovery_successes", 0)) for item in items)
                    row.update({
                        "detections": detected, "injections": total,
                        "detection_rate": detected / total if total else None,
                        "recovery_triggers": triggers,
                        "recovery_successes": recovery_successes,
                        "recovery_success_rate": recovery_successes / triggers if triggers else None,
                        "recovery_time_s": _continuous(item.get("recovery_time_s") for item in items),
                    })
                elif number == "6":
                    samples = [float(v) for item in items for v in item.get("samples_ns", [])]
                    row.update({
                        "samples": len(samples),
                        "mean_ms": float(np.mean(samples)) / 1e6 if samples else None,
                        "p95_ms": float(_percentile95(samples)) / 1e6 if samples else None,
                    })
                table.append(row)
            if number == "5":
                self._add_rescue_rates(table, experiment_rows)
            if number == "4":
                direct = next((item for item in table if item["condition"] == "direct"), None)
                if direct:
                    for item in table:
                        for metric in ("transition_sim_time_s", "wall_time_s"):
                            baseline = (direct.get(metric) or {}).get("mean")
                            current = (item.get(metric) or {}).get("mean")
                            item[f"extra_{metric}_mean"] = (
                                current - baseline
                                if item.get("successes", 0) and baseline is not None and current is not None
                                else None
                            )
            summary["experiments"][number] = table
        return summary

    @staticmethod
    def _counts(values: Iterable[Any]) -> dict[str, int]:
        out: dict[str, int] = {}
        for value in values:
            if value is None:
                continue
            out[str(value)] = out.get(str(value), 0) + 1
        return out

    @staticmethod
    def _failure_counts(items: list[dict]) -> dict[str, int]:
        return ExperimentSuite._counts(
            item.get("failure_category")
            or _failure_category(item.get("tracker_failure") or item.get("failure_message") or "runtime")
            for item in items if not item.get("success")
        )

    @staticmethod
    def _add_rescue_rates(table: list[dict], rows: list[dict]) -> None:
        by_kind_seed = {}
        for item in rows:
            kind = str(item["condition"]).split("/")[0]
            by_kind_seed.setdefault((kind, int(item["seed"])), {})[
                bool(item.get("recovery_enabled"))
            ] = bool(item.get("task_success"))
        rescue = {}
        for (kind, _seed), pair in by_kind_seed.items():
            if False in pair and not pair[False]:
                rescue.setdefault(kind, [0, 0])[1] += 1
                rescue[kind][0] += int(bool(pair.get(True)))
        for row in table:
            kind = row["condition"].split("/")[0]
            num, denom = rescue.get(kind, [0, 0])
            row["rescued_tasks"] = num
            row["rescuable_tasks"] = denom
            row["task_rescue_rate"] = num / denom if denom else None

    @staticmethod
    def _flat(value: Any) -> str | int | float | None:
        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        if isinstance(value, list):
            return json.dumps(value, ensure_ascii=False)
        return value

    def write_reports(self) -> None:
        summary = self._summary()
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        tables_dir = self.run_dir / "tables"
        tables_dir.mkdir(exist_ok=True)
        for number, rows in summary["experiments"].items():
            keys = sorted({key for row in rows for key in row})
            with (tables_dir / f"experiment_{number}.csv").open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=keys)
                writer.writeheader()
                for row in rows:
                    writer.writerow({key: self._flat(row.get(key)) for key in keys})
        report = self._markdown_report(summary)
        report_path = REPO_ROOT / self.paths["final_report"]
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")

    def _markdown_report(self, summary: dict) -> str:
        titles = {
            "1": "多源动作接入", "2": "同一动作资产选择", "3": "多技能连续执行",
            "4": "动作衔接", "5": "运行监测与恢复", "6": "运行效率",
        }
        lines = [
            "# HumaSkill 六组实验结果", "",
            f"- 运行 ID：`{self.config['run_id']}`",
            f"- 配置 SHA-256：`{self.config_digest}`",
            f"- 原始记录：`{len(self.store.rows)}` 条", "",
            "> 比例均保留分子/分母；失败样本不会从分母中删除。", "",
        ]
        for number in "123456":
            lines.extend([f"## {number}. {titles[number]}", ""])
            rows = summary["experiments"][number]
            if not rows:
                lines.extend(["尚未运行。", ""])
                continue
            if number == "1":
                lines.extend([
                    "| 来源 | 转换成功 | Tracker 通过 | 平均转换时间 (ms) | 失败分类 |",
                    "|---|---:|---:|---:|---|",
                ])
                for row in rows:
                    lines.append(
                        f"| {row['condition']} | {row['conversion_successes']}/{row['total']} "
                        f"({self._pct(row.get('conversion_rate'))}) | "
                        f"{row['tracker_successes']}/{row['conversion_successes']} "
                        f"({self._pct(row.get('tracker_rate'))}) | "
                        f"{self._metric(row.get('processing_time_ms'))} | "
                        f"{json.dumps(row.get('failures', {}), ensure_ascii=False)} |"
                    )
            elif number == "2":
                lines.extend([
                    "| 初态/策略 | 选中资产（次数） | 执行成功 | 平均 MAJE [95% CI] | 跌倒 |",
                    "|---|---|---:|---:|---:|",
                ])
                for row in rows:
                    lines.append(
                        f"| {row['condition']} | {json.dumps(row.get('selected_assets', {}), ensure_ascii=False)} | "
                        f"{self._success_metric(row)} | {self._metric(row.get('tracking_error'))} | "
                        f"{row.get('falls', 0)}/{row['total']} ({self._pct(row.get('fall_rate'))}) |"
                    )
            elif number == "3":
                lines.extend([
                    "| 任务 | 任务成功 [Wilson 95% CI] | 技能完成 | MAJE [95% CI] | 跌倒 | 仿真时长 (s) | 墙钟 (s) |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ])
                for row in rows:
                    lines.append(
                        f"| {row['condition']} | {self._success_metric(row)} | "
                        f"{row['completed_skills']}/{row['requested_skills']} ({self._pct(row.get('skill_completion_rate'))}) | "
                        f"{self._metric(row.get('tracking_error'))} | {row.get('falls', 0)} | "
                        f"{self._metric(row.get('simulated_time_s'))} | {self._metric(row.get('wall_time_s'))} |"
                    )
            elif number == "4":
                lines.extend([
                    "| 方法 | 衔接成功 | 位置跳变 均值/最大 | 速度跳变 均值/最大 | MAJE | 脚滑 | 额外仿真/墙钟 (s) | 失败 |",
                    "|---|---:|---:|---:|---:|---:|---:|---|",
                ])
                for row in rows:
                    lines.append(
                        f"| {row['condition']} | {row['seam_successes']}/{row['seams']} ({self._pct(row.get('seam_success_rate'))}) | "
                        f"{self._metric(row.get('dof_position_jump_mean'))} / {self._metric(row.get('dof_position_jump_max'))} | "
                        f"{self._metric(row.get('dof_velocity_jump_mean'))} / {self._metric(row.get('dof_velocity_jump_max'))} | "
                        f"{self._metric(row.get('tracking_error'))} | {self._metric(row.get('foot_sliding'))} | "
                        f"{self._fmt(row.get('extra_transition_sim_time_s_mean'))} / {self._fmt(row.get('extra_wall_time_s_mean'))} | "
                        f"{json.dumps(row.get('failures', {}), ensure_ascii=False)} |"
                    )
            elif number == "5":
                lines.extend([
                    "| 扰动/恢复 | 检测 | 恢复触发 | 恢复成功 | 任务挽救 | 恢复耗时 (s) | 任务成功 |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ])
                for row in rows:
                    lines.append(
                        f"| {row['condition']} | {row['detections']}/{row['injections']} ({self._pct(row.get('detection_rate'))}) | "
                        f"{row['recovery_triggers']} | {row['recovery_successes']}/{row['recovery_triggers']} "
                        f"({self._pct(row.get('recovery_success_rate'))}) | "
                        f"{row['rescued_tasks']}/{row['rescuable_tasks']} ({self._pct(row.get('task_rescue_rate'))}) | "
                        f"{self._metric(row.get('recovery_time_s'))} | {self._success_metric(row)} |"
                    )
            elif number == "6":
                lines.extend(["| 条件 | 样本数 | 平均延迟 (ms) | P95 (ms) |", "|---|---:|---:|---:|"])
                for row in rows:
                    lines.append(f"| {row['condition']} | {row.get('samples', 0)} | {self._fmt(row.get('mean_ms'))} | {self._fmt(row.get('p95_ms'))} |")
            lines.extend(["", f"详细指标：[`experiment_{number}.csv`](../../outputs/experiments/{self.config['run_id']}/tables/experiment_{number}.csv)", ""])
        lines.extend([
            "## 可复现信息", "",
            f"完整 manifest、原始 JSONL 和汇总 JSON 位于 `outputs/experiments/{self.config['run_id']}/`。", "",
        ])
        return "\n".join(lines)

    @staticmethod
    def _fmt(value: Any) -> str:
        return "—" if value is None else f"{float(value):.6f}"

    @staticmethod
    def _metric(value: Any) -> str:
        if not isinstance(value, dict) or value.get("mean") is None:
            return "—"
        ci = value.get("ci95") or [None, None]
        if ci[0] is None:
            return f"{float(value['mean']):.6f}"
        return f"{float(value['mean']):.6f} [{float(ci[0]):.6f}, {float(ci[1]):.6f}]"

    @staticmethod
    def _success_metric(row: dict) -> str:
        ci = row.get("success_ci95") or [None, None]
        suffix = ""
        if ci[0] is not None:
            suffix = f"; CI {100.0 * float(ci[0]):.1f}–{100.0 * float(ci[1]):.1f}%"
        return (
            f"{row['successes']}/{row['total']} "
            f"({100.0 * float(row['success_rate']):.2f}%{suffix})"
        )

    @staticmethod
    def _pct(value: Any) -> str:
        return "—" if value is None else f"{100.0 * float(value):.2f}%"


def self_check() -> None:
    assert _percentile95(range(1, 101)) == 95.0
    lo, hi = _wilson(5, 10)
    assert 0.0 < lo < 0.5 < hi < 1.0
    assert _failure_category("robot fell") == "fall"
    candidates = [
        {"priority": 10, "state_score": 0.0, "quality_score": 3.0,
         "record": SkillResolveRecord("walk", "available", "skill", asset_id="fixed")},
        {"priority": 100, "state_score": 3.0, "quality_score": 0.0,
         "record": SkillResolveRecord("walk", "available", "skill", asset_id="priority")},
        {"priority": 50, "state_score": 0.1, "quality_score": 0.1,
         "record": SkillResolveRecord("walk", "available", "skill", asset_id="full")},
    ]
    SkillResolver._score_candidates(candidates)
    assert min(candidates, key=lambda item: -item["priority"])["record"].asset_id == "priority"
    assert min(candidates, key=lambda item: item["state_score"])["record"].asset_id == "fixed"
    assert min(candidates, key=lambda item: item["full_score"])["record"].asset_id == "full"
    assert next(item for item in candidates if item["record"].asset_id == "fixed")
    with tempfile.TemporaryDirectory() as directory:
        store = TrialStore(Path(directory) / "rows.jsonl", resume=True)
        store.append({"trial_key": "x", "success": True})
        store.append({"trial_key": "x", "success": False})
        assert len(TrialStore(Path(directory) / "rows.jsonl", resume=True).rows) == 1
    print("experiment self-check passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--experiment", choices=["all", "1", "2", "3", "4", "5", "6"], default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.self_check:
        self_check()
        return 0
    ExperimentSuite((REPO_ROOT / args.config).resolve(), resume=args.resume).run(args.experiment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
