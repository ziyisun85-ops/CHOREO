"""Validation Gate check functions."""
from __future__ import annotations

from functools import lru_cache
import atexit
import json
from pathlib import Path
from time import time_ns
from typing import Any, Dict

import numpy as np
import yaml

from source_adapter.skill import Skill, load_skill
from source_adapter.diffusion.humanml3d_retarget import (
    G1_DOF_INDICES,
    load_joint_limits,
)
from source_adapter.validation_gate.approval_record import CheckResult


REQUIRED_FEATURES = {
    "qvel",
    "root_linear_velocity_world",
    "root_linear_velocity_heading",
    "root_angular_velocity",
    "heading",
    "left_foot_contact",
    "right_foot_contact",
    "foot_contact_confidence",
    "entry_window",
    "exit_window",
}
REPO_ROOT = Path(__file__).resolve().parents[2]


class _PersistentValidationRuntime:
    """Reuse real Tracker workers across one SourceAdapterAgent batch."""

    def __init__(self, gmt_config: str) -> None:
        from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
        from execution_runtime.tracker.registry import (
            CompatibilityMatrix,
            TrackerFactory,
            TrackerRegistry,
            TrackerRouter,
        )

        config = yaml.safe_load(Path(gmt_config).read_text(encoding="utf-8")) or {}
        self.runner = GMTTrackingRunner(
            gmt_root=config["gmt"]["root"],
            robot=config["gmt"].get("robot", "g1"),
            device=config["gmt"].get("device", "auto"),
            model_path=config["gmt"].get("model_path"),
            policy_path=config["gmt"].get("policy_path"),
            fall_config=config.get("fall_detection"),
            render=False,
        )
        tracker_config = config.get("trackers", {}) or {}
        registry = TrackerRegistry.from_directory(
            tracker_config.get("profiles_dir", "configs/trackers")
        )
        factory = TrackerFactory(registry, repo_root=REPO_ROOT, gmt_runner=self.runner)
        self.router = TrackerRouter(
            registry,
            factory,
            CompatibilityMatrix(
                tracker_config.get(
                    "compatibility_matrix",
                    "assets/trackers/compatibility_matrix.json",
                )
            ),
        )
        self.router.initialize()
        self.initial_state = self.router.get_state()
        atexit.register(self.close)

    def run(
        self,
        *,
        harness: dict,
        sequence_path: Path,
        skills_path: Path,
        transitions_path: Path,
    ) -> tuple[int, str]:
        from execution_runtime.orchestrator import HarnessOrchestrator
        from execution_runtime.skill_resolver import SkillResolver
        from execution_runtime.transition.registry import TransitionRegistry
        from task_plan.skill_plan import parse_task_sequence
        from task_plan.skill_registry import SkillRegistry

        self.router.active_tracker_id = self.router.registry.default_tracker_id
        self.router.reset(self.initial_state)
        plan = parse_task_sequence(sequence_path)
        skills = SkillRegistry.from_yaml(skills_path)
        skills.validate(plan)
        transitions = TransitionRegistry.from_yaml(transitions_path)
        SkillResolver(
            library_root=harness.get("skill", {}).get(
                "library_root", "assets/actions/skills"
            )
        ).ensure_available(
            skill_registry=skills,
            skill_plan=plan,
            transition_registry=transitions,
            config=harness,
        )
        orchestrator = HarnessOrchestrator(
            runner=self.runner,
            skill_registry=skills,
            transition_registry=transitions,
            motion_adapter=None,
            config=harness,
            tracker_adapter=self.router,
        )
        results = orchestrator.execute(plan)
        lines = [
            f"{result.segment_id} success={result.success} failed_reason={result.failed_reason}"
            for result in results
        ]
        return (0 if all(result.success for result in results) else 1), "\n".join(lines)

    def close(self) -> None:
        self.router.close()


@lru_cache(maxsize=4)
def _persistent_validation_runtime(gmt_config: str) -> _PersistentValidationRuntime:
    return _PersistentValidationRuntime(gmt_config)


def _candidate_root(candidate_dir: str | Path) -> tuple[str, str]:
    path = Path(candidate_dir)
    return str(path.parent), path.name


def check_schema(candidate_dir: str | Path) -> tuple[CheckResult, Skill | None]:
    try:
        root, name = _candidate_root(candidate_dir)
        motion = load_skill(root, name)
        return CheckResult("schema", "pass", "load_skill passed"), motion
    except Exception as exc:  # noqa: BLE001
        return CheckResult("schema", "error", str(exc)), None


def check_features(motion: Skill) -> CheckResult:
    missing = REQUIRED_FEATURES - set(motion.features)
    if missing:
        return CheckResult("features", "fail", f"missing features: {sorted(missing)}")
    for name, value in motion.features.items():
        arr = np.asarray(value)
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            return CheckResult("features", "fail", f"non-finite feature: {name}")
    if not np.all(np.isfinite(motion.qpos)) or not np.all(np.isfinite(motion.qvel)):
        return CheckResult("features", "fail", "non-finite qpos/qvel")
    return CheckResult("features", "pass", "features finite and complete")


def check_joint_limits(
    motion: Skill,
    robot_xml_path: str = "assets/robots/g1/g1.xml",
) -> CheckResult:
    try:
        limits = load_joint_limits(robot_xml_path, list(G1_DOF_INDICES.keys()))
    except Exception as exc:  # noqa: BLE001
        return CheckResult("joint_limits", "error", str(exc))
    offenders: Dict[str, Dict[str, float]] = {}
    dof = np.asarray(motion.dof_pos, dtype=np.float32)
    for joint_name, idx in G1_DOF_INDICES.items():
        lo, hi = limits[joint_name]
        values = dof[:, idx]
        vmin = float(np.min(values))
        vmax = float(np.max(values))
        if vmin < lo - 1e-5 or vmax > hi + 1e-5:
            offenders[joint_name] = {"min": vmin, "max": vmax, "lo": lo, "hi": hi}
    if offenders:
        return CheckResult("joint_limits", "fail", "joint limit violation", offenders)
    return CheckResult("joint_limits", "pass", "all DOF values within XML limits")


def check_contact(motion: Skill) -> CheckResult:
    left = np.asarray(motion.features.get("left_foot_contact", []), dtype=np.float32)
    right = np.asarray(motion.features.get("right_foot_contact", []), dtype=np.float32)
    if left.shape != (motion.num_frames,) or right.shape != (motion.num_frames,):
        return CheckResult("contact", "warning", "contact arrays missing or wrong shape")
    switches = int(np.sum(np.abs(np.diff(left))) + np.sum(np.abs(np.diff(right))))
    status = "warning" if switches > max(20, motion.num_frames // 2) else "pass"
    return CheckResult(
        "contact",
        status,
        f"foot contact switch count={switches}",
        {"switches": switches},
    )


def check_semantic_root_height(motion: Skill) -> CheckResult:
    """Apply the root-height contract for the motion's semantics."""
    text = " ".join(
        str(value or "")
        for value in (
            motion.action_id,
            motion.name,
            motion.role.skill_type,
            motion.role.recovery_tag,
            motion.semantic_metadata.get("semantic_label"),
            motion.semantic_metadata.get("description"),
            motion.source.metadata.get("coarse_label"),
        )
    ).lower()
    low_pose = any(
        token in text
        for token in ("crouch", "squat", "crawl", "lie", "lying", "fall", "get_up", "getup")
    )
    heights = np.asarray(motion.root_pos[:, 2], dtype=np.float32)
    minimum = float(np.min(heights))
    final = float(np.mean(heights[-min(5, motion.num_frames) :]))
    floor = -0.05 if low_pose else 0.20
    if minimum < floor:
        return CheckResult(
            "semantic_root_height",
            "fail",
            f"root height {minimum:.3f} below semantic floor {floor:.3f}",
            {"minimum_root_height": minimum, "semantic_floor": floor, "low_pose": low_pose},
        )
    recovery = any(token in text for token in ("fall", "get_up", "getup", "recover"))
    if recovery and final < 0.55:
        return CheckResult(
            "semantic_root_height",
            "fail",
            f"recovery terminal root height {final:.3f} is not standing",
            {"minimum_root_height": minimum, "terminal_root_height": final, "low_pose": True},
        )
    return CheckResult(
        "semantic_root_height",
        "pass",
        "semantic-aware low-pose and terminal-height contract passed",
        {"minimum_root_height": minimum, "terminal_root_height": final, "low_pose": low_pose},
    )


def check_semantic_phases(motion: Skill) -> CheckResult:
    """Reject truncated discrete clips and record full-cycle/contact evidence."""
    start = int(motion.boundaries.default_start_frame or 0)
    end = int(motion.boundaries.default_end_frame or motion.num_frames)
    if start != 0 or end != motion.num_frames:
        return CheckResult(
            "semantic_phases",
            "fail",
            f"stored execution range [{start}, {end}) does not preserve the full trajectory",
            {"num_frames": motion.num_frames},
        )
    text = f"{motion.action_id or ''} {motion.name} {motion.semantic_metadata.get('semantic_label', '')}".lower()
    discrete = any(
        token in text
        for token in ("kick", "jump", "punch", "fight", "crouch", "squat", "fall", "get_up", "getup")
    )
    if discrete and motion.num_frames < max(12, int(round(0.4 * motion.fps))):
        return CheckResult(
            "semantic_phases",
            "fail",
            "discrete motion is too short to retain preparation, action, and recovery",
            {"num_frames": motion.num_frames, "discrete": True},
        )
    left = np.asarray(motion.features.get("left_foot_contact", []), dtype=bool)
    right = np.asarray(motion.features.get("right_foot_contact", []), dtype=bool)
    switches = (
        int(np.count_nonzero(np.diff(left.astype(np.int8))))
        + int(np.count_nonzero(np.diff(right.astype(np.int8))))
        if left.shape == right.shape == (motion.num_frames,)
        else 0
    )
    return CheckResult(
        "semantic_phases",
        "pass",
        "full trajectory retained; contact phases measured without cropping",
        {
            "num_frames": motion.num_frames,
            "discrete": discrete,
            "contact_phase_switches": switches,
            "start_contact_phase": [bool(left[0]), bool(right[0])] if left.size else None,
            "end_contact_phase": [bool(left[-1]), bool(right[-1])] if left.size else None,
        },
    )


def check_single_skill(
    candidate_dir: str | Path,
    gmt_config: str,
    run_gmt_checks: bool = True,
) -> CheckResult:
    if not run_gmt_checks:
        return CheckResult("single_skill_rollout", "warning", "GMT rollout skipped")
    try:
        result = _validate_candidate_runtime(
            str(Path(candidate_dir).resolve()),
            str(Path(gmt_config).resolve()),
        )
        status = "pass" if result["single_skill_ok"] else "fail"
        return CheckResult(
            "single_skill_rollout",
            status,
            str(result.get("single_skill_reason") or ""),
            result,
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult("single_skill_rollout", "error", str(exc))


def check_stand_skill_stand(
    candidate_dir: str | Path,
    gmt_config: str,
    run_gmt_checks: bool = True,
) -> CheckResult:
    if not run_gmt_checks:
        return CheckResult("stand_skill_stand", "warning", "stand->skill->stand skipped")
    try:
        result = _validate_candidate_runtime(
            str(Path(candidate_dir).resolve()),
            str(Path(gmt_config).resolve()),
        )
        status = "pass" if result["stand_transition_ok"] else "warning"
        return CheckResult(
            "stand_skill_stand",
            status,
            str(result.get("stand_transition_reason") or ""),
            result,
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult("stand_skill_stand", "error", str(exc))


def _full_coverage_failures(candidate_results: list[dict], num_frames: int) -> list[str]:
    return [
        (
            f"incomplete_reference_coverage:[{result.get('start_frame')},"
            f"{result.get('end_frame')})/{num_frames}"
        )
        for result in candidate_results
        if int(result.get("start_frame", -1)) != 0
        or int(result.get("end_frame", -1)) != int(num_frames)
    ]


@lru_cache(maxsize=64)
def _validate_candidate_runtime(candidate_dir: str, gmt_config: str) -> Dict[str, Any]:
    """Run the existing real GMT harness once for both admission checks."""
    candidate = Path(candidate_dir)
    motion = load_skill(str(candidate.parent), candidate.name)
    action_id = str(motion.action_id or motion.name)
    asset_id = str(motion.asset_id or candidate.name)
    bridge_id = "stable_stand_bridge"
    output_root = REPO_ROOT / "outputs" / "validation_gate" / asset_id / "runtime"
    config_root = output_root / "configs"
    runs_root = output_root / "runs"
    config_root.mkdir(parents=True, exist_ok=True)

    harness = yaml.safe_load(Path(gmt_config).read_text(encoding="utf-8")) or {}
    harness.setdefault("runtime", {})["output_root"] = str(runs_root)
    harness.setdefault("skill", {})["library_root"] = "assets/actions/skills"
    # Admission is a whole-asset audit. Runtime pose search is useful for
    # choreography, but here it previously validated only the last 2-5 frames.
    harness.setdefault("matching", {})["mode"] = "static"
    harness.setdefault("execution_monitor", {}).setdefault("recovery", {})[
        "executable"
    ] = False
    harness_path = config_root / "harness.yaml"
    harness_path.write_text(yaml.safe_dump(harness, sort_keys=False), encoding="utf-8")

    production = yaml.safe_load(
        (REPO_ROOT / "configs" / "skills.yaml").read_text(encoding="utf-8")
    ) or {}
    bridge = dict((production.get("skills") or {}).get(bridge_id) or {})
    if not bridge:
        raise ValueError(f"production registry is missing {bridge_id}")
    skills = dict(production.get("skills") or {})
    skills[action_id] = {
            "description": action_id.replace("_", " "),
            "role": {
                "planner_visible": False,
                "skill_type": str(motion.role.skill_type),
                "recovery_tag": str(motion.role.recovery_tag),
            },
            "sources": [
                {
                    "source_type": "skill",
                    "asset_id": asset_id,
                    "skills_root": str(candidate.parent.resolve()),
                    "priority": 100,
                    "validation": {
                        "single_skill": {"status": "passed"},
                        "stand_transition": {"status": "pending"},
                    },
                }
            ],
            "execution": {
                "default_start_frame": 0,
                "default_end_frame": None,
                "fps": float(motion.fps),
            },
        }
    skills[bridge_id] = bridge
    skills_path = config_root / "skills.yaml"
    skills_path.write_text(
        yaml.safe_dump({"version": 2, "skills": skills}, sort_keys=False),
        encoding="utf-8",
    )
    # Keep every attempt; a failed rerun must never reuse an older run_summary.
    task_id = f"gate_{asset_id}_{time_ns()}"
    sequence_path = config_root / "sequence.yaml"
    sequence_path.write_text(
        yaml.safe_dump(
            {
                "task_id": task_id,
                "sequence": [{"skill": action_id}, {"skill": bridge_id}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    transitions_path = config_root / "transitions.yaml"
    transitions_path.write_text(
        yaml.safe_dump(
            {
                "task_id": task_id,
                "transitions": [
                    {
                        "from_skill": action_id,
                        "to_skill": bridge_id,
                        "mode": "interpolation",
                        "num_frames": 24,
                        "interpolation_mode": "hermite",
                        "hermite_tension": 1.0,
                        "reason": "source_adapter_admission",
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    driver_log = output_root / "driver.log"
    try:
        returncode, log = _persistent_validation_runtime(gmt_config).run(
            harness=harness,
            sequence_path=sequence_path,
            skills_path=skills_path,
            transitions_path=transitions_path,
        )
        driver_log.write_text(log + "\n", encoding="utf-8")
    except Exception as exc:
        driver_log.write_text(
            f"{type(exc).__name__}: {exc}\n",
            encoding="utf-8",
        )
        raise
    run_dir = runs_root / task_id
    summary_path = run_dir / "run_summary.json"
    if not summary_path.is_file():
        raise RuntimeError(
            f"Tracker admission produced no run_summary (returncode={returncode})"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    candidate_results = []
    for path in run_dir.glob("skill_*/result.json"):
        result = json.loads(path.read_text(encoding="utf-8"))
        if str(result.get("action_id") or result.get("skill_name") or "") == action_id:
            candidate_results.append(result)
    if not candidate_results:
        raise RuntimeError(f"GMT admission produced no result for {action_id}")

    thresholds = dict(harness.get("execution_monitor") or {})
    max_tracking = float(thresholds.get("max_tracking_maje", 0.20))
    max_slip = float(thresholds.get("max_foot_slip_speed_mps", 0.20))
    metric_failures = []
    coverage_failures = _full_coverage_failures(candidate_results, motion.num_frames)
    tracker_attempts = []
    for result in candidate_results:
        metrics = dict(result.get("metrics") or {})
        if float(metrics.get("maje", 0.0) or 0.0) > max_tracking:
            metric_failures.append(f"maje>{max_tracking}")
        slip = float(
            metrics.get("foot_sliding_mean_mps", metrics.get("foot_sliding", 0.0))
            or 0.0
        )
        if slip > max_slip:
            metric_failures.append(f"foot_slip>{max_slip}")
        if float(metrics.get("joint_limit_violation_frame_ratio", 0.0) or 0.0) > 0.001:
            metric_failures.append("joint_limit_violation_frame_ratio>0.001")
        tracker_report = dict(
            (result.get("diagnostics") or {}).get("tracker_report")
            or result.get("tracking_report")
            or {}
        )
        tracker_attempts.extend(list(tracker_report.get("attempts") or []))

    real_tracker_pass = any(
        bool(attempt.get("real_playback")) and bool(attempt.get("admitted"))
        for attempt in tracker_attempts
    )
    single_skill_ok = bool(
        all(bool(item.get("success")) for item in candidate_results)
        and not metric_failures
        and not coverage_failures
        and real_tracker_pass
    )
    stand_transition_ok = bool(summary.get("success") and single_skill_ok)
    return {
        "tracker_id": next(
            (
                str(attempt.get("tracker_id"))
                for attempt in tracker_attempts
                if attempt.get("real_playback") and attempt.get("admitted")
            ),
            None,
        ),
        "tracker_attempts": tracker_attempts,
        "real_checkpoint_playback": real_tracker_pass,
        "returncode": returncode,
        "run_summary_path": str(summary_path),
        "driver_log_path": str(output_root / "driver.log"),
        "single_skill_ok": single_skill_ok,
        "stand_transition_ok": stand_transition_ok,
        "single_skill_reason": (
            "; ".join(coverage_failures + metric_failures)
            or ("" if real_tracker_pass else "no_real_tracker_admitted_full_playback")
            or next(
                (
                    str(item.get("failed_reason") or "")
                    for item in candidate_results
                    if not item.get("success")
                ),
                "",
            )
        ),
        "stand_transition_reason": (
            "" if stand_transition_ok else f"failed_segments={summary.get('failed_segments') or []}"
        ),
        "candidate_results": candidate_results,
        "summary": summary,
    }
