"""Validation Gate check functions."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

from middle_architecture.skill_motion import SkillMotion, load_skillmotion
from middle_architecture.source_adapters.humanml3d_retarget import (
    G1_DOF_INDICES,
    load_joint_limits,
)
from middle_architecture.validation_gate.approval_record import CheckResult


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


def _candidate_root(candidate_dir: str | Path) -> tuple[str, str]:
    path = Path(candidate_dir)
    return str(path.parent), path.name


def check_schema(candidate_dir: str | Path) -> tuple[CheckResult, SkillMotion | None]:
    try:
        root, name = _candidate_root(candidate_dir)
        motion = load_skillmotion(root, name)
        return CheckResult("schema", "pass", "load_skillmotion passed"), motion
    except Exception as exc:  # noqa: BLE001
        return CheckResult("schema", "error", str(exc)), None


def check_features(motion: SkillMotion) -> CheckResult:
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
    motion: SkillMotion,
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


def check_contact(motion: SkillMotion) -> CheckResult:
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


def check_single_skill(
    candidate_dir: str | Path,
    gmt_config: str,
    run_gmt_checks: bool = True,
) -> CheckResult:
    if not run_gmt_checks:
        return CheckResult("single_skill_rollout", "warning", "GMT rollout skipped")
    try:
        from scripts.validate_callable_skills import validate_single

        path = Path(candidate_dir)
        result = validate_single(path.name, str(path.parent), path.name, gmt_config)
        status = "pass" if result.get("planner_safe") else "fail"
        return CheckResult("single_skill_rollout", status, str(result.get("failure_reason") or ""), result)
    except Exception as exc:  # noqa: BLE001
        return CheckResult("single_skill_rollout", "error", str(exc))


def check_stand_skill_stand(
    candidate_dir: str | Path,
    gmt_config: str,
    run_gmt_checks: bool = True,
) -> CheckResult:
    if not run_gmt_checks:
        return CheckResult("stand_skill_stand", "warning", "stand->skill->stand skipped")
    return CheckResult(
        "stand_skill_stand",
        "warning",
        "direct candidate stand-transition subprocess is not enabled in MVP gate",
    )
