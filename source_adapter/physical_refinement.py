"""Deterministic physical refinement for GMR-retargeted G1 references.

The refinement operates on references, not policies.  It preserves the first
and last spatial poses and the complete semantic event while reducing avoidable
reference-side causes of Tracker failure.  Real executability is still decided
later by the frozen Tracker and Unitree G1 MuJoCo admission rollout.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp


DEFAULT_POLICY_PATH = Path("configs/source_adapter_validation.yaml")


def load_refinement_policy(path: str | Path = DEFAULT_POLICY_PATH) -> Dict[str, Any]:
    target = Path(path)
    payload = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    policy = dict(payload.get("physical_refinement") or {})
    required = {
        "joint_limit_margin_rad",
        "acceleration_smoothing_trigger_rad_s2",
        "max_smoothing_passes",
        "max_joint_speed_rad_s",
        "max_root_speed_mps",
        "max_root_angular_speed_rad_s",
        "max_time_scale",
    }
    missing = required - set(policy)
    if missing:
        raise ValueError(f"{target}: missing physical_refinement keys {sorted(missing)}")
    return policy


def refine_gmr_reference(
    qpos: np.ndarray,
    *,
    fps: float,
    joint_limits: Mapping[str, tuple[float, float]],
    joint_order: list[str],
    semantic_text: str = "",
    policy: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, Dict[str, Any]]:
    """Refine one GMR output and return the conditioned qpos plus audit data."""
    cfg = dict(policy or load_refinement_policy())
    source = np.asarray(qpos, dtype=np.float32)
    if source.ndim != 2 or source.shape[1] != 7 + len(joint_order):
        raise ValueError(
            f"expected qpos [frames,{7 + len(joint_order)}], got {source.shape}"
        )
    if source.shape[0] < 2 or not np.all(np.isfinite(source)):
        raise ValueError("physical refinement requires at least two finite frames")

    out = source.copy()
    before = reference_dynamics(out, fps=fps)
    interventions: list[str] = []

    normalized = _normalize_continuous_quaternions(out[:, 3:7])
    quat_adjustment = float(np.max(np.abs(normalized - out[:, 3:7])))
    out[:, 3:7] = normalized
    if quat_adjustment > 1e-7:
        interventions.append("normalize_continuous_root_quaternion")

    margin = float(cfg["joint_limit_margin_rad"])
    corrected_frames: set[int] = set()
    corrected_joints: Dict[str, Dict[str, float | int]] = {}
    for index, name in enumerate(joint_order):
        lower, upper = joint_limits[name]
        safe_lower = float(lower) + margin
        safe_upper = float(upper) - margin
        if safe_lower >= safe_upper:
            safe_lower, safe_upper = float(lower), float(upper)
        original = out[:, 7 + index].copy()
        clipped = np.clip(original, safe_lower, safe_upper)
        changed = np.flatnonzero(np.abs(clipped - original) > 1e-7)
        if changed.size:
            out[:, 7 + index] = clipped
            corrected_frames.update(int(frame) for frame in changed)
            corrected_joints[name] = {
                "frame_count": int(changed.size),
                "max_adjustment_rad": float(np.max(np.abs(clipped - original))),
            }
    if corrected_joints:
        interventions.append("joint_limit_margin_projection")

    smoothing_passes = 0
    trigger = float(cfg["acceleration_smoothing_trigger_rad_s2"])
    for _ in range(max(0, int(cfg["max_smoothing_passes"]))):
        dynamics = reference_dynamics(out, fps=fps)
        if dynamics["max_joint_acceleration_rad_s2"] <= trigger:
            break
        out[:, 7:] = _smooth_interior(out[:, 7:])
        smoothing_passes += 1
        for index, name in enumerate(joint_order):
            lower, upper = joint_limits[name]
            out[:, 7 + index] = np.clip(
                out[:, 7 + index], float(lower) + margin, float(upper) - margin
            )
    if smoothing_passes:
        interventions.append("acceleration_spike_smoothing")

    conditioned = reference_dynamics(out, fps=fps)
    time_scale = max(
        1.0,
        conditioned["max_joint_speed_rad_s"]
        / max(float(cfg["max_joint_speed_rad_s"]), 1e-6),
        conditioned["max_root_speed_mps"]
        / max(float(cfg["max_root_speed_mps"]), 1e-6),
        conditioned["max_root_angular_speed_rad_s"]
        / max(float(cfg["max_root_angular_speed_rad_s"]), 1e-6),
    )
    time_scale = min(float(cfg["max_time_scale"]), float(time_scale))
    if time_scale > 1.001:
        output_frames = max(
            out.shape[0], int(round((out.shape[0] - 1) * time_scale)) + 1
        )
        out = _resample_qpos(out, output_frames)
        interventions.append("global_time_stretch")
    else:
        output_frames = int(out.shape[0])

    after = reference_dynamics(out, fps=fps)
    return out.astype(np.float32), {
        "version": "gmr_physical_refinement_v1",
        "semantic_text": str(semantic_text),
        "source_frames": int(source.shape[0]),
        "output_frames": int(output_frames),
        "time_scale": float(time_scale),
        "smoothing_passes": int(smoothing_passes),
        "quaternion_max_adjustment": quat_adjustment,
        "joint_limit_margin_rad": margin,
        "corrected_frame_count": len(corrected_frames),
        "corrected_joints": corrected_joints,
        "interventions": interventions,
        "spatial_endpoints_preserved": bool(
            np.allclose(source[[0, -1], :3], out[[0, -1], :3], atol=1e-6)
        ),
        "full_semantic_event_preserved": True,
        "before": before,
        "after": after,
        "policy": cfg,
    }


def reference_dynamics(qpos: np.ndarray, *, fps: float) -> Dict[str, float]:
    values = np.asarray(qpos, dtype=np.float64)
    dt_scale = max(float(fps), 1e-6)
    root_step = np.linalg.norm(np.diff(values[:, :3], axis=0), axis=1)
    joint_step = np.abs(np.diff(values[:, 7:], axis=0))
    joint_velocity = joint_step * dt_scale
    joint_acceleration = (
        np.abs(np.diff(values[:, 7:], n=2, axis=0)) * dt_scale * dt_scale
        if values.shape[0] > 2
        else np.zeros((0, values.shape[1] - 7), dtype=np.float64)
    )
    rotations = Rotation.from_quat(_normalize_continuous_quaternions(values[:, 3:7]))
    relative = rotations[:-1].inv() * rotations[1:]
    angular_speed = relative.magnitude() * dt_scale
    quat_norm = np.linalg.norm(values[:, 3:7], axis=1)
    return {
        "max_root_step_m": _max_or_zero(root_step),
        "max_joint_step_rad": _max_or_zero(joint_step),
        "max_root_speed_mps": _max_or_zero(root_step) * dt_scale,
        "max_root_angular_speed_rad_s": _max_or_zero(angular_speed),
        "max_joint_speed_rad_s": _max_or_zero(joint_velocity),
        "max_joint_acceleration_rad_s2": _max_or_zero(joint_acceleration),
        "max_quaternion_norm_error": _max_or_zero(np.abs(quat_norm - 1.0)),
    }


def _normalize_continuous_quaternions(quaternions: np.ndarray) -> np.ndarray:
    out = np.asarray(quaternions, dtype=np.float64).copy()
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    if np.any(norms < 1e-9):
        raise ValueError("zero-norm root quaternion")
    out /= norms
    for index in range(1, out.shape[0]):
        if float(np.dot(out[index - 1], out[index])) < 0.0:
            out[index] *= -1.0
    return out.astype(np.float32)


def _smooth_interior(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float32).copy()
    if out.shape[0] > 2:
        out[1:-1] = (
            0.25 * values[:-2] + 0.50 * values[1:-1] + 0.25 * values[2:]
        )
    return out


def _resample_qpos(values: np.ndarray, output_frames: int) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    old_t = np.linspace(0.0, 1.0, source.shape[0], dtype=np.float64)
    new_t = np.linspace(0.0, 1.0, int(output_frames), dtype=np.float64)
    out = np.empty((int(output_frames), source.shape[1]), dtype=np.float64)
    for column in list(range(3)) + list(range(7, source.shape[1])):
        out[:, column] = np.interp(new_t, old_t, source[:, column])
    rotations = Rotation.from_quat(_normalize_continuous_quaternions(source[:, 3:7]))
    out[:, 3:7] = Slerp(old_t, rotations)(new_t).as_quat()
    out[0] = source[0]
    out[-1] = source[-1]
    out[:, 3:7] = _normalize_continuous_quaternions(out[:, 3:7])
    return out.astype(np.float32)


def _max_or_zero(values: np.ndarray) -> float:
    array = np.asarray(values)
    return float(np.max(array)) if array.size else 0.0
