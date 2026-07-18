from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml


MOTION_PROFILE_SCHEMA_VERSION = "motion_profile_v1"
MOTION_PROFILE_EXTRACTOR_VERSION = "motion_profile_extractor_v1"
DEFAULT_CONFIG_PATH = Path("configs") / "motion_profiles" / "g1_motion_profile_v1.yaml"


def load_motion_profile_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    target = Path(path)
    payload = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"{target}: motion profile config must be a mapping")
    return payload


def _yaw_from_xyzw_batch(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float32)
    norm = np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-9, None)
    q = q / norm
    x = q[:, 0]
    y = q[:, 1]
    z = q[:, 2]
    w = q[:, 3]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.unwrap(yaw).astype(np.float32)


def _roll_pitch_from_xyzw_batch(quat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    q = np.asarray(quat, dtype=np.float32)
    norm = np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-9, None)
    q = q / norm
    x = q[:, 0]
    y = q[:, 1]
    z = q[:, 2]
    w = q[:, 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll.astype(np.float32), pitch.astype(np.float32)


def _rotate_velocity_to_heading_frame(root_vel: np.ndarray, heading: np.ndarray) -> np.ndarray:
    out = np.asarray(root_vel, dtype=np.float32).copy()
    c = np.cos(-heading)
    s = np.sin(-heading)
    x = out[:, 0].copy()
    y = out[:, 1].copy()
    out[:, 0] = c * x - s * y
    out[:, 1] = s * x + c * y
    return out.astype(np.float32)


def _window_slice(num_frames: int, window_frames: int, *, at_end: bool) -> slice:
    width = max(1, min(int(window_frames), int(num_frames)))
    if at_end:
        return slice(int(num_frames) - width, int(num_frames))
    return slice(0, width)


def _runtime_metrics_from_motion(motion) -> Dict[str, Any]:
    tracker = dict(motion.tracker_audit or {})
    if isinstance(tracker.get("gmt_g1"), dict):
        runtime = tracker["gmt_g1"].get("runtime_metrics")
        if isinstance(runtime, dict):
            return dict(runtime)
    source_meta = dict(motion.source.metadata or {})
    if isinstance(source_meta.get("runtime_metrics"), dict):
        return dict(source_meta["runtime_metrics"])
    for nested_key in ("openhe_import", "named_ingestion", "promotion"):
        nested = source_meta.get(nested_key)
        if isinstance(nested, dict) and isinstance(nested.get("runtime_metrics"), dict):
            return dict(nested["runtime_metrics"])
    return {}


def _contact_inputs(motion) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    features = dict(motion.features or {})
    left = features.get("left_foot_contact")
    right = features.get("right_foot_contact")
    confidence = features.get("foot_contact_confidence")
    if left is None or right is None:
        return None, None, None
    left_arr = np.asarray(left, dtype=np.float32).reshape(-1)
    right_arr = np.asarray(right, dtype=np.float32).reshape(-1)
    confidence_arr = (
        np.asarray(confidence, dtype=np.float32)
        if confidence is not None
        else np.ones((left_arr.shape[0], 2), dtype=np.float32)
    )
    if confidence_arr.ndim != 2 or confidence_arr.shape[0] != left_arr.shape[0] or confidence_arr.shape[1] < 2:
        confidence_arr = np.ones((left_arr.shape[0], 2), dtype=np.float32)
    return left_arr, right_arr, confidence_arr[:, 0:2]


def _contact_summary_for_window(
    *,
    left_contact: np.ndarray,
    right_contact: np.ndarray,
    confidence: np.ndarray,
    window: slice,
    on_threshold: float,
    min_confidence: float,
) -> Dict[str, Any]:
    left = np.asarray(left_contact[window], dtype=np.float32)
    right = np.asarray(right_contact[window], dtype=np.float32)
    conf = np.asarray(confidence[window], dtype=np.float32)
    left_ratio = float(np.mean(left)) if left.size else 0.0
    right_ratio = float(np.mean(right)) if right.size else 0.0
    conf_mean = float(np.mean(conf)) if conf.size else 0.0
    off_threshold = 1.0 - float(on_threshold)
    if conf_mean < float(min_confidence):
        return {
            "mode": "unknown",
            "support_foot": "unknown",
            "confidence": conf_mean,
            "reason": "contact_confidence_below_threshold",
        }
    if left_ratio >= on_threshold and right_ratio >= on_threshold:
        return {
            "mode": "double_support",
            "support_foot": "both",
            "confidence": conf_mean,
            "reason": "both_feet_in_contact",
        }
    if left_ratio >= on_threshold and right_ratio <= off_threshold:
        return {
            "mode": "single_support",
            "support_foot": "left",
            "confidence": conf_mean,
            "reason": "left_support_only",
        }
    if right_ratio >= on_threshold and left_ratio <= off_threshold:
        return {
            "mode": "single_support",
            "support_foot": "right",
            "confidence": conf_mean,
            "reason": "right_support_only",
        }
    if left_ratio <= off_threshold and right_ratio <= off_threshold:
        return {
            "mode": "no_support",
            "support_foot": "none",
            "confidence": conf_mean,
            "reason": "no_foot_contact",
        }
    return {
        "mode": "unknown",
        "support_foot": "unknown",
        "confidence": conf_mean,
        "reason": "mixed_contact_signal",
    }


def _first_swing_foot(
    *,
    left_contact: np.ndarray,
    right_contact: np.ndarray,
    confidence: np.ndarray,
    config: Dict[str, Any],
    entry_summary: Dict[str, Any],
) -> Tuple[Optional[str], str]:
    if str(entry_summary.get("mode")) != "double_support":
        return None, "entry_not_double_support"
    if float(entry_summary.get("confidence") or 0.0) < float(config["min_confidence_mean"]):
        return None, "entry_contact_confidence_low"
    confirm = max(1, int(config["first_swing_confirm_frames"]))
    on_threshold = float(config["contact_on_threshold"])
    off_threshold = float(config["contact_off_threshold"])
    min_confidence = float(config["min_confidence_mean"])
    for start in range(0, int(left_contact.shape[0]) - confirm + 1):
        left_block = np.asarray(left_contact[start : start + confirm], dtype=np.float32)
        right_block = np.asarray(right_contact[start : start + confirm], dtype=np.float32)
        conf_block = np.asarray(confidence[start : start + confirm], dtype=np.float32)
        if float(np.mean(conf_block)) < min_confidence:
            continue
        if float(np.mean(left_block)) <= off_threshold and float(np.mean(right_block)) >= on_threshold:
            return "left", "left_contact_drop_detected"
        if float(np.mean(right_block)) <= off_threshold and float(np.mean(left_block)) >= on_threshold:
            return "right", "right_contact_drop_detected"
    return None, "no_reliable_swing_transition"


def _classify_mode(
    *,
    root_height: np.ndarray,
    roll: np.ndarray,
    pitch: np.ndarray,
    window: slice,
    thresholds: Dict[str, Any],
) -> Tuple[str, str]:
    height = np.asarray(root_height[window], dtype=np.float32)
    roll_window = np.asarray(roll[window], dtype=np.float32)
    pitch_window = np.asarray(pitch[window], dtype=np.float32)
    mean_height = float(np.mean(height))
    max_abs_tilt = float(
        max(
            float(np.max(np.abs(roll_window))) if roll_window.size else 0.0,
            float(np.max(np.abs(pitch_window))) if pitch_window.size else 0.0,
        )
    )
    if (
        mean_height >= float(thresholds["upright_min_root_height_m"])
        and max_abs_tilt <= float(thresholds["upright_max_abs_tilt_rad"])
    ):
        return "upright", "root_height_and_tilt_within_upright_thresholds"
    if (
        mean_height >= float(thresholds["low_upright_min_root_height_m"])
        and max_abs_tilt <= float(thresholds["low_upright_max_abs_tilt_rad"])
    ):
        return "low_upright", "root_height_and_tilt_within_low_upright_thresholds"
    if mean_height <= float(thresholds["floor_contact_max_root_height_m"]):
        return "floor_contact", "root_height_below_floor_contact_threshold"
    return "unknown", "observable_state_not_confident"


def extract_motion_profile_and_quality(
    motion,
    *,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cfg = dict(config or load_motion_profile_config())
    window_frames = max(1, int((cfg.get("entry_exit") or {}).get("window_frames", 5)))
    contact_cfg = dict(cfg.get("contact") or {})
    mode_cfg = dict(cfg.get("mode") or {})

    root_pos = np.asarray(motion.qpos[:, 0:3], dtype=np.float32)
    root_rot = np.asarray(motion.qpos[:, 3:7], dtype=np.float32)
    qvel = np.asarray(motion.qvel, dtype=np.float32)
    root_vel_world = qvel[:, 0:3]
    heading = (
        np.asarray(motion.features.get("heading"), dtype=np.float32)
        if "heading" in dict(motion.features or {})
        else _yaw_from_xyzw_batch(root_rot)
    )
    root_vel_heading = (
        np.asarray(motion.features.get("root_linear_velocity_heading"), dtype=np.float32)
        if "root_linear_velocity_heading" in dict(motion.features or {})
        else _rotate_velocity_to_heading_frame(root_vel_world, heading)
    )
    roll, pitch = _roll_pitch_from_xyzw_batch(root_rot)
    entry_window = _window_slice(motion.num_frames, window_frames, at_end=False)
    exit_window = _window_slice(motion.num_frames, window_frames, at_end=True)

    left_contact, right_contact, contact_confidence = _contact_inputs(motion)
    entry_contact_mode = "unknown"
    exit_contact_mode = "unknown"
    entry_support_foot = "unknown"
    exit_support_foot = "unknown"
    contact_source = "missing_contact_features"
    contact_conf = 0.0
    contact_reason = "missing_left_or_right_foot_contact_features"
    first_swing_foot = None
    if left_contact is not None and right_contact is not None and contact_confidence is not None:
        contact_source = "features.left_right_foot_contact"
        entry_summary = _contact_summary_for_window(
            left_contact=left_contact,
            right_contact=right_contact,
            confidence=contact_confidence,
            window=entry_window,
            on_threshold=float(contact_cfg.get("contact_on_threshold", 0.6)),
            min_confidence=float(contact_cfg.get("min_confidence_mean", 0.55)),
        )
        exit_summary = _contact_summary_for_window(
            left_contact=left_contact,
            right_contact=right_contact,
            confidence=contact_confidence,
            window=exit_window,
            on_threshold=float(contact_cfg.get("contact_on_threshold", 0.6)),
            min_confidence=float(contact_cfg.get("min_confidence_mean", 0.55)),
        )
        entry_contact_mode = str(entry_summary["mode"])
        exit_contact_mode = str(exit_summary["mode"])
        entry_support_foot = str(entry_summary["support_foot"])
        exit_support_foot = str(exit_summary["support_foot"])
        contact_conf = float(min(entry_summary["confidence"], exit_summary["confidence"]))
        first_swing_foot, swing_reason = _first_swing_foot(
            left_contact=left_contact,
            right_contact=right_contact,
            confidence=contact_confidence,
            config={
                "contact_on_threshold": float(contact_cfg.get("contact_on_threshold", 0.6)),
                "contact_off_threshold": float(contact_cfg.get("contact_off_threshold", 0.4)),
                "min_confidence_mean": float(contact_cfg.get("min_confidence_mean", 0.55)),
                "first_swing_confirm_frames": int(contact_cfg.get("first_swing_confirm_frames", 3)),
            },
            entry_summary=entry_summary,
        )
        if "unknown" in {entry_contact_mode, exit_contact_mode}:
            contact_reason = f"entry={entry_summary['reason']}; exit={exit_summary['reason']}"
        elif first_swing_foot is None:
            contact_reason = swing_reason
        else:
            contact_reason = "reliable_foot_contact_features"

    start_mode, start_mode_reason = _classify_mode(
        root_height=root_pos[:, 2],
        roll=roll,
        pitch=pitch,
        window=entry_window,
        thresholds={
            "upright_min_root_height_m": float(mode_cfg.get("upright_min_root_height_m", 0.65)),
            "upright_max_abs_tilt_rad": float(mode_cfg.get("upright_max_abs_tilt_rad", 0.75)),
            "low_upright_min_root_height_m": float(mode_cfg.get("low_upright_min_root_height_m", 0.28)),
            "low_upright_max_abs_tilt_rad": float(mode_cfg.get("low_upright_max_abs_tilt_rad", 1.25)),
            "floor_contact_max_root_height_m": float(mode_cfg.get("floor_contact_max_root_height_m", 0.22)),
        },
    )
    end_mode, end_mode_reason = _classify_mode(
        root_height=root_pos[:, 2],
        roll=roll,
        pitch=pitch,
        window=exit_window,
        thresholds={
            "upright_min_root_height_m": float(mode_cfg.get("upright_min_root_height_m", 0.65)),
            "upright_max_abs_tilt_rad": float(mode_cfg.get("upright_max_abs_tilt_rad", 0.75)),
            "low_upright_min_root_height_m": float(mode_cfg.get("low_upright_min_root_height_m", 0.28)),
            "low_upright_max_abs_tilt_rad": float(mode_cfg.get("low_upright_max_abs_tilt_rad", 1.25)),
            "floor_contact_max_root_height_m": float(mode_cfg.get("floor_contact_max_root_height_m", 0.22)),
        },
    )

    entry_root_vel_world = np.mean(root_vel_world[entry_window], axis=0)
    exit_root_vel_world = np.mean(root_vel_world[exit_window], axis=0)
    entry_root_vel_heading = np.mean(root_vel_heading[entry_window], axis=0)
    exit_root_vel_heading = np.mean(root_vel_heading[exit_window], axis=0)
    yaw_delta = float(heading[-1] - heading[0]) if heading.size else 0.0

    profile = {
        "schema_version": MOTION_PROFILE_SCHEMA_VERSION,
        "extractor_version": MOTION_PROFILE_EXTRACTOR_VERSION,
        "threshold_config_version": str(cfg.get("version") or "unknown"),
        "frame_count": int(motion.num_frames),
        "fps": float(motion.fps),
        "duration_s": float((motion.num_frames - 1) / motion.fps) if motion.num_frames > 1 else 0.0,
        "root_displacement_xy_m": [
            float(root_pos[-1, 0] - root_pos[0, 0]),
            float(root_pos[-1, 1] - root_pos[0, 1]),
        ],
        "mean_planar_speed_mps": float(np.mean(np.linalg.norm(root_vel_world[:, 0:2], axis=1))),
        "mean_forward_speed_mps": float(np.mean(root_vel_heading[:, 0])),
        "entry_root_velocity_world_mps": [float(v) for v in entry_root_vel_world.tolist()],
        "exit_root_velocity_world_mps": [float(v) for v in exit_root_vel_world.tolist()],
        "entry_root_velocity_heading_frame_mps": [float(v) for v in entry_root_vel_heading.tolist()],
        "exit_root_velocity_heading_frame_mps": [float(v) for v in exit_root_vel_heading.tolist()],
        "yaw_delta_rad": yaw_delta,
        "yaw_delta_deg": float(math.degrees(yaw_delta)),
        "root_height_min_m": float(np.min(root_pos[:, 2])),
        "root_height_max_m": float(np.max(root_pos[:, 2])),
        "root_height_mean_m": float(np.mean(root_pos[:, 2])),
        "entry_root_height_m": float(np.mean(root_pos[entry_window, 2])),
        "exit_root_height_m": float(np.mean(root_pos[exit_window, 2])),
        "entry_contact_mode": entry_contact_mode,
        "exit_contact_mode": exit_contact_mode,
        "entry_support_foot": entry_support_foot,
        "exit_support_foot": exit_support_foot,
        "first_swing_foot": first_swing_foot,
        "contact_inference_source": contact_source,
        "contact_inference_confidence": float(contact_conf),
        "contact_inference_reason": contact_reason,
        "start_mode": start_mode,
        "end_mode": end_mode,
        "start_mode_reason": start_mode_reason,
        "end_mode_reason": end_mode_reason,
    }

    runtime = _runtime_metrics_from_motion(motion)
    safety_errors = [str(item) for item in (runtime.get("safety_trigger_errors") or []) if item]
    completion_status = str(runtime.get("clip_completion_status") or "unknown")
    runtime_valid = (
        completion_status == "completed"
        and not bool(runtime.get("fell"))
        and int(runtime.get("joint_limit_violations") or 0) == 0
        and not safety_errors
    )
    foot_slip = dict(runtime.get("foot_slip") or {})
    quality = {
        "runtime_valid": bool(runtime_valid),
        "tracking_error_mean": runtime.get("tracking_error_mean"),
        "tracking_error_max": runtime.get("tracking_error_max"),
        "foot_slip_score": foot_slip.get("total"),
        "safety_status": str(runtime.get("safety_trigger_status") or ("triggered" if safety_errors else "unknown")),
        "completion_status": completion_status,
    }
    return profile, quality


def populate_motion_profile(motion, *, config: Optional[Dict[str, Any]] = None):
    motion.motion_profile, motion.quality = extract_motion_profile_and_quality(
        motion,
        config=config,
    )
    return motion
