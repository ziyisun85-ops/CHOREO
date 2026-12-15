"""Deterministic whole-event trajectory repair for Tracker overshoot."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from execution_runtime.motion_timing import _phase_sample
from execution_runtime.reference_ops import (
    quintic_interpolate_reference_frames,
    slice_motion_to_reference_frames,
)
from execution_runtime.robot_state import KinematicFrame
from execution_runtime.tracker.gmt_runner import GMT_DEFAULT_DOF_POS, _ReferenceSampler
from source_adapter.diffusion.humanml3d_retarget import G1_DOF_INDICES
from source_adapter.feature_extraction import populate_skill_features
from source_adapter.motion_profile import populate_motion_profile
from source_adapter.qpos.robot_motion_normalizer import _load_g1_joint_limits
from source_adapter.skill import Skill


REPAIR_PROFILES = (
    {"time_scale": 1.15, "smoothing_window": 3, "joint_amplitude": 0.98, "joint_margin": 0.02},
    {"time_scale": 1.30, "smoothing_window": 5, "joint_amplitude": 0.95, "joint_margin": 0.03},
    {"time_scale": 1.50, "smoothing_window": 7, "joint_amplitude": 0.90, "joint_margin": 0.04},
    {"time_scale": 1.75, "smoothing_window": 9, "joint_amplitude": 0.82, "joint_margin": 0.06, "sitting_root_floor": 0.55, "sitting_lower_body_amplitude": 0.65, "sitting_root_tilt_amplitude": 0.50, "balance_root_tilt_amplitude": 0.75},
    {"time_scale": 2.00, "smoothing_window": 11, "joint_amplitude": 0.75, "joint_margin": 0.08, "sitting_root_floor": 0.65, "sitting_lower_body_amplitude": 0.45, "sitting_root_tilt_amplitude": 0.25, "balance_root_tilt_amplitude": 0.50},
)


def repair_for_tracker(motion: Skill, profile: dict) -> Skill:
    """Resample, smooth, and constrain a full semantic motion in one pass."""
    repaired = deepcopy(motion)
    source_end = _cycle_aligned_end(repaired)
    source = slice_motion_to_reference_frames(repaired.to_gmt_motion(), 0, source_end)
    output_frames = max(2, int(round((source_end - 1) * float(profile["time_scale"]))) + 1)
    sampled, _ = _phase_sample(
        source,
        out_frames=output_frames,
        speed=float(source_end - 1) / float(output_frames - 1),
        loop=False,
        net_delta_xy=np.zeros(2, dtype=np.float32),
        output_fps=float(repaired.fps),
    )
    window = int(profile["smoothing_window"])
    sampled.dof_pos = _moving_average(sampled.dof_pos, window)
    neutral = sampled.dof_pos[0].copy()
    sampled.dof_pos = neutral + float(profile["joint_amplitude"]) * (
        sampled.dof_pos - neutral
    )
    from execution_runtime.g1_joints import JOINT_ORDERS
    limits = _load_g1_joint_limits("assets/robots/g1/g1.xml", motion.dof_order)
    margin = float(profile.get("joint_margin", 0.0))
    for index, name in enumerate(JOINT_ORDERS[motion.dof_order]):
        lo, hi = limits[name]
        sampled.dof_pos[:, index] = _fit_joint_range(
            sampled.dof_pos[:, index], lo, hi, margin
        )
    root_floor_shift = 0.0
    semantic_text = f"{motion.action_id or ''} {motion.name}".lower()
    if (
        any(token in semantic_text for token in ("sit", "crouch", "squat"))
        and profile.get("sitting_root_floor") is not None
    ):
        sampled.root_pos, root_floor_shift = _apply_root_floor(
            sampled.root_pos, float(profile["sitting_root_floor"])
        )
        lower_body_amplitude = float(profile["sitting_lower_body_amplitude"])
        sampled.dof_pos[:, :15] = GMT_DEFAULT_DOF_POS[:15] + lower_body_amplitude * (
            sampled.dof_pos[:, :15] - GMT_DEFAULT_DOF_POS[:15]
        )
        sampled.root_rot = _scale_root_tilt(
            sampled.root_rot, float(profile["sitting_root_tilt_amplitude"])
        )
    elif profile.get("balance_root_tilt_amplitude") is not None:
        sampled.root_rot = _scale_root_tilt(
            sampled.root_rot, float(profile["balance_root_tilt_amplitude"])
        )

    repaired.qpos = np.concatenate(
        [sampled.root_pos, sampled.root_rot, sampled.dof_pos], axis=1
    ).astype(np.float32)
    sampler = _ReferenceSampler(sampled)
    repaired.qvel = np.concatenate(
        [sampler.root_vel, sampler.root_ang_vel, sampler.dof_vel], axis=1
    ).astype(np.float32)
    repaired.local_body_pos = sampled.local_body_pos
    repaired.asset_id = None
    repaired.boundaries.default_start_frame = 0
    repaired.boundaries.default_end_frame = output_frames
    repaired.source.metadata = dict(repaired.source.metadata)
    repaired.source.metadata["trajectory_repair"] = {
        **profile,
        "source_asset_id": motion.asset_id,
        "source_frames": motion.num_frames,
        "cycle_aligned_source_end": source_end,
        "output_frames": output_frames,
        "preserved_full_discrete_event": source_end == motion.num_frames,
        "sitting_root_floor_max_shift_m": root_floor_shift,
        "sitting_lower_body_amplitude": profile.get(
            "sitting_lower_body_amplitude"
        ),
        "sitting_root_tilt_amplitude": profile.get(
            "sitting_root_tilt_amplitude"
        ),
        "balance_root_tilt_amplitude": profile.get(
            "balance_root_tilt_amplitude"
        ),
    }
    return _refresh_motion(repaired)


def repair_for_completion_contract(motion: Skill, request, contract: dict) -> Skill | None:
    """Crop over-counted cycles or append a measured discrete-event recovery."""
    evidence = dict(contract.get("evidence") or {})
    if request.cycle_count is not None:
        detected = int(contract.get("detected_cycle_count") or 0)
        if detected <= int(request.cycle_count):
            return None
        from source_adapter.generation.profiles import completed_cycle_boundary

        end = completed_cycle_boundary(
            motion, request.motion_semantics, int(request.cycle_count)
        )
        return _crop_motion(motion, end, "cycle_boundary") if end else None

    if request.complete_event:
        event = dict(evidence.get("complete_event") or {})
        semantic = str(request.motion_semantics).lower()
        threshold = (
            0.25
            if "fall" in semantic
            else (0.06 if any(x in semantic for x in ("crouch", "squat", "jump")) else 0.12)
        )
        if (
            float(event.get("peak_excursion") or 0.0) >= threshold
            and event.get("onset_frame") is not None
            and (
                not bool(event.get("event_detected"))
                or not bool(event.get("terminal_state_passed"))
            )
        ):
            return _append_recovery(motion)
    return None


def append_stable_exit(
    motion: Skill,
    stable_motion: Skill,
    *,
    source_end_frame: int | None = None,
    duration_s: float = 3.0,
    hold_s: float = 0.75,
    coast_fraction: float = 0.35,
) -> Skill:
    """Append a C2-continuous deceleration into a yaw-preserving stand pose.

    This is intended for complete locomotion events whose admitted reference
    still ends at high speed.  The original frames are preserved verbatim; the
    new tail starts from the measured endpoint velocities and converges to a
    validated stand pose with zero endpoint velocity and acceleration.
    """
    if motion.num_frames < 2 or stable_motion.num_frames < 1:
        raise ValueError("stable-exit repair requires nonempty source motions")
    if not np.isclose(float(motion.fps), float(stable_motion.fps)):
        raise ValueError("source and stable motions must use the same fps")
    original_motion = motion
    if source_end_frame is not None:
        motion = _crop_motion(motion, source_end_frame, "semantic_event_complete")
    repaired = deepcopy(motion)
    old_frames = original_motion.num_frames
    retained_source_frames = repaired.num_frames
    fps = float(repaired.fps)
    transition_frames = max(3, int(round(float(duration_s) * fps)) + 1)
    hold_frames = max(1, int(round(float(hold_s) * fps)))

    start_qpos = np.asarray(repaired.qpos[-1], dtype=np.float32)
    start_qvel = np.asarray(repaired.qvel[-1], dtype=np.float32)
    start_acc = fps * (
        np.asarray(repaired.qvel[-1], dtype=np.float32)
        - np.asarray(repaired.qvel[-2], dtype=np.float32)
    )
    stable_index = int(
        stable_motion.boundaries.exit_window_start
        or stable_motion.boundaries.default_start_frame
        or 0
    )
    stable_index = min(max(stable_index, 0), stable_motion.num_frames - 1)
    stable_qpos = np.asarray(stable_motion.qpos[stable_index], dtype=np.float32)

    current_yaw = float(Rotation.from_quat(start_qpos[3:7]).as_euler("xyz")[2])
    target_quat = Rotation.from_euler("z", current_yaw).as_quat().astype(np.float32)
    target_root = start_qpos[:3].copy()
    target_root[:2] += (
        start_qvel[:2] * float(duration_s) * float(coast_fraction)
    )
    target_root[2] = stable_qpos[2]

    start_local = repaired.local_body_pos[-1] if repaired.local_body_pos is not None else None
    target_local = (
        stable_motion.local_body_pos[stable_index]
        if stable_motion.local_body_pos is not None
        else None
    )
    transition = quintic_interpolate_reference_frames(
        KinematicFrame(start_qpos[:3], start_qpos[3:7], start_qpos[7:], start_local),
        start_qvel[:3],
        start_qvel[6:],
        KinematicFrame(target_root, target_quat, stable_qpos[7:], target_local),
        np.zeros(3, dtype=np.float32),
        np.zeros(repaired.qpos.shape[1] - 7, dtype=np.float32),
        transition_frames,
        fps,
        start_lin_acc=start_acc[:3],
        start_dof_acc=start_acc[6:],
        target_lin_acc=np.zeros(3, dtype=np.float32),
        target_dof_acc=np.zeros(repaired.qpos.shape[1] - 7, dtype=np.float32),
    )
    tail_qpos = np.concatenate(
        [transition.root_pos, transition.root_rot, transition.dof_pos], axis=1
    )[1:]
    target_qpos = tail_qpos[-1]
    tail_qpos = np.concatenate(
        [tail_qpos, np.repeat(target_qpos[None, :], hold_frames, axis=0)], axis=0
    )
    repaired.qpos = np.concatenate([repaired.qpos, tail_qpos.astype(np.float32)], axis=0)
    if repaired.local_body_pos is not None and transition.local_body_pos is not None:
        tail_local = transition.local_body_pos[1:]
        tail_local = np.concatenate(
            [
                tail_local,
                np.repeat(tail_local[-1][None, ...], hold_frames, axis=0),
            ],
            axis=0,
        )
        repaired.local_body_pos = np.concatenate(
            [repaired.local_body_pos, tail_local.astype(np.float32)], axis=0
        )
    else:
        repaired.local_body_pos = None
    repaired.asset_id = None
    repaired.boundaries.default_start_frame = 0
    repaired.boundaries.default_end_frame = repaired.num_frames
    repaired.source.metadata = dict(repaired.source.metadata)
    repaired.source.metadata["stable_exit_repair"] = {
        "method": "c2_quintic_deceleration_to_stand",
        "source_asset_id": original_motion.asset_id,
        "stable_asset_id": stable_motion.asset_id,
        "source_frames": old_frames,
        "retained_source_frames": retained_source_frames,
        "transition_frames": transition_frames - 1,
        "hold_frames": hold_frames,
        "output_frames": repaired.num_frames,
        "duration_s": float(duration_s),
        "hold_s": float(hold_s),
        "coast_fraction": float(coast_fraction),
        "preserved_full_discrete_event": True,
        "yaw_preserved_rad": current_yaw,
    }
    return _refresh_motion(repaired)


def _crop_motion(motion: Skill, end: int, reason: str) -> Skill:
    repaired = deepcopy(motion)
    old_frames = repaired.num_frames
    end = max(2, min(int(end), old_frames))
    repaired.qpos = repaired.qpos[:end].copy()
    repaired.qvel = repaired.qvel[:end].copy()
    if repaired.local_body_pos is not None:
        repaired.local_body_pos = repaired.local_body_pos[:end].copy()
    repaired.asset_id = None
    repaired.boundaries.default_start_frame = 0
    repaired.boundaries.default_end_frame = end
    repaired.source.metadata = dict(repaired.source.metadata)
    repaired.source.metadata["semantic_contract_repair"] = {
        "method": reason,
        "source_frames": old_frames,
        "output_frames": end,
    }
    return _refresh_motion(repaired)


def _append_recovery(
    motion: Skill, duration_s: float = 1.0, hold_s: float = 0.75
) -> Skill:
    repaired = deepcopy(motion)
    old_frames = repaired.num_frames
    extra = max(2, int(round(float(duration_s) * repaired.fps)))
    t = np.linspace(0.0, 1.0, extra + 1, dtype=np.float64)[1:]
    blend = 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5
    start = repaired.qpos[0].astype(np.float64)
    last = repaired.qpos[-1].astype(np.float64)
    target = start.copy()
    target[:2] = last[:2]
    tail = last[None, :] + blend[:, None] * (target - last)[None, :]
    rotations = Rotation.from_quat(np.stack([last[3:7], target[3:7]]))
    tail[:, 3:7] = Slerp([0.0, 1.0], rotations)(blend).as_quat()
    hold_frames = max(1, int(round(float(hold_s) * repaired.fps)))
    tail = np.concatenate(
        [tail, np.repeat(target[None, :], hold_frames, axis=0)], axis=0
    )
    repaired.qpos = np.concatenate([repaired.qpos, tail.astype(np.float32)], axis=0)
    if repaired.local_body_pos is not None:
        local_last = repaired.local_body_pos[-1].astype(np.float64)
        local_target = repaired.local_body_pos[0].astype(np.float64)
        local_tail = local_last[None, ...] + blend[:, None, None] * (
            local_target - local_last
        )[None, ...]
        local_tail = np.concatenate(
            [
                local_tail,
                np.repeat(local_target[None, ...], hold_frames, axis=0),
            ],
            axis=0,
        )
        repaired.local_body_pos = np.concatenate(
            [repaired.local_body_pos, local_tail.astype(np.float32)], axis=0
        )
    repaired.asset_id = None
    repaired.boundaries.default_start_frame = 0
    repaired.boundaries.default_end_frame = repaired.num_frames
    repaired.source.metadata = dict(repaired.source.metadata)
    repaired.source.metadata["semantic_contract_repair"] = {
        "method": "append_recovery",
        "source_frames": old_frames,
        "output_frames": repaired.num_frames,
        "duration_s": float(duration_s),
        "hold_s": float(hold_s),
    }
    return _refresh_motion(repaired)


def _refresh_motion(motion: Skill) -> Skill:
    sampler = _ReferenceSampler(motion.to_gmt_motion())
    motion.qvel = np.concatenate(
        [sampler.root_vel, sampler.root_ang_vel, sampler.dof_vel], axis=1
    ).astype(np.float32)
    motion = populate_skill_features(motion)
    return populate_motion_profile(motion)


def _cycle_aligned_end(motion: Skill) -> int:
    text = f"{motion.action_id or ''} {motion.name}".lower()
    if not any(token in text for token in ("walk", "run", "dance", "sway", "cycle")):
        return motion.num_frames
    left = np.asarray(motion.features.get("left_foot_contact", []), dtype=bool)
    right = np.asarray(motion.features.get("right_foot_contact", []), dtype=bool)
    confidence = np.asarray(motion.features.get("foot_contact_confidence", []))
    if left.shape != (motion.num_frames,) or right.shape != left.shape or not np.any(confidence):
        return motion.num_frames
    start_phase = (bool(left[0]), bool(right[0]))
    lower = max(2, int(round(0.70 * motion.num_frames)))
    candidates = [
        index + 1
        for index in range(lower, motion.num_frames)
        if (bool(left[index]), bool(right[index])) == start_phase
    ]
    return candidates[-1] if candidates else motion.num_frames


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.shape[0] < window:
        return values.astype(np.float32, copy=True)
    pad_left = (window - 1) // 2
    pad_right = window // 2
    padded = np.pad(values, ((pad_left, pad_right), (0, 0)), mode="edge")
    total = np.cumsum(padded, axis=0, dtype=np.float64)
    total = np.vstack([np.zeros((1, values.shape[1])), total])
    return ((total[window:] - total[:-window]) / window).astype(np.float32)


def _fit_joint_range(
    values: np.ndarray, lower: float, upper: float, margin: float
) -> np.ndarray:
    safe_lo, safe_hi = lower + margin, upper - margin
    source_lo, source_hi = float(np.min(values)), float(np.max(values))
    source_mid = 0.5 * (source_lo + source_hi)
    half_span = 0.5 * (source_hi - source_lo)
    scale = min(1.0, 0.5 * (safe_hi - safe_lo) / max(half_span, 1e-8))
    target_mid = float(
        np.clip(
            source_mid,
            safe_lo + half_span * scale,
            safe_hi - half_span * scale,
        )
    )
    return np.clip(
        target_mid + (values - source_mid) * scale,
        safe_lo,
        safe_hi,
    ).astype(np.float32)


def _apply_root_floor(
    root_pos: np.ndarray, floor: float
) -> tuple[np.ndarray, float]:
    out = np.asarray(root_pos, dtype=np.float32).copy()
    correction = np.maximum(float(floor) - out[:, 2], 0.0)
    out[:, 2] += correction
    return out, float(np.max(correction, initial=0.0))


def _scale_root_tilt(root_rot_xyzw: np.ndarray, amplitude: float) -> np.ndarray:
    euler = Rotation.from_quat(root_rot_xyzw).as_euler("xyz")
    euler[:, :2] *= float(amplitude)
    return Rotation.from_euler("xyz", euler).as_quat().astype(np.float32)
