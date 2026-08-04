"""Deterministic whole-event trajectory repair for Tracker overshoot."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from execution_runtime.motion_timing import _phase_sample
from execution_runtime.reference_ops import slice_motion_to_reference_frames
from execution_runtime.tracker.gmt_runner import GMT_DEFAULT_DOF_POS, _ReferenceSampler
from source_adapter.diffusion.humanml3d_retarget import G1_DOF_INDICES
from source_adapter.feature_extraction import populate_skill_features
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
    limits = _load_g1_joint_limits("assets/robots/g1/g1.xml")
    margin = float(profile.get("joint_margin", 0.0))
    for name, index in G1_DOF_INDICES.items():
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
    return populate_skill_features(repaired)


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
    return populate_skill_features(motion)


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
    pad = window // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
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
