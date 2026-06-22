"""Per-frame kinematic signals used for motion segmentation.

The trajectory contract matches CHOREO SkillMotion:
- ``qpos`` shape ``(N, 7 + dof)`` = root position (3) + root quat xyzw (4) + dof.
- ``qvel`` shape ``(N, 6 + dof)`` = root linear vel (3) + root ang vel (3) + dof.

LAFAN1 G1 CSV clips do not carry foot/body world positions, so foot contact is
reported with low confidence (zeros) and the segmentation relies on velocity,
pose-change, and heading-change instead. The contact channel is still computed
and stored so the same pipeline can use real contacts when ``local_body_pos`` is
available in the future.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


# Heuristic normalization scales (deterministic, shared across clips so that
# activity/stillness are comparable). These are not physical thresholds.
PLANAR_SPEED_SCALE = 1.5  # m/s
YAW_RATE_SCALE = 2.0      # rad/s
DOF_SPEED_SCALE = 6.0     # rad/s, norm over dof velocities
VERTICAL_SPEED_SCALE = 1.0  # m/s


@dataclass
class FrameSignals:
    """Per-frame derived signals for one trajectory."""

    fps: float
    num_frames: int
    height: np.ndarray                 # (N,) root z
    planar_speed: np.ndarray           # (N,) horizontal root speed m/s
    vertical_speed: np.ndarray         # (N,) abs vertical root speed m/s
    yaw_rate: np.ndarray               # (N,) abs heading change rate rad/s
    dof_speed: np.ndarray              # (N,) norm of dof velocities
    pose_change: np.ndarray            # (N,) frame-to-frame dof position change
    heading: np.ndarray                # (N,) unwrapped yaw rad
    activity: np.ndarray               # (N,) 0..1 combined motion intensity
    stillness: np.ndarray              # (N,) 0..1 = 1 - activity (smoothed)
    foot_contact: np.ndarray           # (N, 2) left/right contact 0/1
    foot_contact_confidence: np.ndarray  # (N, 2)
    contact_available: bool


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if window <= 1 or x.size <= 2:
        return x.astype(np.float64)
    window = int(min(window, x.size))
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(padded, kernel, mode="valid")[: x.size]


def _yaw_from_xyzw(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    norm = np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-9, None)
    q = q / norm
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.unwrap(yaw)


def _clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def compute_frame_signals(
    qpos: np.ndarray,
    qvel: np.ndarray,
    fps: float,
    local_body_pos: Optional[np.ndarray] = None,
    foot_body_indices=(6, 14),
    smooth_window: int = 5,
) -> FrameSignals:
    qpos = np.asarray(qpos, dtype=np.float64)
    qvel = np.asarray(qvel, dtype=np.float64)
    n = int(qpos.shape[0])
    fps = float(fps)

    root_pos = qpos[:, 0:3]
    root_rot = qpos[:, 3:7]
    dof_pos = qpos[:, 7:]
    root_lin_vel = qvel[:, 0:3]
    dof_vel = qvel[:, 6:]

    height = root_pos[:, 2].copy()
    planar_speed = np.linalg.norm(root_lin_vel[:, 0:2], axis=1)
    vertical_speed = np.abs(root_lin_vel[:, 2])
    dof_speed = np.linalg.norm(dof_vel, axis=1)

    heading = _yaw_from_xyzw(root_rot)
    if n > 1:
        yaw_rate = np.abs(np.gradient(heading)) * fps
    else:
        yaw_rate = np.zeros(n, dtype=np.float64)

    pose_change = np.zeros(n, dtype=np.float64)
    if n > 1:
        diff = np.linalg.norm(np.diff(dof_pos, axis=0), axis=1) * fps
        pose_change[1:] = diff
        pose_change[0] = diff[0] if diff.size else 0.0

    activity_raw = (
        0.45 * _clamp01(planar_speed / PLANAR_SPEED_SCALE)
        + 0.20 * _clamp01(yaw_rate / YAW_RATE_SCALE)
        + 0.30 * _clamp01(dof_speed / DOF_SPEED_SCALE)
        + 0.05 * _clamp01(vertical_speed / VERTICAL_SPEED_SCALE)
    )
    activity = _clamp01(_moving_average(activity_raw, smooth_window))
    stillness = 1.0 - activity

    foot_contact, foot_conf, contact_available = _foot_contacts(
        n, fps, local_body_pos, foot_body_indices
    )

    return FrameSignals(
        fps=fps,
        num_frames=n,
        height=height.astype(np.float32),
        planar_speed=planar_speed.astype(np.float32),
        vertical_speed=vertical_speed.astype(np.float32),
        yaw_rate=yaw_rate.astype(np.float32),
        dof_speed=dof_speed.astype(np.float32),
        pose_change=pose_change.astype(np.float32),
        heading=heading.astype(np.float32),
        activity=activity.astype(np.float32),
        stillness=stillness.astype(np.float32),
        foot_contact=foot_contact,
        foot_contact_confidence=foot_conf,
        contact_available=contact_available,
    )


def _foot_contacts(n, fps, local_body_pos, foot_body_indices):
    contacts = np.zeros((n, 2), dtype=np.float32)
    confidence = np.zeros((n, 2), dtype=np.float32)
    if local_body_pos is None:
        return contacts, confidence, False
    local = np.asarray(local_body_pos, dtype=np.float64)
    if local.ndim != 3 or local.shape[0] != n:
        return contacts, confidence, False
    height_margin = 0.05
    vel_thresh = 0.30
    for col, body_idx in enumerate(foot_body_indices):
        if body_idx < 0 or body_idx >= local.shape[1]:
            continue
        z = local[:, body_idx, 2]
        z_min = float(np.min(z))
        above = z - z_min
        vz = np.zeros_like(z)
        if n > 1:
            vz[:-1] = fps * (z[1:] - z[:-1])
            vz[-1] = vz[-2]
        h_score = 1.0 - above / max(height_margin, 1e-6)
        v_score = 1.0 - np.abs(vz) / max(vel_thresh, 1e-6)
        score = np.clip(0.5 * h_score + 0.5 * v_score, 0.0, 1.0)
        contact = (above <= height_margin) & (np.abs(vz) <= vel_thresh)
        contacts[:, col] = contact.astype(np.float32)
        confidence[:, col] = score.astype(np.float32)
    return contacts, confidence, True
