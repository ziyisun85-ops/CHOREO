"""G1 serial pitch/roll joint order (SDK2 unitree_hg, NOT parallel A/B mode)."""
from __future__ import annotations

import numpy as np

G1_29 = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
GMT_23 = tuple(name for name in G1_29 if "wrist" not in name)
GMT_INDICES = np.array([G1_29.index(name) for name in GMT_23])
WRIST_INDICES = np.array([i for i, name in enumerate(G1_29) if "wrist" in name])


def reorder(values, source_names, target_names):
    """Never infer an order from vector length or silently pad absent joints."""
    source_names, target_names = tuple(source_names), tuple(target_names)
    if len(set(source_names)) != len(source_names) or len(set(target_names)) != len(target_names):
        raise ValueError("duplicate joint names")
    values = np.asarray(values, dtype=np.float32)
    if values.ndim < 1 or values.shape[-1] != len(source_names):
        raise ValueError("joint vector/name dimensions differ")
    if not np.isfinite(values).all():
        raise ValueError("non-finite joint values")
    missing = set(target_names) - set(source_names)
    if missing:
        raise ValueError(f"missing hardware joints: {sorted(missing)}")
    return values[..., [source_names.index(name) for name in target_names]].copy()


def expand_gmt(values, explicit_29_defaults):
    values = np.asarray(values, dtype=np.float32)
    defaults = np.asarray(explicit_29_defaults, dtype=np.float32)
    if values.shape[-1:] != (23,) or defaults.shape != (29,):
        raise ValueError("expected GMT 23-vector(s) and explicit 29-joint defaults")
    out = np.broadcast_to(defaults, (*values.shape[:-1], 29)).copy()
    out[..., GMT_INDICES] = values
    if not np.isfinite(out).all():
        raise ValueError("non-finite joint values")
    return out
