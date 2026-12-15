"""Named G1 reference orders; GMT-23 differs from the 23-DoF hardware model."""
from __future__ import annotations

import numpy as np

G1_23_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
]
G1_29_JOINT_NAMES = [
    *G1_23_JOINT_NAMES[:19],
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    *G1_23_JOINT_NAMES[19:],
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
JOINT_ORDERS = {"gmt_g1_23": G1_23_JOINT_NAMES, "g1_29": G1_29_JOINT_NAMES}
GMT_INDICES = np.array([G1_29_JOINT_NAMES.index(n) for n in G1_23_JOINT_NAMES])
WRIST_INDICES = np.array([i for i, n in enumerate(G1_29_JOINT_NAMES) if "wrist" in n])


def joint_order_for_width(width: int) -> str:
    for order, names in JOINT_ORDERS.items():
        if width == len(names):
            return order
    raise ValueError(f"unsupported G1 joint dimension: {width}")


def convert_g1_joints(values, source_order: str, target_order: str) -> np.ndarray:
    """Project by name, or complete missing wrists with explicit zero defaults."""
    if source_order not in JOINT_ORDERS or target_order not in JOINT_ORDERS:
        raise ValueError(f"unsupported G1 joint order: {source_order!r} -> {target_order!r}")
    source = np.asarray(values, dtype=np.float32)
    source_names, target_names = JOINT_ORDERS[source_order], JOINT_ORDERS[target_order]
    if source.ndim < 1 or source.shape[-1] != len(source_names):
        raise ValueError(f"joint dimension does not match {source_order}: {source.shape}")
    if not np.all(np.isfinite(source)):
        raise ValueError("non-finite G1 joint values")
    out = np.zeros((*source.shape[:-1], len(target_names)), dtype=np.float32)
    for i, name in enumerate(target_names):
        if name in source_names:
            out[..., i] = source[..., source_names.index(name)]
    return out
