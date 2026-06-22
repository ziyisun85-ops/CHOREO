"""Minimal HumanML3D -> G1 retargeting helpers for diffusion wave MVP.

This module intentionally implements only one conservative profile:
`upper_body_wave_v1`. It keeps the G1 root, lower body, waist, and left arm on a
validated stand-ready SkillMotion frame, then maps HumanML3D right-arm motion
onto the four actuated G1 right-arm joints.

It is not a full-body SMPL/HumanML3D retargeter.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np

from low_level_execution.gmt_tracking_runner import _ReferenceSampler
from middle_architecture.feature_extraction import populate_skillmotion_features
from middle_architecture.robot_state import ReferenceFrames
from middle_architecture.skill_motion import (
    SkillMotion,
    SkillMotionBoundaries,
    SkillMotionRecoveryMeta,
    SkillMotionRole,
    SkillMotionSource,
    SkillMotionTrackingMeta,
    load_skillmotion,
)


HUMANML3D_22_JOINTS = {
    "pelvis": 0,
    "spine": 3,
    "chest": 9,
    "neck": 12,
    "right_shoulder": 17,
    "right_elbow": 19,
    "right_wrist": 21,
}

G1_DOF_INDICES = {
    "left_hip_pitch_joint": 0,
    "left_hip_roll_joint": 1,
    "left_hip_yaw_joint": 2,
    "left_knee_joint": 3,
    "left_ankle_pitch_joint": 4,
    "left_ankle_roll_joint": 5,
    "right_hip_pitch_joint": 6,
    "right_hip_roll_joint": 7,
    "right_hip_yaw_joint": 8,
    "right_knee_joint": 9,
    "right_ankle_pitch_joint": 10,
    "right_ankle_roll_joint": 11,
    "waist_yaw_joint": 12,
    "waist_roll_joint": 13,
    "waist_pitch_joint": 14,
    "left_shoulder_pitch_joint": 15,
    "left_shoulder_roll_joint": 16,
    "left_shoulder_yaw_joint": 17,
    "left_elbow_joint": 18,
    "right_shoulder_pitch_joint": 19,
    "right_shoulder_roll_joint": 20,
    "right_shoulder_yaw_joint": 21,
    "right_elbow_joint": 22,
}

RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
]

SUPPORTED_PROFILE = "upper_body_wave_v1"


@dataclass
class UpperBodyWaveRetargetConfig:
    profile: str = SUPPORTED_PROFILE
    base_library_root: str = "skillmotion_library"
    base_pose_skill: str = "stable_stand_bridge"
    robot_xml_path: str = "assets/robots/g1/g1.xml"
    active_side: str = "right"
    controlled_joints: List[str] = field(default_factory=lambda: list(RIGHT_ARM_JOINTS))
    output_fps: float = 50.0
    max_shoulder_pitch_delta: float = 0.55
    max_shoulder_roll_delta: float = 0.45
    max_shoulder_yaw_delta: float = 0.35
    max_elbow_delta: float = 0.45

    def validate(self) -> None:
        if self.profile != SUPPORTED_PROFILE:
            raise ValueError(
                "unsupported retarget profile "
                f"{self.profile!r}; expected {SUPPORTED_PROFILE!r}"
            )
        if self.active_side != "right":
            raise ValueError("upper_body_wave_v1 supports active_side='right' only")
        if list(self.controlled_joints) != RIGHT_ARM_JOINTS:
            raise ValueError(
                "upper_body_wave_v1 controlled_joints must be exactly "
                f"{RIGHT_ARM_JOINTS}"
            )
        if float(self.output_fps) <= 0.0:
            raise ValueError("output_fps must be positive")


@dataclass
class RetargetDiagnostics:
    input_frames: int
    output_frames: int
    input_fps: float
    output_fps: float
    human_arm_length: float
    g1_arm_length: float
    scale: float
    controlled_joint_ranges: Dict[str, List[float]]


def load_joint_limits(xml_path: str, joint_names: List[str]) -> Dict[str, Tuple[float, float]]:
    path = Path(xml_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise ValueError(f"G1 XML not found for joint limits: {path}")

    root = ET.parse(str(path)).getroot()
    limits: Dict[str, Tuple[float, float]] = {}
    for joint in root.iter("joint"):
        name = joint.attrib.get("name")
        if name not in joint_names:
            continue
        raw_range = joint.attrib.get("range")
        if not raw_range:
            raise ValueError(f"{path}: joint {name} has no range")
        parts = [float(v) for v in raw_range.split()]
        if len(parts) != 2:
            raise ValueError(f"{path}: joint {name} range must have two values")
        limits[name] = (parts[0], parts[1])

    missing = [name for name in joint_names if name not in limits]
    if missing:
        raise ValueError(f"{path}: missing joint limits for {missing}")
    return limits


def _resample_frames(values: np.ndarray, in_fps: float, out_fps: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim < 1 or values.shape[0] < 2:
        raise ValueError("raw motion must contain at least two frames")
    if in_fps <= 0.0 or out_fps <= 0.0:
        raise ValueError("input and output fps must be positive")
    duration = float(values.shape[0] - 1) / float(in_fps)
    out_frames = max(2, int(round(duration * float(out_fps))) + 1)
    src_t = np.linspace(0.0, duration, values.shape[0], dtype=np.float32)
    dst_t = np.linspace(0.0, duration, out_frames, dtype=np.float32)
    flat = values.reshape(values.shape[0], -1)
    out = np.zeros((out_frames, flat.shape[1]), dtype=np.float32)
    for col in range(flat.shape[1]):
        out[:, col] = np.interp(dst_t, src_t, flat[:, col])
    return out.reshape((out_frames,) + values.shape[1:]).astype(np.float32)


def _smooth(values: np.ndarray, window: int = 5) -> np.ndarray:
    if values.shape[0] < 3 or window <= 1:
        return values.astype(np.float32)
    kernel = np.ones(window, dtype=np.float32) / float(window)
    pad = window // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    out = np.zeros_like(values, dtype=np.float32)
    for col in range(values.shape[1]):
        out[:, col] = np.convolve(padded[:, col], kernel, mode="valid")
    return out.astype(np.float32)


def _angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    denom = np.clip(denom, 1e-6, None)
    dot = np.sum(a * b, axis=1) / denom
    return np.arccos(np.clip(dot, -1.0, 1.0)).astype(np.float32)


def _qvel_from_qpos(qpos: np.ndarray, fps: float, local_body_pos: Optional[np.ndarray]) -> np.ndarray:
    reference = ReferenceFrames(
        fps=float(fps),
        root_pos=qpos[:, 0:3],
        root_rot=qpos[:, 3:7],
        dof_pos=qpos[:, 7:],
        local_body_pos=local_body_pos,
    )
    sampler = _ReferenceSampler(reference)
    return np.concatenate(
        [sampler.root_vel, sampler.root_ang_vel, sampler.dof_vel], axis=1
    ).astype(np.float32)


class HumanML3DToG1UpperBodyRetargeter:
    """Retarget HumanML3D right-arm wave into a stand-ready G1 SkillMotion."""

    def __init__(self, config: UpperBodyWaveRetargetConfig) -> None:
        config.validate()
        self.config = config
        self.joint_limits = load_joint_limits(
            config.robot_xml_path, list(config.controlled_joints)
        )

    def retarget(
        self,
        raw_motion: Any,
        name: str,
        source_asset: str,
        source_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[SkillMotion, RetargetDiagnostics]:
        joints = np.asarray(raw_motion.joints, dtype=np.float32)
        if joints.ndim != 3 or joints.shape[1] < 22 or joints.shape[2] != 3:
            raise ValueError(
                "HumanML3D raw motion must have shape (frames, >=22 joints, 3); "
                f"got {joints.shape}"
            )
        if getattr(raw_motion, "skeleton", "") != "humanml3d_22":
            raise ValueError(
                "upper_body_wave_v1 accepts raw_motion.skeleton='humanml3d_22' only"
            )

        base = load_skillmotion(
            self.config.base_library_root, self.config.base_pose_skill
        )
        base_idx = int(base.boundaries.entry_window_start or base.boundaries.default_start_frame)
        base_idx = max(0, min(base_idx, base.num_frames - 1))
        base_qpos = base.qpos[base_idx].astype(np.float32)
        base_local = (
            base.local_body_pos[base_idx].astype(np.float32)
            if base.local_body_pos is not None
            else None
        )

        resampled = _resample_frames(
            joints, float(raw_motion.fps), float(self.config.output_fps)
        )
        n = int(resampled.shape[0])

        shoulder = resampled[:, HUMANML3D_22_JOINTS["right_shoulder"], :]
        elbow = resampled[:, HUMANML3D_22_JOINTS["right_elbow"], :]
        wrist = resampled[:, HUMANML3D_22_JOINTS["right_wrist"], :]
        upper = elbow - shoulder
        fore = wrist - elbow
        rel = wrist - shoulder
        centered = rel - rel[0:1]

        human_arm_length = float(
            np.median(np.linalg.norm(upper, axis=1) + np.linalg.norm(fore, axis=1))
        )
        # Approximate actuated G1 shoulder-to-hand length from XML body offsets.
        g1_arm_length = 0.225
        scale = g1_arm_length / max(human_arm_length, 1e-5)
        delta = centered * scale

        base_dof = base_qpos[7:].astype(np.float32)
        targets = np.tile(base_dof[None, :], (n, 1)).astype(np.float32)

        elbow_angle = _angle_between(upper, fore)
        elbow_delta = elbow_angle - float(elbow_angle[0])

        raw_joint_targets = np.zeros((n, 4), dtype=np.float32)
        raw_joint_targets[:, 0] = (
            base_dof[G1_DOF_INDICES["right_shoulder_pitch_joint"]]
            + np.clip(-2.2 * delta[:, 1],
                      -self.config.max_shoulder_pitch_delta,
                      self.config.max_shoulder_pitch_delta)
        )
        raw_joint_targets[:, 1] = (
            base_dof[G1_DOF_INDICES["right_shoulder_roll_joint"]]
            + np.clip(-1.8 * delta[:, 0],
                      -self.config.max_shoulder_roll_delta,
                      self.config.max_shoulder_roll_delta)
        )
        raw_joint_targets[:, 2] = (
            base_dof[G1_DOF_INDICES["right_shoulder_yaw_joint"]]
            + np.clip(1.5 * delta[:, 2],
                      -self.config.max_shoulder_yaw_delta,
                      self.config.max_shoulder_yaw_delta)
        )
        raw_joint_targets[:, 3] = (
            base_dof[G1_DOF_INDICES["right_elbow_joint"]]
            + np.clip(elbow_delta,
                      -self.config.max_elbow_delta,
                      self.config.max_elbow_delta)
        )
        raw_joint_targets = _smooth(raw_joint_targets, window=5)

        for col, joint_name in enumerate(RIGHT_ARM_JOINTS):
            lo, hi = self.joint_limits[joint_name]
            dof_idx = G1_DOF_INDICES[joint_name]
            targets[:, dof_idx] = np.clip(raw_joint_targets[:, col], lo, hi)

        qpos = np.tile(base_qpos[None, :], (n, 1)).astype(np.float32)
        qpos[:, 7:] = targets
        local_body_pos = (
            np.tile(base_local[None, :, :], (n, 1, 1)).astype(np.float32)
            if base_local is not None
            else None
        )
        qvel = _qvel_from_qpos(qpos, float(self.config.output_fps), local_body_pos)

        metadata = dict(source_metadata or {})
        metadata.update(
            {
                "raw_skeleton": "humanml3d_22",
                "retarget_profile": self.config.profile,
                "retarget_scope": "upper_body_only",
                "base_pose_skill": self.config.base_pose_skill,
                "base_pose_frame": base_idx,
                "active_side": self.config.active_side,
                "controlled_joints": list(self.config.controlled_joints),
                "output_fps": float(self.config.output_fps),
                "humanml3d_joint_indices": {
                    key: HUMANML3D_22_JOINTS[key]
                    for key in ["right_shoulder", "right_elbow", "right_wrist"]
                },
            }
        )
        if hasattr(raw_motion, "metadata"):
            metadata.update(dict(getattr(raw_motion, "metadata") or {}))

        raw_metadata = (
            dict(getattr(raw_motion, "metadata") or {})
            if hasattr(raw_motion, "metadata")
            else {}
        )
        limitations = "lower_body_stand_ready_fixed; not full_body_diffusion_retargeting"
        if bool(raw_metadata.get("synthetic_fixture")):
            limitations += "; synthetic_fixture_not_real_mdm_generation"

        motion = SkillMotion(
            name=name,
            fps=float(self.config.output_fps),
            dof=23,
            qpos=qpos,
            qvel=qvel,
            source=SkillMotionSource(
                type="diffusion_generated",
                original_asset=source_asset,
                adapter="DiffusionMotionAdapter+HumanML3DToG1UpperBodyRetargeter",
                metadata=metadata,
            ),
            role=SkillMotionRole(skill_type="upper_body_gesture", recovery_tag="normal"),
            boundaries=SkillMotionBoundaries(default_start_frame=0, default_end_frame=n),
            local_body_pos=local_body_pos,
            features={},
            semantic_metadata={
                "description": (
                    "Upper-body-only right-hand wave retargeted from HumanML3D raw "
                    "motion; lower body/root/left arm remain fixed to stand_ready."
                ),
                "limitations": limitations,
                "text_prompt": getattr(raw_motion, "text", None),
            },
            tracking=SkillMotionTrackingMeta(
                primary_tracker="gmt_g1",
                recommended_tracker="gmt_g1",
                tracker_spec="configs/trackers/gmt_g1.yaml",
                playability={"status": "not_run"},
            ),
            recovery=SkillMotionRecoveryMeta(enabled=False),
            tracker_audit={
                "gmt_g1": {
                    "status": "not_run",
                    "source": "diffusion_upper_body_retarget",
                    "limitations": "upper_body_only",
                }
            },
        )
        motion = populate_skillmotion_features(motion)
        diagnostics = RetargetDiagnostics(
            input_frames=int(joints.shape[0]),
            output_frames=n,
            input_fps=float(raw_motion.fps),
            output_fps=float(self.config.output_fps),
            human_arm_length=human_arm_length,
            g1_arm_length=g1_arm_length,
            scale=float(scale),
            controlled_joint_ranges={
                joint: [
                    float(np.min(motion.dof_pos[:, G1_DOF_INDICES[joint]])),
                    float(np.max(motion.dof_pos[:, G1_DOF_INDICES[joint]])),
                ]
                for joint in RIGHT_ARM_JOINTS
            },
        )
        motion.semantic_metadata["retarget_diagnostics"] = {
            "input_frames": diagnostics.input_frames,
            "output_frames": diagnostics.output_frames,
            "input_fps": diagnostics.input_fps,
            "output_fps": diagnostics.output_fps,
            "human_arm_length": diagnostics.human_arm_length,
            "g1_arm_length": diagnostics.g1_arm_length,
            "scale": diagnostics.scale,
            "controlled_joint_ranges": diagnostics.controlled_joint_ranges,
        }
        return motion, diagnostics
