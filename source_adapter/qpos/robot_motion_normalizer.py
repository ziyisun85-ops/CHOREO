"""Normalize robot diffusion outputs into CHOREO-compatible G1 Skill."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
import xml.etree.ElementTree as ET

import numpy as np

from execution_runtime.tracker.gmt_runner import _ReferenceSampler
from source_adapter.feature_extraction import populate_skill_features
from execution_runtime.robot_state import ReferenceFrames
from source_adapter.skill import (
    Skill,
    SkillBoundaries,
    SkillRecoveryMeta,
    SkillRole,
    SkillSource,
    SkillTrackingMeta,
)
from source_adapter.diffusion.diffusion_formats import CanonicalRobotMotion
from source_adapter.diffusion.humanml3d_retarget import G1_DOF_INDICES
from execution_runtime.g1_joints import JOINT_ORDERS


SUPPORTED_ROBOTS = {"g1", "unitree_g1"}
SUPPORTED_JOINT_ORDERS = set(JOINT_ORDERS)


@dataclass
class RobotMotionNormalizerConfig:
    robot: str = "g1"
    dof: int = 23
    joint_order: str = "gmt_g1_23"
    robot_xml_path: str = "assets/robots/g1/g1.xml"
    root_quat_order: str = "xyzw"
    min_root_height: float = 0.2
    max_root_height: float = 1.6
    max_abs_qvel: float = 80.0
    # Match GMR / HumanML3D retarget: centered moving average on dof only.
    smoothing_window: int = 5


def _resolve(path: str) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = Path.cwd() / p
    return p


def _load_g1_joint_limits(xml_path: str, joint_order: str = "gmt_g1_23") -> Dict[str, tuple[float, float]]:
    path = _resolve(xml_path)
    if not path.exists():
        raise ValueError(f"G1 XML not found for robot motion normalizer: {path}")
    wanted = set(JOINT_ORDERS[joint_order])
    limits: Dict[str, tuple[float, float]] = {}
    root = ET.parse(str(path)).getroot()
    for joint in root.iter("joint"):
        name = joint.attrib.get("name")
        if name not in wanted:
            continue
        raw_range = joint.attrib.get("range")
        if not raw_range:
            raise ValueError(f"{path}: joint {name} has no range")
        lo, hi = [float(part) for part in raw_range.split()]
        limits[name] = (lo, hi)
    missing = sorted(wanted - set(limits.keys()))
    if missing:
        raise ValueError(f"{path}: missing G1 joint limits for {missing}")
    return limits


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


def smooth_dof_trajectory(dof_pos: np.ndarray, window: int = 5) -> np.ndarray:
    """Centered moving-average smooth on joint columns (GMR-compatible)."""
    values = np.asarray(dof_pos, dtype=np.float32)
    window = int(window)
    if window <= 1 or values.shape[0] < window:
        return values.astype(np.float32, copy=True)
    # Asymmetric padding keeps exactly N samples for both odd and even windows.
    pad_left = (window - 1) // 2
    pad_right = window // 2
    padded = np.pad(values, ((pad_left, pad_right), (0, 0)), mode="edge")
    total = np.cumsum(padded, axis=0, dtype=np.float64)
    total = np.vstack([np.zeros((1, values.shape[1]), dtype=np.float64), total])
    return ((total[window:] - total[:-window]) / float(window)).astype(np.float32)


class RobotMotionNormalizer:
    """Validate and wrap robot qpos diffusion output as Skill."""

    def __init__(self, config: RobotMotionNormalizerConfig | None = None) -> None:
        self.config = config or RobotMotionNormalizerConfig()
        if self.config.joint_order not in JOINT_ORDERS or self.config.dof != len(JOINT_ORDERS[self.config.joint_order]):
            raise ValueError("normalizer G1 joint dimension/order mismatch")
        self.joint_limits = _load_g1_joint_limits(self.config.robot_xml_path, self.config.joint_order)

    def normalize(
        self,
        canonical: CanonicalRobotMotion,
        name: str,
        source_metadata: Optional[Dict[str, Any]] = None,
        skill_type: str = "full_body",
        recovery_tag: str = "normal",
        source_type: str = "diffusion_generated",
    ) -> Skill:
        qpos = np.asarray(canonical.qpos, dtype=np.float32).copy()
        semantic_text = f"{name} {skill_type} {recovery_tag}".lower()
        low_pose = any(
            token in semantic_text
            for token in ("crouch", "squat", "crawl", "lie", "fall", "get_up", "getup")
        )
        ground_shift = 0.0
        if low_pose and float(np.min(qpos[:, 2])) < 0.0:
            ground_shift = -float(np.min(qpos[:, 2]))
            qpos[:, 2] += ground_shift
        self._validate_canonical(canonical, qpos=qpos, allow_low_pose=low_pose)
        qpos[:, 3:7] = self._normalized_quat(qpos[:, 3:7])
        smoothing = self._apply_temporal_smoothing(qpos)
        # Always derive qvel from the smoothed qpos so velocities stay consistent.
        qvel = _qvel_from_qpos(qpos, float(canonical.fps), None)
        self._validate_qvel(qvel, qpos.shape[0])
        self._validate_joint_limits(qpos[:, 7:])

        metadata: Dict[str, Any] = dict(source_metadata or {})
        metadata.update(dict(canonical.metadata or {}))
        metadata.update(
            {
                "detected_type": "robot_qpos",
                "conversion_path": "robot_qpos_normalize",
                "robot": canonical.robot,
                "joint_order": canonical.joint_order,
                "source_model": canonical.source_model,
                "root_height_policy": "semantic_low_pose" if low_pose else "upright",
                "ground_normalization_shift_m": ground_shift,
                "temporal_smoothing": smoothing,
            }
        )
        motion = Skill(
            name=name,
            fps=float(canonical.fps),
            dof=int(self.config.dof),
            dof_order=self.config.joint_order,
            qpos=qpos,
            qvel=qvel,
            source=SkillSource(
                type=source_type,
                original_asset=canonical.source_path,
                adapter="DiffusionMotionAdapter+RobotMotionNormalizer",
                metadata=metadata,
            ),
            role=SkillRole(skill_type=skill_type, recovery_tag=recovery_tag),
            boundaries=SkillBoundaries(default_start_frame=0, default_end_frame=qpos.shape[0]),
            local_body_pos=None,
            features={},
            semantic_metadata={
                "description": (
                    "Robot qpos generator output normalized into CHOREO Skill; "
                    "requires tracker validation before planner exposure."
                ),
                "text_prompt": canonical.prompt,
                "limitations": "robot_qpos_only; tracker_validation_required",
                "root_height_policy": "semantic_low_pose" if low_pose else "upright",
            },
            tracking=SkillTrackingMeta(
                primary_tracker="gmt_g1",
                recommended_tracker="gmt_g1",
                tracker_spec="configs/trackers/gmt_g1.yaml",
                playability={"status": "not_run"},
            ),
            recovery=SkillRecoveryMeta(enabled=False),
            tracker_audit={
                "gmt_g1": {
                    "status": "not_run",
                    "source": f"{source_type}_robot_qpos_normalizer",
                    "planner_exposure": "blocked_until_tracker_validated",
                }
            },
        )
        return populate_skill_features(motion)

    def _validate_canonical(
        self,
        canonical: CanonicalRobotMotion,
        *,
        qpos: np.ndarray | None = None,
        allow_low_pose: bool = False,
    ) -> None:
        robot = str(canonical.robot).lower()
        if robot not in SUPPORTED_ROBOTS:
            raise ValueError(f"unsupported robot diffusion output {canonical.robot!r}")
        if canonical.joint_order not in SUPPORTED_JOINT_ORDERS:
            raise ValueError(
                f"unsupported robot joint_order {canonical.joint_order!r}; "
                f"expected one of {sorted(SUPPORTED_JOINT_ORDERS)}"
            )
        if canonical.joint_order != self.config.joint_order:
            raise ValueError("source and normalizer G1 joint orders differ")
        if canonical.root_quat_order != self.config.root_quat_order:
            raise ValueError(
                f"root_quat_order must be {self.config.root_quat_order}, "
                f"got {canonical.root_quat_order}"
            )
        qpos = np.asarray(canonical.qpos if qpos is None else qpos)
        if qpos.ndim != 2 or qpos.shape[1] != 7 + self.config.dof:
            raise ValueError(
                f"robot qpos must have shape (N, {7 + self.config.dof}), got {qpos.shape}"
            )
        if qpos.shape[0] < 2:
            raise ValueError("robot qpos must contain at least two frames")
        if not np.all(np.isfinite(qpos)):
            raise ValueError("robot qpos contains NaN or inf")
        height = qpos[:, 2]
        min_height = -0.05 if allow_low_pose else self.config.min_root_height
        if float(np.min(height)) < min_height:
            raise ValueError(
                f"robot qpos root height below {min_height}: "
                f"{float(np.min(height)):.3f}"
            )
        if float(np.max(height)) > self.config.max_root_height:
            raise ValueError(
                f"robot qpos root height above {self.config.max_root_height}: "
                f"{float(np.max(height)):.3f}"
            )
        quat_norm = np.linalg.norm(qpos[:, 3:7], axis=1)
        if float(np.min(quat_norm)) < 1e-5:
            raise ValueError("robot qpos root quaternion has near-zero norm")
        fps = float(canonical.fps)
        if fps <= 0.0:
            raise ValueError("robot qpos fps must be positive")

    def _validate_qvel(self, qvel: np.ndarray, frames: int) -> None:
        if qvel.ndim != 2 or qvel.shape != (frames, 6 + self.config.dof):
            raise ValueError(
                f"robot qvel must have shape ({frames}, {6 + self.config.dof}), got {qvel.shape}"
            )
        if not np.all(np.isfinite(qvel)):
            raise ValueError("robot qvel contains NaN or inf")
        if float(np.max(np.abs(qvel))) > self.config.max_abs_qvel:
            raise ValueError(
                f"robot qvel exceeds max_abs_qvel={self.config.max_abs_qvel}"
            )

    def _validate_joint_limits(self, dof_pos: np.ndarray) -> None:
        for dof_idx, joint_name in enumerate(JOINT_ORDERS[self.config.joint_order]):
            lo, hi = self.joint_limits[joint_name]
            values = dof_pos[:, dof_idx]
            if float(np.min(values)) < lo - 1e-5 or float(np.max(values)) > hi + 1e-5:
                raise ValueError(
                    f"robot qpos joint {joint_name} exceeds XML range "
                    f"[{lo}, {hi}]"
                )

    def _apply_temporal_smoothing(self, qpos: np.ndarray) -> Dict[str, Any]:
        """Smooth joint trajectory in-place; leave root pose/orientation untouched."""
        window = int(self.config.smoothing_window)
        applied = window if qpos.shape[0] >= window and window > 1 else 1
        if applied > 1:
            qpos[:, 7:] = smooth_dof_trajectory(qpos[:, 7:], window=applied)
        return {
            "window_frames": applied,
            "method": "centered_moving_average",
            "applied_to": "dof_pos",
        }

    @staticmethod
    def _normalized_quat(quat: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(quat, axis=1, keepdims=True)
        norm = np.clip(norm, 1e-9, None)
        return (quat / norm).astype(np.float32)
