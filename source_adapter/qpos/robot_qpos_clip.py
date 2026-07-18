"""Adapter: robot qpos .npz/.npy -> G1 Skill (no human retargeting).

Mirrors the QposClipAdapter/Lafan1CsvClipAdapter `convert(spec, role)` shape so the
asset OnboardingAgent can register robot-qpos diffusion/RL outputs through its
existing convert -> ValidationGate -> register pipeline. Reuses the diffusion
format detector + RobotQposParser + RobotMotionNormalizer; never fabricates qpos.
"""
from __future__ import annotations

from source_adapter.diffusion.diffusion_formats import (
    DiffusionMotionFormatDetector,
    DiffusionMotionType,
)
from source_adapter.diffusion.diffusion_parsers import parse_diffusion_motion
from source_adapter.qpos.robot_motion_normalizer import RobotMotionNormalizer


class RobotQposClipAdapter:
    def __init__(self, motions_root: str = ".") -> None:
        self.motions_root = motions_root

    def convert(self, spec, role):
        path = spec.motion_file
        detection = DiffusionMotionFormatDetector().detect(
            str(path), metadata={"robot": "g1", "joint_order": "gmt_g1_23"}
        )
        if (
            detection.detected_type != DiffusionMotionType.ROBOT_QPOS
            or detection.required_conversion_path != "robot_qpos_normalize"
        ):
            raise ValueError(
                f"{path}: not a convertible G1 robot-qpos file "
                f"(detected={detection.detected_type.value}, "
                f"conversion={detection.required_conversion_path}, "
                f"missing={detection.missing_fields})"
            )
        canonical = parse_diffusion_motion(str(path), detection=detection, config=None)
        return RobotMotionNormalizer().normalize(
            canonical,
            name=spec.name,
            skill_type=role.skill_type,
            recovery_tag=role.recovery_tag,
        )
