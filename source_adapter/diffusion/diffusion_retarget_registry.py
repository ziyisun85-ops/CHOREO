"""Registry for diffusion human-motion retargeting profiles."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from source_adapter.skill import Skill
from source_adapter.diffusion.diffusion_formats import (
    CanonicalHumanMotion,
    DiffusionRetargetingNotImplemented,
)
from source_adapter.diffusion.humanml3d_retarget import (
    SUPPORTED_PROFILE,
    HumanML3DToG1UpperBodyRetargeter,
    UpperBodyWaveRetargetConfig,
)


UNSUPPORTED_FULL_BODY_PROFILES = {
    "full_body_walk_v1",
    "full_body_dance_v1",
    "full_body_general_v1",
    "full_body_v1",
}
GMR_FULL_BODY_PROFILES = {
    "full_body_humanml3d_gmr_v1",
}


@dataclass
class _RawHumanMotionView:
    joints: np.ndarray
    skeleton: str
    fps: float
    text: Optional[str]
    source_path: Optional[str]
    metadata: Dict[str, Any]


class RetargeterRegistry:
    """Select a human-to-G1 retargeter from a retarget profile."""

    supported_profiles = {SUPPORTED_PROFILE}

    def convert(
        self,
        canonical: CanonicalHumanMotion,
        config: Any,
        name: str,
        source_asset: str,
        source_metadata: Optional[Dict[str, Any]] = None,
    ) -> Skill:
        profile = str(getattr(config, "retarget_profile", "") or "")
        if profile not in self.supported_profiles:
            reason = (
                "full_body_retargeter_not_available"
                if profile in UNSUPPORTED_FULL_BODY_PROFILES
                else "retarget_profile_not_supported"
            )
            raise DiffusionRetargetingNotImplemented(
                f"Diffusion retarget profile {profile!r} is not implemented "
                f"({reason}). Supported profiles: {sorted(self.supported_profiles)}."
            )
        if canonical.skeleton_type != "humanml3d_22":
            raise DiffusionRetargetingNotImplemented(
                "upper_body_wave_v1 accepts CanonicalHumanMotion skeleton_type="
                f"'humanml3d_22' only; got {canonical.skeleton_type!r}"
            )
        if str(getattr(config, "skill_type", "")) != "upper_body_gesture":
            raise ValueError(
                "upper_body_wave_v1 requires role.skill_type='upper_body_gesture'"
            )

        repo_root = Path(__file__).resolve().parents[2]
        base_library_root = Path(
            str(getattr(config, "base_library_root", "assets/actions/skills"))
        )
        if not base_library_root.is_absolute():
            base_library_root = repo_root / base_library_root
        base_pose_skill = str(getattr(config, "base_pose_skill", "stable_stand_bridge"))
        if not (base_library_root / base_pose_skill / "metadata.yaml").exists():
            # Semantic action ids belong to the planner; retargeting needs the
            # concrete SkillMotion asset directory.
            from task_plan.skill_registry import SkillRegistry

            registry_path = repo_root / "configs" / "skills.yaml"
            base_pose_skill = SkillRegistry.from_yaml(registry_path).get(
                base_pose_skill
            ).library_entry

        retargeting = dict((getattr(config, "raw", {}) or {}).get("retargeting") or {})
        smoothing = dict(retargeting.get("trajectory_smoothing") or {})
        entry_control = dict(retargeting.get("entry_control") or {})

        retarget_config = UpperBodyWaveRetargetConfig(
            profile=profile,
            base_library_root=str(base_library_root),
            base_pose_skill=base_pose_skill,
            robot_xml_path=str(
                repo_root / "assets" / "robots" / "g1" / "g1.xml"
            ),
            active_side=str(getattr(config, "active_side", "right")),
            controlled_joints=list(getattr(config, "controlled_joints", []) or []),
            output_fps=float(getattr(config, "output_fps", canonical.fps)),
            smoothing_cutoff_hz=float(smoothing.get("cutoff_hz", 3.0)),
            smoothing_filter_order=int(smoothing.get("filter_order", 4)),
            entry_ease_s=float(smoothing.get("entry_ease_s", 0.40)),
            terminal_ease_s=float(smoothing.get("terminal_ease_s", 0.40)),
            joint_margin_rad=float(smoothing.get("joint_margin_rad", 0.05)),
            action_ramp_steps=int(entry_control.get("action_ramp_steps", 20)),
            pd_target_slew_rate_rad_s=float(
                entry_control.get("pd_target_slew_rate_rad_s", 3.0)
            ),
        )
        raw_view = _RawHumanMotionView(
            joints=np.asarray(canonical.joint_positions, dtype=np.float32),
            skeleton=canonical.skeleton_type,
            fps=float(canonical.fps),
            text=canonical.prompt,
            source_path=canonical.source_path,
            metadata=dict(canonical.metadata or {}),
        )
        retargeter = HumanML3DToG1UpperBodyRetargeter(retarget_config)
        motion, _diagnostics = retargeter.retarget(
            raw_motion=raw_view,
            name=name,
            source_asset=source_asset,
            source_metadata=source_metadata,
        )
        return motion
