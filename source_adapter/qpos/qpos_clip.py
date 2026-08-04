from __future__ import annotations

from typing import Dict, Optional
import json
from pathlib import Path

import numpy as np
import yaml

from execution_runtime.tracker.gmt_runner import _ReferenceSampler
from execution_runtime.tracker.external import G1_23_JOINT_NAMES, G1_29_JOINT_NAMES
from source_adapter.feature_extraction import populate_skill_features
from execution_runtime.gmt_motion_adapter import GMTMotion, GmtMotionAdapter
from execution_runtime.robot_state import ReferenceFrames
from source_adapter.skill import (
    Skill,
    SkillBoundaries,
    SkillRecoveryMeta,
    SkillRole,
    SkillSource,
    SkillTrackingMeta,
)
from source_adapter.base import SourceAdapter
from task_plan.skill_registry import SkillSpec


ROLE_ASSIGNMENTS = {
    "walk_forward": ("locomotion", "normal", None),
    "kick_leg": ("locomotion", "dynamic", None),
    "crouch_down": ("locomotion", "normal", None),
    "stand_up": ("stabilization", "normal", None),
    "stable_stand_bridge": ("stabilization", "safe_reentry", "stand_ready"),
    "crouchwalk_bridge": ("stabilization", "normal", None),
}


def qpos_from_gmt_motion(motion: GMTMotion) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(motion.root_pos, dtype=np.float32),
            np.asarray(motion.root_rot, dtype=np.float32),
            np.asarray(motion.dof_pos, dtype=np.float32),
        ],
        axis=1,
    ).astype(np.float32)


def qvel_from_gmt_motion(motion: GMTMotion) -> np.ndarray:
    reference = ReferenceFrames(
        fps=float(motion.fps),
        root_pos=np.asarray(motion.root_pos, dtype=np.float32),
        root_rot=np.asarray(motion.root_rot, dtype=np.float32),
        dof_pos=np.asarray(motion.dof_pos, dtype=np.float32),
        local_body_pos=(
            np.asarray(motion.local_body_pos, dtype=np.float32)
            if motion.local_body_pos is not None
            else None
        ),
    )
    sampler = _ReferenceSampler(reference)
    return np.concatenate(
        [sampler.root_vel, sampler.root_ang_vel, sampler.dof_vel],
        axis=1,
    ).astype(np.float32)


def canonical_g1_dof(dof_pos: np.ndarray) -> tuple[np.ndarray, Dict[str, object]]:
    """Map official G1 29-DoF trajectories to the runtime's 23 joints."""
    values = np.asarray(dof_pos, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"G1 dof_pos must have shape (N, J), got {values.shape}")
    if values.shape[1] == 23:
        return values, {
            "source_dof": 23,
            "source_joint_order": list(G1_23_JOINT_NAMES),
            "runtime_joint_order": list(G1_23_JOINT_NAMES),
            "dropped_joints": [],
        }
    if values.shape[1] == 29:
        indices = [G1_29_JOINT_NAMES.index(name) for name in G1_23_JOINT_NAMES]
        dropped = [name for name in G1_29_JOINT_NAMES if name not in G1_23_JOINT_NAMES]
        return values[:, indices], {
            "source_dof": 29,
            "source_joint_order": list(G1_29_JOINT_NAMES),
            "runtime_joint_order": list(G1_23_JOINT_NAMES),
            "dropped_joints": dropped,
        }
    raise ValueError(
        f"unsupported G1 qpos DoF {values.shape[1]}; expected official 23 or 29"
    )


class QposClipAdapter(SourceAdapter):
    def __init__(self, motions_root: str = ".") -> None:
        self.motion_adapter = GmtMotionAdapter(motions_root)

    def convert(
        self,
        skill_spec: SkillSpec,
        role: Optional[SkillRole] = None,
    ) -> Skill:
        if not skill_spec.motion_file:
            raise ValueError(
                f"QposClipAdapter requires motion_file for offline source import: {skill_spec.name}"
            )
        motion = self.motion_adapter.load(skill_spec.motion_file)
        dof_pos, joint_mapping = canonical_g1_dof(motion.dof_pos)
        canonical_motion = GMTMotion(
            name=motion.name,
            path=motion.path,
            fps=motion.fps,
            root_pos=motion.root_pos,
            root_rot=motion.root_rot,
            dof_pos=dof_pos,
            local_body_pos=motion.local_body_pos,
            num_frames=motion.num_frames,
        )
        qpos = qpos_from_gmt_motion(canonical_motion)
        qvel = qvel_from_gmt_motion(canonical_motion)
        if role is None:
            role = role_for_skill(skill_spec.name)

        target_safe_state = role.target_safe_state
        recovery = SkillRecoveryMeta(
            enabled=role.recovery_tag in {"safe_reentry", "high_risk"},
            recommended_reentry_skill=skill_spec.name if role.recovery_tag == "safe_reentry" else None,
            notes=(
                f"target_safe_state={target_safe_state}"
                if target_safe_state is not None
                else ""
            ),
        )
        skill = Skill(
            name=skill_spec.library_entry or skill_spec.name,
            fps=float(motion.fps),
            dof=23,
            qpos=qpos,
            qvel=qvel,
            source=SkillSource(
                type="qpos_clip",
                original_asset=skill_spec.motion_file,
                adapter="QposClipAdapter",
                metadata={
                    "gmt_motion_path": motion.path,
                    "conversion_path": (
                        "g1_29_to_runtime_23"
                        if joint_mapping["source_dof"] == 29
                        else "native_g1_23"
                    ),
                    **joint_mapping,
                },
            ),
            role=role,
            boundaries=SkillBoundaries(
                default_start_frame=int(skill_spec.default_start_frame),
                default_end_frame=skill_spec.default_end_frame,
            ),
            local_body_pos=(
                np.asarray(motion.local_body_pos, dtype=np.float32)
                if motion.local_body_pos is not None
                else None
            ),
            features={
                "placeholder": np.zeros((motion.num_frames,), dtype=np.float32),
            },
            semantic_metadata={
                "description": skill_spec.description,
                "source_motion_file": skill_spec.motion_file,
                "source_matching_mode": skill_spec.matching_mode,
            },
            tracking=SkillTrackingMeta(
                primary_tracker="gmt_g1",
                recommended_tracker="gmt_g1",
                tracker_spec="configs/trackers/gmt_g1.yaml",
                playability={},
            ),
            recovery=recovery,
            tracker_audit={"gmt_g1": {"status": "not_run", "source": "qpos_clip_adapter"}},
        )
        return populate_skill_features(skill)


def role_for_skill(skill_name: str) -> SkillRole:
    skill_type, recovery_tag, target_safe_state = ROLE_ASSIGNMENTS.get(
        skill_name, ("locomotion", "normal", None)
    )
    return SkillRole(
        skill_type=skill_type,
        recovery_tag=recovery_tag,
        target_safe_state=target_safe_state,
    )


def load_qpos_source_specs(skills_yaml: str) -> Dict[str, SkillSpec]:
    """Read the Qpos adapter's source config, not the runtime action registry."""
    raw = yaml.safe_load(Path(skills_yaml).read_text(encoding="utf-8")) or {}
    specs: Dict[str, SkillSpec] = {}
    for action_id, value in (raw.get("skills") or {}).items():
        value = dict(value or {})
        end = value.get("default_end_frame")
        specs[str(action_id)] = SkillSpec(
            action_id=str(action_id),
            motion_file=str(value["motion_file"]),
            fps=float(value.get("fps", 30.0) or 30.0),
            description=str(value.get("description") or ""),
            default_start_frame=int(value.get("default_start_frame", 0) or 0),
            default_end_frame=int(end) if end is not None else None,
            matching_mode=value.get("matching_mode"),
        )
    return specs


def convert_qpos_source(skills_yaml: str, output_root: str, motions_root: str = ".") -> Dict[str, Skill]:
    from source_adapter.skill import save_skill

    specs = load_qpos_source_specs(skills_yaml)
    adapter = QposClipAdapter(motions_root=motions_root)
    converted = {}
    for skill_name in sorted(specs):
        spec = specs[skill_name]
        motion = adapter.convert(spec)
        motion.action_id = skill_name
        audit_path = Path(output_root) / str(motion.asset_id or skill_name) / "tracker_audit.json"
        if audit_path.exists():
            try:
                motion.tracker_audit = json.loads(
                    audit_path.read_text(encoding="utf-8") or "{}"
                )
            except Exception:
                pass
        save_skill(motion, output_root)
        converted[skill_name] = motion
    return converted


def convert_registry(skills_yaml: str, output_root: str, motions_root: str = ".") -> Dict[str, Skill]:
    """Backward-compatible alias for the offline qpos import helper."""
    return convert_qpos_source(skills_yaml, output_root, motions_root)
