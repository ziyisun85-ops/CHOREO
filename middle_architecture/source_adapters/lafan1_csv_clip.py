from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional

import numpy as np

from middle_architecture.feature_extraction import populate_skillmotion_features
from middle_architecture.gmt_motion_adapter import GMTMotion
from middle_architecture.skill_motion import (
    SkillMotion,
    SkillMotionBoundaries,
    SkillMotionRole,
    SkillMotionSource,
    SkillMotionTrackingMeta,
)
from middle_architecture.source_adapters.base import SourceAdapter
from middle_architecture.source_adapters.qpos_clip import qvel_from_gmt_motion
from task_plan.skill_registry import SkillSpec


LAFAN1_G1_JOINT_ORDER_29: List[str] = [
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
]

GMT_G1_JOINT_ORDER_23: List[str] = [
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
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
]

LAFAN1_G1_TO_GMT_23_INDICES: List[int] = [
    LAFAN1_G1_JOINT_ORDER_29.index(name) for name in GMT_G1_JOINT_ORDER_23
]

DROPPED_LAFAN1_G1_JOINTS: List[str] = [
    name for name in LAFAN1_G1_JOINT_ORDER_29 if name not in GMT_G1_JOINT_ORDER_23
]


def load_lafan1_g1_csv(path: Path) -> np.ndarray:
    raw = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if raw.ndim != 2 or raw.shape[1] != 36:
        raise ValueError(f"{path}: expected LAFAN1 G1 CSV shape (N, 36), got {raw.shape}")
    if raw.shape[0] == 0:
        raise ValueError(f"{path}: CSV contains no frames")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{path}: CSV contains non-finite values")
    return raw.astype(np.float32)


def skill_name_from_csv(path: Path, prefix: str = "lafan1_g1") -> str:
    stem = re.sub(r"[^0-9a-zA-Z]+", "_", path.stem).strip("_").lower()
    return f"{prefix}_{stem}"


def non_overlapping_frame_ranges(
    total_frames: int,
    window_frames: int,
    max_segments: Optional[int] = None,
) -> List[tuple]:
    if window_frames <= 0:
        raise ValueError("window_frames must be > 0")
    limit = int(total_frames) - int(total_frames) % int(window_frames)
    ranges = [
        (start, start + int(window_frames))
        for start in range(0, limit, int(window_frames))
    ]
    if max_segments is not None:
        ranges = ranges[: int(max_segments)]
    return ranges


def make_lafan1_skillmotion_from_rows(
    name: str,
    raw_rows: np.ndarray,
    original_asset: str,
    source_frame_start: int = 0,
    source_frame_end: Optional[int] = None,
    description: str = "",
    role: Optional[SkillMotionRole] = None,
    segment_source: str = "non_overlapping_lafan1_window",
) -> SkillMotion:
    raw = np.asarray(raw_rows, dtype=np.float32)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if raw.ndim != 2 or raw.shape[1] != 36:
        raise ValueError(f"{name}: expected LAFAN1 G1 rows shape (N, 36), got {raw.shape}")
    if raw.shape[0] == 0:
        raise ValueError(f"{name}: segment contains no frames")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{name}: segment contains non-finite values")

    root_pos = raw[:, 0:3].astype(np.float32)
    root_rot = raw[:, 3:7].astype(np.float32)
    quat_norm = np.clip(np.linalg.norm(root_rot, axis=1, keepdims=True), 1e-9, None)
    root_rot = (root_rot / quat_norm).astype(np.float32)
    dof_29 = raw[:, 7:].astype(np.float32)
    dof_pos = dof_29[:, LAFAN1_G1_TO_GMT_23_INDICES].astype(np.float32)
    qpos = np.concatenate([root_pos, root_rot, dof_pos], axis=1).astype(np.float32)
    gmt_motion = GMTMotion(
        name=name,
        path=str(original_asset),
        fps=30.0,
        root_pos=root_pos,
        root_rot=root_rot,
        dof_pos=dof_pos,
        local_body_pos=None,
        num_frames=int(raw.shape[0]),
    )
    qvel = qvel_from_gmt_motion(gmt_motion)
    source_frame_end = int(source_frame_end) if source_frame_end is not None else (
        int(source_frame_start) + int(raw.shape[0])
    )
    role = role or SkillMotionRole(skill_type="locomotion", recovery_tag="normal")
    motion = SkillMotion(
        name=name,
        fps=30.0,
        dof=23,
        qpos=qpos,
        qvel=qvel,
        source=SkillMotionSource(
            type="qpos_clip",
            original_asset=str(original_asset),
            adapter="Lafan1CsvClipAdapter",
            metadata={
                "source_dataset": "lvhaidong/LAFAN1_Retargeting_Dataset",
                "source_url": "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset",
                "raw_skeleton": "lafan1_retargeted_unitree_g1_29dof",
                "csv_shape": [int(raw.shape[0]), int(raw.shape[1])],
                "csv_fps": 30.0,
                "csv_joint_order": LAFAN1_G1_JOINT_ORDER_29,
                "gmt_joint_order": GMT_G1_JOINT_ORDER_23,
                "dropped_joints": DROPPED_LAFAN1_G1_JOINTS,
                "segment_source": segment_source,
                "source_frame_start": int(source_frame_start),
                "source_frame_end": source_frame_end,
                "source_window_frames": int(source_frame_end) - int(source_frame_start),
                "license_note": "Dataset card states LAFAN1 source is CC BY-NC-ND 4.0; review before redistribution.",
            },
        ),
        role=role,
        boundaries=SkillMotionBoundaries(
            default_start_frame=0,
            default_end_frame=None,
        ),
        local_body_pos=None,
        features={"placeholder": np.zeros((raw.shape[0],), dtype=np.float32)},
        semantic_metadata={
            "description": description,
            "source_motion_file": original_asset,
            "source_format": "lafan1_g1_csv_36",
            "conversion_scope": "drop_wrist_dofs_to_gmt_g1_23",
        },
        tracking=SkillMotionTrackingMeta(
            primary_tracker="gmt_g1",
            recommended_tracker="gmt_g1",
            tracker_spec="configs/trackers/gmt_g1.yaml",
            playability={},
        ),
        tracker_audit={"gmt_g1": {"status": "not_run", "source": "lafan1_csv_adapter"}},
    )
    return populate_skillmotion_features(motion)


class Lafan1CsvClipAdapter(SourceAdapter):
    def __init__(self, motions_root: str = ".") -> None:
        self.motions_root = Path(motions_root)

    def _resolve(self, motion_file: str) -> Path:
        path = Path(motion_file)
        if path.exists():
            return path
        if not path.is_absolute():
            path = self.motions_root / motion_file
        if not path.exists():
            raise FileNotFoundError(f"LAFAN1 CSV not found: {motion_file}")
        return path

    def convert(
        self,
        skill_spec: SkillSpec,
        role: Optional[SkillMotionRole] = None,
    ) -> SkillMotion:
        if not skill_spec.motion_file:
            raise ValueError(
                f"Lafan1CsvClipAdapter requires motion_file for {skill_spec.name}"
            )
        csv_path = self._resolve(skill_spec.motion_file)
        raw = load_lafan1_g1_csv(csv_path)
        motion = make_lafan1_skillmotion_from_rows(
            name=skill_spec.library_entry or skill_spec.name,
            raw_rows=raw,
            original_asset=str(skill_spec.motion_file),
            source_frame_start=0,
            source_frame_end=int(raw.shape[0]),
            description=skill_spec.description,
            role=role,
            segment_source="full_lafan1_csv",
        )
        motion.boundaries.default_start_frame = int(skill_spec.default_start_frame)
        motion.boundaries.default_end_frame = skill_spec.default_end_frame
        return motion


def convert_lafan1_csv_files(
    csv_files: Iterable[Path],
    output_root: str,
    motions_root: str = ".",
    prefix: str = "lafan1_g1",
) -> Dict[str, SkillMotion]:
    from middle_architecture.skill_motion import save_skillmotion

    adapter = Lafan1CsvClipAdapter(motions_root=motions_root)
    converted: Dict[str, SkillMotion] = {}
    for csv_path in sorted(Path(p) for p in csv_files):
        name = skill_name_from_csv(csv_path, prefix=prefix)
        spec = SkillSpec(
            name=name,
            library_entry=name,
            motion_file=str(csv_path),
            default_start_frame=0,
            default_end_frame=None,
            fps=30.0,
            description=f"LAFAN1 retargeted Unitree G1 CSV clip {csv_path.stem}.",
        )
        motion = adapter.convert(spec)
        save_skillmotion(motion, output_root)
        converted[name] = motion
    return converted
