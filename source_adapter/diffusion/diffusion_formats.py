"""Diffusion motion format detection and canonical intermediate objects.

This module intentionally stops before robot execution. It detects what a raw
diffusion output appears to contain, records confidence and missing fields, and
represents parsed motion in canonical human/robot forms that later converters
can consume.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional

import numpy as np


class DiffusionRetargetingNotImplemented(NotImplementedError):
    """Raised when a requested diffusion retarget path is intentionally absent."""


class DiffusionMotionType(str, Enum):
    HUMAN_JOINTS = "human_joints"
    SMPL_OR_BODY_PARAMS = "smpl_or_body_params"
    ROBOT_QPOS = "robot_qpos"
    ROBOT_JOINT_TARGETS = "robot_joint_targets"
    ROBOT_ACTIONS_OR_COMMANDS = "robot_actions_or_commands"
    UNKNOWN = "unknown"


@dataclass
class DiffusionMotionDetection:
    detected_type: DiffusionMotionType
    confidence: float
    required_parser: str
    required_conversion_path: str
    missing_fields: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_status_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["detected_type"] = self.detected_type.value
        return out


@dataclass
class CanonicalMotion:
    motion_type: str
    fps: float
    num_frames: int
    source_path: str
    source_model: str = ""
    prompt: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CanonicalHumanMotion(CanonicalMotion):
    joint_positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 3), dtype=np.float32))
    joint_names: List[str] = field(default_factory=list)
    root_trajectory: Optional[np.ndarray] = None
    skeleton_type: str = "unknown"


@dataclass
class CanonicalRobotMotion(CanonicalMotion):
    robot: str = "g1"
    qpos: Optional[np.ndarray] = None
    qvel: Optional[np.ndarray] = None
    timestamps: Optional[np.ndarray] = None
    joint_order: str = "gmt_g1_23"
    root_pos: Optional[np.ndarray] = None
    root_quat: Optional[np.ndarray] = None
    joint_pos: Optional[np.ndarray] = None
    joint_vel: Optional[np.ndarray] = None
    root_quat_order: str = "xyzw"
    qvel_source: str = "provided"


@dataclass
class DiffusionConversionStatus:
    status: str
    detected_type: str = "unknown"
    confidence: float = 0.0
    parser: Optional[str] = None
    conversion_path: Optional[str] = None
    retarget_profile: Optional[str] = None
    output_skill: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    reason: Optional[str] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


HUMANML3D_22_NAMES = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine",
    "left_knee",
    "right_knee",
    "spine1",
    "left_ankle",
    "right_ankle",
    "chest",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
]


def _coerce_np_scalar(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        if value.size == 1:
            return value.reshape(-1)[0].item()
    return value


def _load_lightweight(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix in {".npy", ".npz"}:
        obj = np.load(str(path), allow_pickle=True)
        if isinstance(obj, np.ndarray) and obj.dtype == object and obj.shape == ():
            return obj.item()
        if isinstance(obj, np.lib.npyio.NpzFile):
            return {key: obj[key] for key in obj.files}
        return obj
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix == ".pkl":
        with path.open("rb") as f:
            return pickle.load(f)
    if suffix == ".csv":
        return np.loadtxt(str(path), delimiter=",", skiprows=1)
    raise ValueError(f"unsupported extension: {suffix}")


class DiffusionMotionFormatDetector:
    """Heuristic detector for raw diffusion motion outputs.

    The detector errs on the side of blocking. It only returns a convertible
    type when shape and metadata are strong enough for a known parser.
    """

    def detect(self, path: str, metadata: Optional[Dict[str, Any]] = None) -> DiffusionMotionDetection:
        src = Path(path)
        if not src.exists():
            return DiffusionMotionDetection(
                detected_type=DiffusionMotionType.UNKNOWN,
                confidence=0.0,
                required_parser="GenericMotionFileParser",
                required_conversion_path="blocked_missing_required_fields",
                missing_fields=["source_path"],
                warnings=[f"motion file does not exist: {src}"],
            )

        try:
            obj = _load_lightweight(src)
        except Exception as exc:
            return DiffusionMotionDetection(
                detected_type=DiffusionMotionType.UNKNOWN,
                confidence=0.0,
                required_parser="GenericMotionFileParser",
                required_conversion_path="blocked_unknown_format",
                missing_fields=["loadable_motion_payload"],
                warnings=[str(exc)],
                metadata={"extension": src.suffix.lower()},
            )

        meta = dict(metadata or {})
        if isinstance(obj, dict):
            return self._detect_mapping(obj, src, meta)
        if isinstance(obj, np.ndarray):
            return self._detect_array(obj, src, meta)
        return DiffusionMotionDetection(
            detected_type=DiffusionMotionType.UNKNOWN,
            confidence=0.0,
            required_parser="GenericMotionFileParser",
            required_conversion_path="blocked_unknown_format",
            missing_fields=["recognized_motion_keys_or_shape"],
            metadata={"python_type": type(obj).__name__, "extension": src.suffix.lower()},
        )

    def _detect_mapping(
        self, obj: Dict[str, Any], src: Path, metadata: Dict[str, Any]
    ) -> DiffusionMotionDetection:
        keys = set(obj.keys())
        if "motion" in keys:
            motion = np.asarray(obj["motion"])
            if motion.ndim == 4 and motion.shape[1] >= 22 and motion.shape[2] == 3:
                return DiffusionMotionDetection(
                    detected_type=DiffusionMotionType.HUMAN_JOINTS,
                    confidence=0.94,
                    required_parser="MDMHumanML3DParser",
                    required_conversion_path="human_to_g1_retarget",
                    metadata={
                        "extension": src.suffix.lower(),
                        "shape": list(motion.shape),
                        "skeleton_type": "humanml3d_22",
                    },
                )
        smpl_keys = {"poses", "pose", "trans", "transl", "betas", "body_pose", "global_orient"}
        if keys & smpl_keys:
            missing = []
            if not (keys & {"trans", "transl"}):
                missing.append("root_translation")
            if "betas" not in keys:
                missing.append("body_shape_or_model_assets")
            return DiffusionMotionDetection(
                detected_type=DiffusionMotionType.SMPL_OR_BODY_PARAMS,
                confidence=0.72,
                required_parser="GenericMotionFileParser",
                required_conversion_path="blocked_retarget_not_implemented",
                missing_fields=missing or ["body_model_to_joint_extractor"],
                warnings=["SMPL/body parameter conversion requires body model assets and full-body retargeting."],
                metadata={"extension": src.suffix.lower(), "keys": sorted(keys)},
            )
        if "qpos" in keys:
            qpos = np.asarray(obj["qpos"])
            missing = []
            robot = _coerce_np_scalar(obj.get("robot", metadata.get("robot", "")))
            joint_order = _coerce_np_scalar(obj.get("joint_order", metadata.get("joint_order", "")))
            if qpos.ndim != 2:
                missing.append("qpos_2d")
            if qpos.ndim == 2 and qpos.shape[1] != 30:
                missing.append("g1_qpos_width_30")
            if not robot:
                missing.append("robot")
            if not joint_order:
                missing.append("joint_order")
            confidence = 0.93 if not missing else 0.58
            return DiffusionMotionDetection(
                detected_type=(
                    DiffusionMotionType.ROBOT_QPOS
                    if not missing
                    else DiffusionMotionType.ROBOT_JOINT_TARGETS
                ),
                confidence=confidence,
                required_parser="RobotQposParser",
                required_conversion_path=(
                    "robot_qpos_normalize"
                    if not missing
                    else "blocked_missing_required_fields"
                ),
                missing_fields=missing,
                warnings=[] if not missing else ["robot qpos metadata is incomplete"],
                metadata={
                    "extension": src.suffix.lower(),
                    "shape": list(qpos.shape),
                    "robot": str(robot) if robot else "",
                    "joint_order": str(joint_order) if joint_order else "",
                },
            )
        if {"actions", "commands", "action", "velocity_commands"} & keys:
            return DiffusionMotionDetection(
                detected_type=DiffusionMotionType.ROBOT_ACTIONS_OR_COMMANDS,
                confidence=0.68,
                required_parser="GenericMotionFileParser",
                required_conversion_path="blocked_missing_required_fields",
                missing_fields=["rollout_or_qpos_reconstruction"],
                warnings=["action/command trajectories are not directly executable without rollout reconstruction"],
                metadata={"extension": src.suffix.lower(), "keys": sorted(keys)},
            )
        return DiffusionMotionDetection(
            detected_type=DiffusionMotionType.UNKNOWN,
            confidence=0.0,
            required_parser="GenericMotionFileParser",
            required_conversion_path="blocked_unknown_format",
            missing_fields=["recognized_motion_keys"],
            metadata={"extension": src.suffix.lower(), "keys": sorted(keys)},
        )

    def _detect_array(
        self, arr: np.ndarray, src: Path, metadata: Dict[str, Any]
    ) -> DiffusionMotionDetection:
        if arr.ndim == 3 and arr.shape[1] >= 22 and arr.shape[2] == 3:
            return DiffusionMotionDetection(
                detected_type=DiffusionMotionType.HUMAN_JOINTS,
                confidence=0.88,
                required_parser="HumanML3DPositionParser",
                required_conversion_path="human_to_g1_retarget",
                metadata={
                    "extension": src.suffix.lower(),
                    "shape": list(arr.shape),
                    "skeleton_type": "humanml3d_22",
                },
            )
        if arr.ndim == 2 and arr.shape[1] == 30:
            missing = []
            if not metadata.get("robot"):
                missing.append("robot")
            if not metadata.get("joint_order"):
                missing.append("joint_order")
            return DiffusionMotionDetection(
                detected_type=DiffusionMotionType.ROBOT_QPOS if not missing else DiffusionMotionType.UNKNOWN,
                confidence=0.86 if not missing else 0.49,
                required_parser="RobotQposParser" if not missing else "GenericMotionFileParser",
                required_conversion_path="robot_qpos_normalize" if not missing else "blocked_missing_required_fields",
                missing_fields=missing,
                warnings=[] if not missing else ["plain qpos array needs robot and joint_order metadata"],
                metadata={"extension": src.suffix.lower(), "shape": list(arr.shape)},
            )
        return DiffusionMotionDetection(
            detected_type=DiffusionMotionType.UNKNOWN,
            confidence=0.0,
            required_parser="GenericMotionFileParser",
            required_conversion_path="blocked_unknown_format",
            missing_fields=["recognized_array_shape"],
            metadata={"extension": src.suffix.lower(), "shape": list(arr.shape)},
        )
