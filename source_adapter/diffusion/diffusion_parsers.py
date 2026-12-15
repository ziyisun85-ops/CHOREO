"""Parsers from raw diffusion output files into canonical motion objects."""
from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any, Dict, Optional

import numpy as np

from source_adapter.diffusion.diffusion_formats import (
    CanonicalHumanMotion,
    CanonicalMotion,
    CanonicalRobotMotion,
    DiffusionMotionDetection,
    HUMANML3D_22_NAMES,
)


def _scalar(value: Any, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        if value.size == 1:
            return value.reshape(-1)[0].item()
        if value.dtype.kind in {"U", "S", "O"}:
            return value.reshape(-1)[0].item()
    return value


def _load_payload(path: str | Path) -> Any:
    src = Path(path)
    suffix = src.suffix.lower()
    if suffix in {".npy", ".npz"}:
        obj = np.load(str(src), allow_pickle=True)
        if isinstance(obj, np.ndarray) and obj.dtype == object and obj.shape == ():
            return obj.item()
        if isinstance(obj, np.lib.npyio.NpzFile):
            return {key: obj[key] for key in obj.files}
        return obj
    if suffix == ".json":
        return json.loads(src.read_text(encoding="utf-8"))
    if suffix == ".pkl":
        with src.open("rb") as f:
            return pickle.load(f)
    raise ValueError(f"unsupported diffusion motion extension for parsing: {suffix}")


def _config_fps(config: Any, fallback: float = 20.0) -> float:
    if config is None:
        return fallback
    return float(getattr(config, "fps", fallback) or fallback)


def _config_model(config: Any) -> str:
    return str(getattr(config, "model_name", "") or "")


def _config_prompt(config: Any) -> Optional[str]:
    prompt = getattr(config, "prompt", None)
    return str(prompt) if prompt is not None else None


class DiffusionMotionParser:
    """Base parser interface."""

    def parse(
        self,
        path: str,
        detection: Optional[DiffusionMotionDetection] = None,
        config: Any = None,
    ) -> CanonicalMotion:
        raise NotImplementedError


class MDMHumanML3DParser(DiffusionMotionParser):
    """Parse MDM results.npy dictionaries with 'motion' layout.

    Expected MDM layout is (samples, joints, xyz, frames). The parser selects
    the first sample and returns canonical (frames, joints, xyz).
    """

    def parse(
        self,
        path: str,
        detection: Optional[DiffusionMotionDetection] = None,
        config: Any = None,
    ) -> CanonicalHumanMotion:
        payload = _load_payload(path)
        if not isinstance(payload, dict) or "motion" not in payload:
            raise ValueError(f"{path}: MDM parser requires a dict with key 'motion'")
        motion = np.asarray(payload["motion"], dtype=np.float32)
        if motion.ndim == 4:
            motion = motion[0]
            motion = np.transpose(motion, (2, 0, 1))
        elif motion.ndim != 3:
            raise ValueError(f"{path}: unexpected MDM motion shape {motion.shape}")
        if motion.ndim != 3 or motion.shape[1] < 22 or motion.shape[2] != 3:
            raise ValueError(
                f"{path}: MDM/HumanML3D motion must be (frames, >=22, 3), got {motion.shape}"
            )
        texts = payload.get("text")
        prompt = _config_prompt(config)
        if isinstance(texts, (list, tuple)) and texts:
            prompt = str(texts[0])
        fps = float(payload.get("fps", _config_fps(config, 20.0)))
        metadata: Dict[str, Any] = {
            "raw_output_format": "mdm_results_npy",
            "raw_shape": list(np.asarray(payload["motion"]).shape),
        }
        if detection is not None:
            metadata["detected_type"] = detection.detected_type.value
            metadata["detection_confidence"] = float(detection.confidence)
            metadata["conversion_path"] = detection.required_conversion_path
        return CanonicalHumanMotion(
            motion_type="human_joints",
            fps=fps,
            num_frames=int(motion.shape[0]),
            source_path=str(path),
            source_model=_config_model(config) or "mdm",
            prompt=prompt,
            metadata=metadata,
            joint_positions=motion.astype(np.float32),
            joint_names=list(HUMANML3D_22_NAMES[: motion.shape[1]]),
            root_trajectory=motion[:, 0, :].copy(),
            skeleton_type="humanml3d_22",
        )


class HumanML3DPositionParser(DiffusionMotionParser):
    """Parse a plain (frames, joints, xyz) human joint-position array."""

    def parse(
        self,
        path: str,
        detection: Optional[DiffusionMotionDetection] = None,
        config: Any = None,
    ) -> CanonicalHumanMotion:
        payload = _load_payload(path)
        if isinstance(payload, dict):
            if "joints" in payload:
                payload = payload["joints"]
            elif "joint_positions" in payload:
                payload = payload["joint_positions"]
        joints = np.asarray(payload, dtype=np.float32)
        if joints.ndim != 3 or joints.shape[1] < 22 or joints.shape[2] != 3:
            raise ValueError(
                f"{path}: human joint positions must be (frames, >=22, 3), got {joints.shape}"
            )
        metadata: Dict[str, Any] = {"raw_output_format": "joint_positions_array"}
        if detection is not None:
            metadata["detected_type"] = detection.detected_type.value
            metadata["detection_confidence"] = float(detection.confidence)
            metadata["conversion_path"] = detection.required_conversion_path
        return CanonicalHumanMotion(
            motion_type="human_joints",
            fps=_config_fps(config, 20.0),
            num_frames=int(joints.shape[0]),
            source_path=str(path),
            source_model=_config_model(config),
            prompt=_config_prompt(config),
            metadata=metadata,
            joint_positions=joints.astype(np.float32),
            joint_names=list(HUMANML3D_22_NAMES[: joints.shape[1]]),
            root_trajectory=joints[:, 0, :].copy(),
            skeleton_type=str(getattr(config, "skeleton", "humanml3d_22") or "humanml3d_22"),
        )


class RobotQposParser(DiffusionMotionParser):
    """Parse robot qpos diffusion output.

    Supported payloads:
    - .npz/.pkl/.json mapping with qpos and optional qvel/fps/robot/joint_order
    - plain .npy qpos array when config provides robot and joint_order metadata
    """

    def parse(
        self,
        path: str,
        detection: Optional[DiffusionMotionDetection] = None,
        config: Any = None,
    ) -> CanonicalRobotMotion:
        payload = _load_payload(path)
        metadata: Dict[str, Any] = {}
        qvel = None
        timestamps = None
        robot = getattr(config, "target_robot", None) or "g1"
        joint_order = getattr(config, "joint_order", None) or "gmt_g1_23"
        fps = _config_fps(config, 50.0)
        prompt = _config_prompt(config)
        if isinstance(payload, dict):
            if "qpos" not in payload:
                raise ValueError(f"{path}: robot qpos parser requires key 'qpos'")
            qpos = np.asarray(payload["qpos"], dtype=np.float32)
            qvel = (
                np.asarray(payload["qvel"], dtype=np.float32)
                if "qvel" in payload and payload["qvel"] is not None
                else None
            )
            if "timestamps" in payload and payload["timestamps"] is not None:
                timestamps = np.asarray(payload["timestamps"], dtype=np.float32)
            fps = float(_scalar(payload.get("fps"), fps))
            robot = str(_scalar(payload.get("robot"), robot))
            joint_order = str(_scalar(payload.get("joint_order"), joint_order))
            prompt = str(_scalar(payload.get("prompt"), prompt)) if payload.get("prompt") is not None else prompt
            metadata = {
                key: _scalar(value)
                for key, value in payload.items()
                if key not in {"qpos", "qvel", "timestamps"}
                and np.asarray(value).size <= 4
            }
        else:
            qpos = np.asarray(payload, dtype=np.float32)
        if qpos.ndim != 2:
            raise ValueError(f"{path}: qpos must be 2-D, got {qpos.shape}")
        if detection is not None:
            metadata["detected_type"] = detection.detected_type.value
            metadata["detection_confidence"] = float(detection.confidence)
            metadata["conversion_path"] = detection.required_conversion_path
        return CanonicalRobotMotion(
            motion_type="robot_qpos",
            fps=fps,
            num_frames=int(qpos.shape[0]),
            source_path=str(path),
            source_model=_config_model(config),
            prompt=prompt,
            metadata=metadata,
            robot=robot,
            qpos=qpos.astype(np.float32),
            qvel=qvel.astype(np.float32) if qvel is not None else None,
            timestamps=timestamps.astype(np.float32) if timestamps is not None else None,
            joint_order=joint_order,
            root_pos=qpos[:, 0:3].astype(np.float32) if qpos.shape[1] >= 3 else None,
            root_quat=qpos[:, 3:7].astype(np.float32) if qpos.shape[1] >= 7 else None,
            joint_pos=qpos[:, 7:].astype(np.float32) if qpos.shape[1] > 7 else None,
            joint_vel=qvel[:, 6:].astype(np.float32) if qvel is not None and qvel.shape[1] > 6 else None,
            root_quat_order="xyzw",
            qvel_source="provided" if qvel is not None else "missing",
        )


class GenericMotionFileParser(DiffusionMotionParser):
    """Parser used for blocked/unknown files."""

    def parse(
        self,
        path: str,
        detection: Optional[DiffusionMotionDetection] = None,
        config: Any = None,
    ) -> CanonicalMotion:
        reason = (
            detection.required_conversion_path
            if detection is not None
            else "blocked_unknown_format"
        )
        raise ValueError(f"{path}: no supported parser/conversion path ({reason})")


PARSER_REGISTRY = {
    "MDMHumanML3DParser": MDMHumanML3DParser,
    "HumanML3DPositionParser": HumanML3DPositionParser,
    "RobotQposParser": RobotQposParser,
    "GenericMotionFileParser": GenericMotionFileParser,
}


def parse_diffusion_motion(
    path: str,
    detection: DiffusionMotionDetection,
    config: Any = None,
) -> CanonicalMotion:
    parser_cls = PARSER_REGISTRY.get(detection.required_parser)
    if parser_cls is None:
        raise ValueError(f"unsupported diffusion parser: {detection.required_parser}")
    return parser_cls().parse(path, detection=detection, config=config)
