"""Standalone admission pipeline for native G1 qpos clips."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np
import yaml

from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
from execution_runtime.monitor import ExecutionMonitor
from source_adapter.feature_extraction import populate_skill_features
from source_adapter.motion_profile import populate_motion_profile
from execution_runtime.robot_state import ReferenceFrames
from source_adapter.skill import (
    SCHEMA_VERSION_V2,
    Skill,
    load_skill,
    save_skill,
)
from source_adapter.diffusion.diffusion_formats import (
    CanonicalRobotMotion,
    DiffusionMotionType,
)
from source_adapter.diffusion.diffusion_parsers import RobotQposParser
from source_adapter.qpos.robot_motion_normalizer import (
    RobotMotionNormalizer,
    RobotMotionNormalizerConfig,
)
from source_adapter.diffusion.diffusion_formats import DiffusionMotionFormatDetector
from source_adapter.diffusion.humanml3d_retarget import (
    G1_DOF_INDICES,
    load_joint_limits,
)


G1_QPOS_WIDTH = 30
G1_QVEL_WIDTH = 29
G1_JOINT_ORDER = "gmt_g1_23"
G1_QPOS_LAYOUT = "root_translation(3) + root_quaternion_xyzw(4) + dof_positions_gmt_g1_23(23)"


class AdmissionStatus(str, Enum):
    CONVERTED = "converted"
    REPRESENTATION_VALID = "representation_valid"
    RUNTIME_VALID = "runtime_valid"
    SEMANTIC_PENDING = "semantic_pending"
    SEMANTIC_VERIFIED = "semantic_verified"
    REGISTRY_ADMITTED = "registry_admitted"
    QUARANTINED = "quarantined"


@dataclass
class StatusHistoryEntry:
    status: str
    changed_at: str
    reason: Optional[str] = None


@dataclass
class G1QposAdmissionReport:
    asset_id: str
    source_path: str
    source_hash: str
    input_format: str
    qpos_layout: str
    qpos_dim: int
    qvel_dim: int
    fps: float
    duration_s: float
    conversion_warnings: List[str]
    validation_metrics: Dict[str, Any]
    video_path: Optional[str]
    current_status: AdmissionStatus
    status_history: List[StatusHistoryEntry] = field(default_factory=list)
    failure_reason: Optional[str] = None
    quarantine_reason: Optional[str] = None
    conversion_metadata: Dict[str, Any] = field(default_factory=dict)
    motion_profile: Dict[str, Any] = field(default_factory=dict)
    auto_planner_gate: Dict[str, Any] = field(default_factory=dict)
    report_path: Optional[str] = None
    pending_skill_path: Optional[str] = None

    def append_status(self, status: AdmissionStatus, reason: Optional[str] = None) -> None:
        self.current_status = status
        self.status_history.append(
            StatusHistoryEntry(
                status=status.value,
                changed_at=_utcnow(),
                reason=reason,
            )
        )

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["current_status"] = self.current_status.value
        return raw

    def write(self, report_root: str | Path) -> Path:
        target_dir = Path(report_root) / self.asset_id
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / "admission_report.json"
        self.report_path = str(target)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


@dataclass
class G1QposAdmissionConfig:
    output_dir: str | Path
    pending_root: str | Path = "assets/actions/candidates/generated/pending"
    runtime_config_path: str | Path = "configs/harness.yaml"
    robot: str = "g1"
    joint_order: str = G1_JOINT_ORDER
    qpos_width: int = G1_QPOS_WIDTH
    qvel_width: int = G1_QVEL_WIDTH
    max_root_step_m: float = 1.0
    max_root_turn_step_rad: float = 2.5


def _utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(value: str) -> str:
    lowered = str(value).strip().lower()
    keep = [ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in lowered]
    out = "".join(keep).strip("_")
    while "__" in out:
        out = out.replace("__", "_")
    return out or "g1_qpos_asset"


def _load_yaml(path: str | Path) -> Dict[str, Any]:
    target = Path(path)
    if not target.exists():
        return {}
    return yaml.safe_load(target.read_text(encoding="utf-8")) or {}


def _resolve_timestamps_arg(timestamps: Any) -> Optional[np.ndarray]:
    if timestamps is None:
        return None
    if isinstance(timestamps, np.ndarray):
        return timestamps.astype(np.float32)
    if isinstance(timestamps, (list, tuple)):
        return np.asarray(timestamps, dtype=np.float32)
    raw = str(timestamps).strip()
    if not raw:
        return None
    path = Path(raw)
    if path.exists():
        if path.suffix.lower() == ".npy":
            return np.load(path).astype(np.float32)
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            return np.asarray(payload, dtype=np.float32)
        values = [float(item) for item in path.read_text(encoding="utf-8").replace("\n", ",").split(",") if item.strip()]
        return np.asarray(values, dtype=np.float32)
    return np.asarray([float(item) for item in raw.split(",") if item.strip()], dtype=np.float32)


def _quat_angle_between_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-9, None)
    b = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-9, None)
    dot = np.clip(np.abs(np.sum(a * b, axis=1)), 0.0, 1.0)
    return (2.0 * np.arccos(dot)).astype(np.float32)


def _count_joint_limit_violations(dof_pos: np.ndarray, robot_xml_path: str = "assets/robots/g1/g1.xml") -> int:
    limits = load_joint_limits(robot_xml_path, list(G1_DOF_INDICES.keys()))
    total = 0
    for joint_name, dof_idx in G1_DOF_INDICES.items():
        lo, hi = limits[joint_name]
        values = np.asarray(dof_pos[:, dof_idx], dtype=np.float32)
        total += int(np.sum(values < lo - 1e-5))
        total += int(np.sum(values > hi + 1e-5))
    return total


def _normalize_timing(
    canonical: CanonicalRobotMotion,
    fps_override: Optional[float],
    timestamps_override: Optional[np.ndarray],
    warnings: List[str],
) -> CanonicalRobotMotion:
    timestamps = (
        np.asarray(timestamps_override, dtype=np.float32)
        if timestamps_override is not None
        else (
            np.asarray(canonical.timestamps, dtype=np.float32)
            if canonical.timestamps is not None
            else None
        )
    )
    if timestamps is not None:
        if timestamps.ndim != 1 or timestamps.shape[0] != canonical.num_frames:
            raise ValueError(
                f"timestamps must have shape ({canonical.num_frames},), got {timestamps.shape}"
            )
        if not np.all(np.isfinite(timestamps)):
            raise ValueError("timestamps contain NaN or inf")
        diffs = np.diff(timestamps)
        if np.any(diffs <= 0.0):
            raise ValueError("timestamps must be strictly monotonic increasing")
        if not np.allclose(diffs, diffs[0], atol=1e-4, rtol=1e-3):
            warnings.append("timestamps are not uniformly spaced; fps derived from median dt")
        fps = float(fps_override) if fps_override is not None else float(1.0 / np.median(diffs))
    else:
        fps = float(fps_override) if fps_override is not None else float(canonical.fps)
        if fps <= 0.0:
            raise ValueError("fps must be provided when timestamps are absent")
        timestamps = (np.arange(canonical.num_frames, dtype=np.float32) / fps).astype(np.float32)
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    canonical.fps = float(fps)
    canonical.timestamps = timestamps.astype(np.float32)
    return canonical


def _validate_canonical_admission(
    canonical: CanonicalRobotMotion,
    config: G1QposAdmissionConfig,
    warnings: List[str],
) -> None:
    qpos = np.asarray(canonical.qpos, dtype=np.float32)
    if qpos.ndim != 2 or qpos.shape[1] != config.qpos_width:
        raise ValueError(f"qpos must have shape (N, {config.qpos_width}), got {qpos.shape}")
    if qpos.shape[0] < 2:
        raise ValueError("qpos must contain at least two frames")
    if canonical.qvel is not None:
        qvel = np.asarray(canonical.qvel, dtype=np.float32)
        if qvel.ndim != 2 or qvel.shape != (qpos.shape[0], config.qvel_width):
            raise ValueError(
                f"qvel must have shape ({qpos.shape[0]}, {config.qvel_width}), got {qvel.shape}"
            )
        if not np.all(np.isfinite(qvel)):
            raise ValueError("qvel contains NaN or inf")
    if not np.all(np.isfinite(qpos)):
        raise ValueError("qpos contains NaN or inf")
    quat = qpos[:, 3:7]
    quat_norm = np.linalg.norm(quat, axis=1)
    if float(np.min(quat_norm)) < 1e-5:
        raise ValueError("root quaternion has near-zero norm")
    if not np.allclose(quat_norm, 1.0, atol=1e-3, rtol=1e-3):
        warnings.append("root quaternion was not unit-normalized; normalizer will renormalize it")
    root_step = np.linalg.norm(np.diff(qpos[:, 0:3], axis=0), axis=1)
    if root_step.size and float(np.max(root_step)) > config.max_root_step_m:
        raise ValueError(
            f"root discontinuity exceeds {config.max_root_step_m:.3f} m per frame"
        )
    root_turn = _quat_angle_between_xyzw(quat[:-1], quat[1:])
    # ponytail: this is a blunt discontinuity guard for obviously broken clips;
    # tighten or make velocity-based only if real native assets trip it.
    if root_turn.size and float(np.max(root_turn)) > config.max_root_turn_step_rad:
        raise ValueError(
            f"root orientation discontinuity exceeds {config.max_root_turn_step_rad:.3f} rad per frame"
        )


def _build_source_metadata(
    input_path: Path,
    source_hash: str,
    canonical: CanonicalRobotMotion,
    warnings: List[str],
) -> Dict[str, Any]:
    timestamps = canonical.timestamps if canonical.timestamps is not None else np.zeros((0,), dtype=np.float32)
    metadata = {
        "source_hash": source_hash,
        "input_format": input_path.suffix.lower().lstrip("."),
        "detected_layout": G1_QPOS_LAYOUT,
        "joint_order": canonical.joint_order,
        "qvel_source": canonical.qvel_source,
        "fps": float(canonical.fps),
        "timestamp_start": float(timestamps[0]) if timestamps.size else 0.0,
        "timestamp_end": float(timestamps[-1]) if timestamps.size else 0.0,
        "conversion_warnings": list(warnings),
        "coordinate_assumptions": "root position meters, root quaternion xyzw, dof radians, gmt_g1_23 order",
    }
    if canonical.metadata:
        metadata["source_metadata"] = {
            key: value for key, value in dict(canonical.metadata).items()
        }
    return metadata


def _default_runner_factory(runtime_config_path: str | Path) -> Callable[[bool], GMTTrackingRunner]:
    runtime_config = _load_yaml(runtime_config_path)
    gmt = runtime_config.get("gmt") or {}
    if not gmt:
        raise ValueError(f"{runtime_config_path}: missing gmt configuration")

    def factory(render: bool) -> GMTTrackingRunner:
        return GMTTrackingRunner(
            gmt_root=gmt["root"],
            robot=gmt.get("robot", "g1"),
            device=gmt.get("device", "auto"),
            model_path=gmt.get("model_path"),
            policy_path=gmt.get("policy_path"),
            fall_config=runtime_config.get("fall_detection"),
            render=True if render else None,
        )

    return factory


def _apply_fall_config_overrides(runner, motion, overrides, warnings) -> None:
    """Contract-scoped runtime fall-floor relaxation for floor-contact/unknown clips.

    Mirrors the admission normalizer relaxation: motions that legitimately start
    below the default 0.20 m upright fall floor (lying, crouching, floor-contact)
    are otherwise declared "fallen" on frame 0, which measures nothing. Only relaxes
    the floor *downward* and never above the reference's own min height, so upright
    motions and genuine mid-rollout collapses are unaffected. No overrides => no-op.
    """
    if not overrides:
        return
    fall = getattr(runner, "fall_config", None)
    if fall is None:
        return
    if "min_root_height" in overrides:
        floor = float(overrides["min_root_height"])
    elif overrides.get("floor_from_reference"):
        margin = float(overrides.get("floor_margin", 0.05))
        ref_min = float(np.min(np.asarray(motion.root_pos)[:, 2]))
        floor = max(0.0, ref_min - margin)
    else:
        return
    if floor < float(fall.min_root_height):
        warnings.append(
            f"fall_config.min_root_height relaxed {float(fall.min_root_height):.3f} -> {floor:.3f} (contract-scoped)"
        )
        fall.min_root_height = floor


def _build_runtime_metrics(
    track_result: Any,
    reference_frames: ReferenceFrames,
    motion: Skill,
    runtime_config: Dict[str, Any],
    final_state: Any = None,
) -> Dict[str, Any]:
    metrics = getattr(track_result, "metrics", None)
    diagnostics = getattr(track_result, "diagnostics", None) or {}
    step_trace = list(diagnostics.get("step_trace") or [])
    monitor = ExecutionMonitor(runtime_config.get("execution_monitor") or {})
    events = monitor.analyze(
        segment=SimpleNamespace(segment_id=motion.name, metadata={}),
        track_result=track_result,
        final_state=final_state,
    )
    tracking_error_max = None
    if step_trace:
        values = [float(item["maje"]) for item in step_trace if "maje" in item]
        tracking_error_max = max(values) if values else None
    foot_sliding = [float(item.get("foot_sliding_increment", 0.0)) for item in step_trace]
    duration_s = None
    if hasattr(track_result, "num_frames") and track_result.num_frames is not None:
        if runtime_config.get("runner_timing", {}).get("control_dt") is not None:
            duration_s = float(track_result.num_frames) * float(runtime_config["runner_timing"]["control_dt"])
        else:
            duration_s = float(track_result.num_frames) / float(reference_frames.fps)
    joint_limit_violations = _count_joint_limit_violations(motion.dof_pos)
    safety_events = [
        {
            "event_type": str(event.event_type),
            "severity": str(event.severity),
            "metric": event.metric,
            "value": event.value,
            "threshold": event.threshold,
            "message": event.message,
        }
        for event in events
    ]
    return {
        "clip_completion_status": "completed" if bool(track_result.success) else "failed",
        "rollout_duration_s": duration_s,
        "tracking_error_mean": getattr(metrics, "maje", None),
        "tracking_error_max": tracking_error_max,
        "root_height_deviation": getattr(metrics, "root_height_error", None),
        "max_roll": getattr(metrics, "max_abs_roll", None),
        "max_pitch": getattr(metrics, "max_abs_pitch", None),
        "root_linear_velocity": {
            "mean": getattr(metrics, "mean_root_velocity_norm", None),
            "max": getattr(metrics, "max_root_velocity_norm", None),
        },
        "foot_slip": {
            "total": getattr(metrics, "foot_sliding", None),
            "max_step": max(foot_sliding) if foot_sliding else 0.0,
            "mean_step": float(np.mean(foot_sliding)) if foot_sliding else 0.0,
        },
        "joint_limit_violations": joint_limit_violations,
        "fell": bool(getattr(track_result, "failed_reason", None) == "fell"),
        "termination_reason": getattr(track_result, "failed_reason", None),
        "safety_trigger_status": "triggered" if events else "clear",
        "safety_triggers": [event.event_type for event in events],
        "safety_trigger_errors": [event["event_type"] for event in safety_events if event["severity"] == "error"],
        "safety_trigger_warnings": [event["event_type"] for event in safety_events if event["severity"] == "warning"],
        "safety_event_details": safety_events,
        "first_second_stability": diagnostics.get("first_second_stability"),
    }


def _quarantined_report(
    *,
    asset_id: str,
    input_path: Path,
    output_dir: str | Path,
    source_hash: str,
    failure_reason: str,
    input_format: Optional[str] = None,
    qpos_dim: int = 0,
    qvel_dim: int = 0,
    fps: float = 0.0,
    duration_s: float = 0.0,
    warnings: Optional[List[str]] = None,
    conversion_metadata: Optional[Dict[str, Any]] = None,
) -> G1QposAdmissionReport:
    report = G1QposAdmissionReport(
        asset_id=asset_id,
        source_path=str(input_path),
        source_hash=source_hash,
        input_format=input_format or input_path.suffix.lower().lstrip("."),
        qpos_layout=G1_QPOS_LAYOUT,
        qpos_dim=int(qpos_dim),
        qvel_dim=int(qvel_dim),
        fps=float(fps),
        duration_s=float(duration_s),
        conversion_warnings=list(warnings or []),
        validation_metrics={},
        video_path=None,
        current_status=AdmissionStatus.QUARANTINED,
        failure_reason=failure_reason,
        quarantine_reason=failure_reason,
        conversion_metadata=dict(conversion_metadata or {}),
        motion_profile={},
        auto_planner_gate={},
    )
    report.append_status(AdmissionStatus.QUARANTINED, reason=failure_reason)
    report.write(output_dir)
    return report


def run_g1_qpos_admission(
    *,
    input_path: str | Path,
    output_dir: str | Path,
    pending_root: str | Path = "assets/actions/candidates/generated/pending",
    runtime_config_path: str | Path = "configs/harness.yaml",
    fps: Optional[float] = None,
    timestamps: Any = None,
    asset_id: Optional[str] = None,
    render: bool = False,
    run_runtime_validation: bool = True,
    runner_factory: Optional[Callable[[bool], Any]] = None,
    normalizer_config_overrides: Optional[Dict[str, Any]] = None,
    fall_config_overrides: Optional[Dict[str, Any]] = None,
) -> G1QposAdmissionReport:
    path = Path(input_path)
    if not path.exists():
        raise ValueError(f"input clip does not exist: {path}")
    source_hash = _sha256(path)
    target_asset_id = _slug(asset_id or path.stem)
    config = G1QposAdmissionConfig(
        output_dir=output_dir,
        pending_root=pending_root,
        runtime_config_path=runtime_config_path,
    )
    warnings: List[str] = []
    parser = RobotQposParser()
    try:
        canonical = parser.parse(str(path), detection=None, config=SimpleNamespace(
            target_robot=config.robot,
            joint_order=config.joint_order,
            fps=fps if fps is not None else 0.0,
            model_name="native_g1_qpos",
        ))
        if not isinstance(canonical, CanonicalRobotMotion):
            raise ValueError(f"{path}: expected CanonicalRobotMotion, got {type(canonical).__name__}")
        if fps is None and timestamps is None and "fps" not in dict(canonical.metadata or {}) and canonical.timestamps is None:
            raise ValueError("fps or timestamps are required when the source clip does not provide timing metadata")
        canonical.qvel_source = "provided" if canonical.qvel is not None else "derived"
        canonical = _normalize_timing(
            canonical,
            fps_override=fps,
            timestamps_override=_resolve_timestamps_arg(timestamps),
            warnings=warnings,
        )
        _validate_canonical_admission(canonical, config, warnings)
    except Exception as exc:  # noqa: BLE001
        return _quarantined_report(
            asset_id=target_asset_id,
            input_path=path,
            output_dir=output_dir,
            source_hash=source_hash,
            failure_reason=str(exc),
        )

    source_metadata = _build_source_metadata(path, source_hash, canonical, warnings)
    detector = DiffusionMotionFormatDetector().detect(
        str(path),
        metadata={"robot": config.robot, "joint_order": config.joint_order},
    )
    source_metadata["detected_type"] = detector.detected_type.value
    if detector.detected_type != DiffusionMotionType.ROBOT_QPOS:
        return _quarantined_report(
            asset_id=target_asset_id,
            input_path=path,
            output_dir=output_dir,
            source_hash=source_hash,
            failure_reason=f"detected non-robot-qpos input: {detector.detected_type.value}",
            qpos_dim=int(np.asarray(canonical.qpos).shape[1]),
            qvel_dim=int(np.asarray(canonical.qvel).shape[1]) if canonical.qvel is not None else config.qvel_width,
            fps=float(canonical.fps),
            duration_s=float(canonical.timestamps[-1] - canonical.timestamps[0]) if canonical.timestamps is not None else 0.0,
            warnings=warnings,
            conversion_metadata=source_metadata,
        )

    try:
        normalizer_kwargs = {
            "robot": config.robot,
            "dof": 23,
            "joint_order": config.joint_order,
        }
        normalizer_kwargs.update(dict(normalizer_config_overrides or {}))
        motion = RobotMotionNormalizer(
            RobotMotionNormalizerConfig(**normalizer_kwargs)
        ).normalize(
            canonical,
            name=target_asset_id,
            source_metadata=source_metadata,
            skill_type="full_body",
            recovery_tag="normal",
        )
        motion.source.type = "manual_clip"
        motion.source.adapter = "RobotQposParser+RobotMotionNormalizer+G1QposAdmission"
        motion.schema_version = SCHEMA_VERSION_V2
        motion.asset_id = target_asset_id
        motion.action_id = None
        motion.source.metadata.update(
            {
                "admission_path": "native_g1_qpos",
                "input_format": path.suffix.lower().lstrip("."),
                "qvel_source": canonical.qvel_source,
                "timestamps_count": int(canonical.timestamps.shape[0]) if canonical.timestamps is not None else 0,
            }
        )
        motion.semantic_metadata.update(
            {
                "admission_status": AdmissionStatus.CONVERTED.value,
                "admission_input_format": path.suffix.lower().lstrip("."),
            }
        )
        motion = populate_skill_features(motion)
        motion = populate_motion_profile(motion)
        pending_path = save_skill(motion, str(config.pending_root))
        roundtrip = load_skill(str(Path(config.pending_root)), target_asset_id)
        if roundtrip.qpos.shape != motion.qpos.shape or roundtrip.qvel.shape != motion.qvel.shape:
            raise ValueError("saved Skill round-trip shape mismatch")
    except Exception as exc:  # noqa: BLE001
        return _quarantined_report(
            asset_id=target_asset_id,
            input_path=path,
            output_dir=output_dir,
            source_hash=source_hash,
            failure_reason=str(exc),
            qpos_dim=int(np.asarray(canonical.qpos).shape[1]),
            qvel_dim=int(np.asarray(canonical.qvel).shape[1]) if canonical.qvel is not None else config.qvel_width,
            fps=float(canonical.fps),
            duration_s=float(canonical.timestamps[-1] - canonical.timestamps[0]) if canonical.timestamps is not None else 0.0,
            warnings=warnings,
            conversion_metadata=source_metadata,
        )

    report = G1QposAdmissionReport(
        asset_id=target_asset_id,
        source_path=str(path),
        source_hash=source_hash,
        input_format=path.suffix.lower().lstrip("."),
        qpos_layout=G1_QPOS_LAYOUT,
        qpos_dim=int(motion.qpos.shape[1]),
        qvel_dim=int(motion.qvel.shape[1]),
        fps=float(motion.fps),
        duration_s=float((canonical.timestamps[-1] - canonical.timestamps[0]) if canonical.timestamps is not None else ((motion.num_frames - 1) / motion.fps)),
        conversion_warnings=warnings,
        validation_metrics={},
        video_path=None,
        current_status=AdmissionStatus.CONVERTED,
        conversion_metadata=source_metadata,
        pending_skill_path=str(pending_path),
    )
    report.append_status(AdmissionStatus.CONVERTED)
    report.append_status(AdmissionStatus.REPRESENTATION_VALID)

    if run_runtime_validation:
        try:
            runtime_config = _load_yaml(runtime_config_path)
            runner_builder = runner_factory or _default_runner_factory(runtime_config_path)
            runner = runner_builder(render)
            _apply_fall_config_overrides(runner, motion, fall_config_overrides, warnings)
            runner.initialize()
            reference_frames = ReferenceFrames(
                fps=float(motion.fps),
                root_pos=motion.root_pos.astype(np.float32),
                root_rot=motion.root_rot.astype(np.float32),
                dof_pos=motion.dof_pos.astype(np.float32),
                local_body_pos=(
                    motion.local_body_pos.astype(np.float32)
                    if motion.local_body_pos is not None
                    else None
                ),
            )
            runner.reset_to_reference_frame(reference_frames)
            track_result = runner.track(
                reference_frames,
                capture_step_trace=True,
                segment_label=target_asset_id,
            )
            final_state = runner.get_robot_state() if hasattr(runner, "get_robot_state") else None
            report.video_path = getattr(track_result, "video_path", None)
            report.validation_metrics = _build_runtime_metrics(
                track_result,
                reference_frames,
                motion,
                runtime_config,
                final_state=final_state,
            )
            if bool(track_result.success):
                report.append_status(AdmissionStatus.RUNTIME_VALID)
            else:
                reason = getattr(track_result, "failed_reason", None) or "runtime_validation_failed"
                report.failure_reason = reason
                report.quarantine_reason = reason
                report.append_status(AdmissionStatus.QUARANTINED, reason=reason)
        except Exception as exc:  # noqa: BLE001
            report.failure_reason = str(exc)
            report.quarantine_reason = str(exc)
            report.append_status(AdmissionStatus.QUARANTINED, reason=str(exc))
        motion.source.metadata["runtime_metrics"] = dict(report.validation_metrics or {})
        motion.source.metadata["admission_history"] = [
            asdict(item) for item in report.status_history
        ]
        motion.tracker_audit = {
            "gmt_g1": {
                "status": report.current_status.value,
                "source": "g1_qpos_admission",
                "runtime_metrics": dict(report.validation_metrics or {}),
            }
        }
        motion.semantic_metadata["admission_status"] = report.current_status.value
        motion = populate_motion_profile(motion)
        save_skill(motion, str(config.pending_root))

    report.write(output_dir)
    return report


def update_admission_status(
    *,
    report_path: str | Path,
    status: AdmissionStatus,
    reason: Optional[str] = None,
) -> G1QposAdmissionReport:
    target = Path(report_path)
    payload = json.loads(target.read_text(encoding="utf-8-sig"))
    if status not in {
        AdmissionStatus.SEMANTIC_PENDING,
        AdmissionStatus.REGISTRY_ADMITTED,
        AdmissionStatus.QUARANTINED,
    }:
        raise ValueError(f"manual update only supports semantic_pending, registry_admitted, or quarantined; got {status.value}")
    current = AdmissionStatus(str(payload["current_status"]))
    if status == AdmissionStatus.SEMANTIC_PENDING and current != AdmissionStatus.RUNTIME_VALID:
        raise ValueError("semantic_pending requires current_status=runtime_valid")
    if status == AdmissionStatus.REGISTRY_ADMITTED and current not in {
        AdmissionStatus.RUNTIME_VALID,
        AdmissionStatus.SEMANTIC_PENDING,
    }:
        raise ValueError("registry_admitted requires runtime_valid or semantic_pending")
    report = G1QposAdmissionReport(
        asset_id=str(payload["asset_id"]),
        source_path=str(payload["source_path"]),
        source_hash=str(payload["source_hash"]),
        input_format=str(payload["input_format"]),
        qpos_layout=str(payload["qpos_layout"]),
        qpos_dim=int(payload["qpos_dim"]),
        qvel_dim=int(payload["qvel_dim"]),
        fps=float(payload["fps"]),
        duration_s=float(payload["duration_s"]),
        conversion_warnings=list(payload.get("conversion_warnings") or []),
        validation_metrics=dict(payload.get("validation_metrics") or {}),
        video_path=payload.get("video_path"),
        current_status=current,
        status_history=[
            StatusHistoryEntry(**item) for item in (payload.get("status_history") or [])
        ],
        failure_reason=payload.get("failure_reason"),
        quarantine_reason=payload.get("quarantine_reason"),
        conversion_metadata=dict(payload.get("conversion_metadata") or {}),
        motion_profile=dict(payload.get("motion_profile") or {}),
        auto_planner_gate=dict(payload.get("auto_planner_gate") or {}),
        report_path=str(target),
        pending_skill_path=payload.get("pending_skill_path"),
    )
    if status == AdmissionStatus.QUARANTINED:
        report.failure_reason = reason or report.failure_reason
        report.quarantine_reason = reason or report.quarantine_reason
    report.append_status(status, reason=reason)
    target.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report


def load_admission_report(report_path: str | Path) -> G1QposAdmissionReport:
    target = Path(report_path)
    payload = json.loads(target.read_text(encoding="utf-8-sig"))
    return G1QposAdmissionReport(
        asset_id=str(payload["asset_id"]),
        source_path=str(payload["source_path"]),
        source_hash=str(payload["source_hash"]),
        input_format=str(payload["input_format"]),
        qpos_layout=str(payload["qpos_layout"]),
        qpos_dim=int(payload["qpos_dim"]),
        qvel_dim=int(payload["qvel_dim"]),
        fps=float(payload["fps"]),
        duration_s=float(payload["duration_s"]),
        conversion_warnings=list(payload.get("conversion_warnings") or []),
        validation_metrics=dict(payload.get("validation_metrics") or {}),
        video_path=payload.get("video_path"),
        current_status=AdmissionStatus(str(payload["current_status"])),
        status_history=[
            StatusHistoryEntry(**item) for item in (payload.get("status_history") or [])
        ],
        failure_reason=payload.get("failure_reason"),
        quarantine_reason=payload.get("quarantine_reason"),
        conversion_metadata=dict(payload.get("conversion_metadata") or {}),
        motion_profile=dict(payload.get("motion_profile") or {}),
        auto_planner_gate=dict(payload.get("auto_planner_gate") or {}),
        report_path=str(target),
        pending_skill_path=payload.get("pending_skill_path"),
    )
