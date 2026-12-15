"""Verified motion-generator profiles and request-contract checks.

Generators create motion.  Trackers only validate it; a GMT reference tracker
is therefore deliberately rejected as a generator backend here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, TYPE_CHECKING

import numpy as np
from scipy.signal import find_peaks
import yaml

if TYPE_CHECKING:
    from source_adapter.generation.missing_skill import GenerationRequest


@dataclass(frozen=True)
class MotionRepresentationProfile:
    representation_id: str
    asset_type: str
    embodiment: str
    dof: Optional[int] = None
    joint_order: List[str] = field(default_factory=list)
    fps: Optional[float] = None
    coordinate_conventions: Dict[str, Any] = field(default_factory=dict)
    shape_signatures: List[List[int]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "MotionRepresentationProfile":
        representation_id = str(raw.get("representation_id") or "").strip()
        asset_type = str(raw.get("asset_type") or "").strip()
        embodiment = str(raw.get("embodiment") or "").strip()
        if not representation_id or not asset_type or not embodiment:
            raise ValueError(
                "motion representation requires representation_id, asset_type, and embodiment"
            )
        fps = raw.get("fps")
        if fps is not None and float(fps) <= 0:
            raise ValueError("motion representation fps must be positive")
        dof = raw.get("dof")
        if dof is not None and int(dof) <= 0:
            raise ValueError("motion representation dof must be positive")
        return cls(
            representation_id=representation_id,
            asset_type=asset_type,
            embodiment=embodiment,
            dof=int(dof) if dof is not None else None,
            joint_order=[str(value) for value in raw.get("joint_order") or []],
            fps=float(fps) if fps is not None else None,
            coordinate_conventions=dict(raw.get("coordinate_conventions") or {}),
            shape_signatures=[list(map(int, value)) for value in raw.get("shape_signatures") or []],
        )


@dataclass(frozen=True)
class RetargetProfile:
    profile_id: str
    source_representation: str
    source_embodiment: str
    target_embodiment: str = "unitree_g1_23dof"
    backend: str = ""
    backend_config: Dict[str, Any] = field(default_factory=dict)
    target_fps: float = 30.0
    admission_thresholds: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RetargetProfile":
        required = ["profile_id", "source_representation", "source_embodiment", "backend"]
        missing = [key for key in required if not str(raw.get(key) or "").strip()]
        if missing:
            raise ValueError(f"retarget profile missing required fields: {missing}")
        target_fps = float(raw.get("target_fps", 30.0))
        if target_fps <= 0:
            raise ValueError("retarget target_fps must be positive")
        return cls(
            profile_id=str(raw["profile_id"]),
            source_representation=str(raw["source_representation"]),
            source_embodiment=str(raw["source_embodiment"]),
            target_embodiment=str(raw.get("target_embodiment") or "unitree_g1_23dof"),
            backend=str(raw["backend"]),
            backend_config=dict(raw.get("backend_config") or {}),
            target_fps=target_fps,
            admission_thresholds=dict(raw.get("admission_thresholds") or {}),
        )


@dataclass(frozen=True)
class TrackerCompatibilityReport:
    tracker_id: str
    checkpoint: str
    initialized: bool
    observation_dim: Optional[int] = None
    reference_dim: Optional[int] = None
    action_dim: Optional[int] = None
    actuator_dim: Optional[int] = None
    completed: bool = False
    fell: bool = False
    early_terminated: bool = False
    tracking_error_mean: Optional[float] = None
    tracking_error_max: Optional[float] = None
    foot_slip_mean_mps: Optional[float] = None
    joint_limit_violation_frames: int = 0
    joint_limit_violation_frame_ratio: float = 0.0
    selected_checkpoint_sha256: str = ""
    attempted_tracker_ids: List[str] = field(default_factory=list)
    status: str = "not_run"
    reason: Optional[str] = None

    @classmethod
    def from_audit(
        cls, audit: Mapping[str, Any], *, tracker_id: str = "gmt_g1", checkpoint: str = ""
    ) -> "TrackerCompatibilityReport":
        metrics = dict(audit.get("summary_metrics") or {})
        aggregate = dict(metrics.get("aggregate_tracking") or {})
        return cls(
            tracker_id=str(audit.get("tracker_id") or tracker_id),
            checkpoint=str(audit.get("checkpoint") or checkpoint),
            initialized=bool(audit.get("initialized", audit.get("returncode") is not None)),
            observation_dim=_optional_int(audit.get("observation_dim")),
            reference_dim=_optional_int(audit.get("reference_dim")),
            action_dim=_optional_int(audit.get("action_dim")),
            actuator_dim=_optional_int(audit.get("actuator_dim")),
            completed=bool(audit.get("passed")),
            fell=bool(audit.get("fell")),
            early_terminated=bool(audit.get("early_terminated")),
            tracking_error_mean=_optional_float(
                audit.get("tracking_error_mean", aggregate.get("mean_maje", metrics.get("maje")))
            ),
            tracking_error_max=_optional_float(
                audit.get("tracking_error_max", aggregate.get("max_maje"))
            ),
            foot_slip_mean_mps=_optional_float(
                audit.get(
                    "foot_slip_mean_mps",
                    audit.get(
                        "foot_sliding_mps",
                        aggregate.get("mean_foot_sliding", metrics.get("foot_sliding")),
                    ),
                )
            ),
            joint_limit_violation_frames=int(audit.get("joint_limit_violation_frames", 0) or 0),
            joint_limit_violation_frame_ratio=float(
                audit.get("joint_limit_violation_frame_ratio", 0.0) or 0.0
            ),
            selected_checkpoint_sha256=str(
                audit.get("selected_checkpoint_sha256") or ""
            ),
            attempted_tracker_ids=[
                str(value) for value in audit.get("attempted_tracker_ids") or []
            ],
            status=str(audit.get("status") or "not_run"),
            reason=str(audit["reason"]) if audit.get("reason") else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GeneratorProfile:
    generator_id: str
    kind: str
    produces_novel_motion: bool
    supported_motion_semantics: List[str]
    semantic_categories: List[str]
    supported_contracts: List[str]
    input_conditions: List[str]
    output_representation: MotionRepresentationProfile
    source_embodiment: str
    fps_and_coordinate_conventions: Dict[str, Any]
    rollout_or_sampling_procedure: Dict[str, Any]
    retarget_route_to_g1: RetargetProfile
    compatible_trackers: List[str]
    runtime_dependencies: Dict[str, Any]
    validation_results: Dict[str, Any]
    source_config: Optional[str] = None
    priority: int = 0
    enabled: bool = True
    license: str = "unknown"
    upstream_revision: str = ""

    @classmethod
    def from_dict(cls, generator_id: str, raw: Mapping[str, Any]) -> "GeneratorProfile":
        kind = str(raw.get("kind") or "").strip()
        if kind not in {"diffusion", "text_motion", "style_motion", "audio_motion", "rl_command"}:
            raise ValueError(f"generator {generator_id}: unsupported kind {kind}")
        procedure = dict(raw.get("rollout_or_sampling_procedure") or {})
        if str(procedure.get("method") or "") == "gmt_reference_tracking":
            raise ValueError(f"generator {generator_id}: GMT reference tracking is audit-only")
        if not bool(raw.get("produces_novel_motion")):
            raise ValueError(f"generator {generator_id}: produces_novel_motion must be true")
        contracts = [str(value) for value in raw.get("supported_contracts") or []]
        unknown = sorted(set(contracts) - {"duration", "cycle_count", "target_angle", "complete_event"})
        if not contracts or unknown:
            raise ValueError(f"generator {generator_id}: invalid supported_contracts {unknown or contracts}")
        trackers = [str(value) for value in raw.get("compatible_trackers") or []]
        if "gmt_g1" not in trackers:
            raise ValueError(f"generator {generator_id}: compatible_trackers must include gmt_g1")
        return cls(
            generator_id=str(generator_id),
            kind=kind,
            produces_novel_motion=True,
            supported_motion_semantics=[
                str(value) for value in raw.get("supported_motion_semantics") or []
            ],
            semantic_categories=[str(value) for value in raw.get("semantic_categories") or []],
            supported_contracts=contracts,
            input_conditions=[str(value) for value in raw.get("input_conditions") or []],
            output_representation=MotionRepresentationProfile.from_dict(
                dict(raw.get("output_representation") or {})
            ),
            source_embodiment=str(raw.get("source_embodiment") or ""),
            fps_and_coordinate_conventions=dict(
                raw.get("fps_and_coordinate_conventions") or {}
            ),
            rollout_or_sampling_procedure=procedure,
            retarget_route_to_g1=RetargetProfile.from_dict(
                dict(raw.get("retarget_route_to_g1") or {})
            ),
            compatible_trackers=trackers,
            runtime_dependencies=dict(raw.get("runtime_dependencies") or {}),
            validation_results=dict(raw.get("validation_results") or {}),
            source_config=(str(raw["source_config"]) if raw.get("source_config") else None),
            priority=int(raw.get("priority", 0) or 0),
            enabled=bool(raw.get("enabled", True)),
            license=str(raw.get("license") or "unknown"),
            upstream_revision=str(raw.get("upstream_revision") or ""),
        )

    def availability(self, repo_root: Path) -> Dict[str, Any]:
        missing_paths: List[str] = []
        for raw_path in self.runtime_dependencies.get("required_paths") or []:
            expanded = Path(os.path.expandvars(str(raw_path)))
            path = expanded if expanded.is_absolute() else repo_root / expanded
            if not path.exists():
                missing_paths.append(str(raw_path))
        smoke = self.validation_results.get("smoke_rollout")
        smoke_passed = bool(smoke is True or str((smoke or {}).get("status", "")).lower() == "passed")
        evidence = (smoke or {}).get("evidence_path") if isinstance(smoke, dict) else None
        evidence_missing = False
        if evidence:
            evidence_path = Path(os.path.expandvars(str(evidence)))
            if not evidence_path.is_absolute():
                evidence_path = repo_root / evidence_path
            evidence_missing = not evidence_path.exists()
        return {
            "available": bool(self.enabled and not missing_paths and smoke_passed and not evidence_missing),
            "enabled": self.enabled,
            "missing_paths": missing_paths,
            "smoke_rollout_passed": smoke_passed,
            "smoke_evidence_missing": evidence_missing,
        }

    def supports(self, request: "GenerationRequest") -> bool:
        category = str(request.semantic_category or request.action_category or "")
        semantic = str(request.motion_semantics or request.canonical_skill or "")
        category_ok = not self.semantic_categories or "*" in self.semantic_categories or category in self.semantic_categories
        semantic_ok = (
            not self.supported_motion_semantics
            or "*" in self.supported_motion_semantics
            or semantic in self.supported_motion_semantics
        )
        conditions_ok = set(request.input_conditions).issubset(set(self.input_conditions))
        return category_ok and semantic_ok and conditions_ok and request.completion_mode in self.supported_contracts

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GeneratorRegistry:
    """The active, smoke-verified motion generators from one YAML file."""

    def __init__(self, profiles: Iterable[GeneratorProfile], *, repo_root: Path) -> None:
        self.repo_root = Path(repo_root)
        self.profiles: Dict[str, GeneratorProfile] = {}
        for profile in profiles:
            self.register(profile)

    @classmethod
    def from_yaml(
        cls,
        path: str | Path = "configs/generators.yaml",
        *,
        repo_root: str | Path | None = None,
        require_verified: bool = True,
    ) -> "GeneratorRegistry":
        yaml_path = Path(path)
        root = Path(repo_root) if repo_root is not None else Path.cwd()
        if not yaml_path.is_absolute():
            yaml_path = root / yaml_path
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        values = raw.get("generators")
        if not isinstance(values, dict):
            raise ValueError(f"{yaml_path}: generators must be a mapping")
        profiles: List[GeneratorProfile] = []
        for generator_id, spec in values.items():
            profile = GeneratorProfile.from_dict(str(generator_id), dict(spec or {}))
            if not require_verified or profile.availability(root)["available"]:
                profiles.append(profile)
        return cls(profiles, repo_root=root)

    def register(self, profile: GeneratorProfile) -> None:
        if profile.generator_id in self.profiles:
            raise ValueError(f"duplicate generator_id: {profile.generator_id}")
        self.profiles[profile.generator_id] = profile

    def candidates(self, request: "GenerationRequest") -> List[GeneratorProfile]:
        matches = [profile for profile in self.profiles.values() if profile.supports(request)]

        def rank(profile: GeneratorProfile) -> tuple:
            semantic = str(request.motion_semantics or request.canonical_skill or "")
            exact = int(semantic in profile.supported_motion_semantics)
            success = float(profile.validation_results.get("success_rate", 0.0) or 0.0)
            direct = int(profile.retarget_route_to_g1.backend in {"direct_g1_qpos", "joint_map"})
            return (-exact, -success, -direct, -profile.priority, profile.generator_id)

        return sorted(matches, key=rank)

    def select(self, request: "GenerationRequest") -> GeneratorProfile:
        matches = self.candidates(request)
        if not matches:
            raise LookupError(
                f"no verified generator supports semantic={request.motion_semantics!r}, "
                f"category={request.semantic_category!r}, contract={request.completion_mode!r}"
            )
        return matches[0]


def evaluate_skill_contract(skill: Any, request: "GenerationRequest") -> Dict[str, Any]:
    """Small, deterministic admission check for a generated Skill contract."""
    qpos = np.asarray(skill.qpos, dtype=np.float64)
    qvel = np.asarray(skill.qvel, dtype=np.float64)
    fps = float(skill.fps)
    actual_duration = float(qpos.shape[0] / fps)
    yaw = _yaw_degrees(qpos[:, 3:7])
    achieved_angle = float(yaw[-1] - yaw[0])
    detected_cycles, cycle_source = _detect_cycles(skill, request.motion_semantics)
    displacement = qpos[-1, :3] - qpos[0, :3]
    contract_passed = True
    evidence: Dict[str, Any] = {
        "completion_mode": request.completion_mode,
        "actual_duration_s": actual_duration,
        "achieved_angle_deg": achieved_angle,
        "detected_cycles": detected_cycles,
        "cycle_detection_source": cycle_source,
        "root_displacement_m": displacement.tolist(),
    }
    if request.requested_duration_s is not None:
        tolerance = max(1.0 / fps, 0.05 * request.requested_duration_s)
        error = abs(actual_duration - request.requested_duration_s)
        contract_passed = error <= tolerance
        evidence.update({"duration_error_s": error, "duration_tolerance_s": tolerance})
    elif request.cycle_count is not None:
        contract_passed = detected_cycles == request.cycle_count
        evidence["cycle_error"] = detected_cycles - request.cycle_count
    elif request.target_angle_deg is not None:
        tolerance = max(5.0, 0.05 * abs(request.target_angle_deg))
        error = abs(achieved_angle - request.target_angle_deg)
        contract_passed = error <= tolerance
        evidence.update({"angle_error_deg": error, "angle_tolerance_deg": tolerance})
    else:
        event = _complete_event(skill, request)
        evidence["complete_event"] = event
        contract_passed = bool(event["passed"])

    source_metadata = dict(getattr(getattr(skill, "source", None), "metadata", {}) or {})
    forward_axis = None
    if (
        str(source_metadata.get("model") or "").lower() == "mdm"
        or "humanml3d" in str(source_metadata.get("human_frame_axes") or "").lower()
    ):
        forward_axis = np.array([0.0, -1.0], dtype=np.float64)
    direction_ok = _direction_satisfied(
        displacement,
        request.input_conditions,
        initial_yaw_deg=float(yaw[0]),
        forward_axis=forward_axis,
    )
    fell = float(np.min(qpos[:, 2])) < 0.2 and "fall" not in request.motion_semantics.lower()
    movement = float(np.max(np.linalg.norm(qpos[:, 7:] - qpos[0, 7:], axis=1)))
    semantic_satisfied = bool(contract_passed and direction_ok and not fell and movement > 0.01)
    evidence.update(
        {
            "direction_satisfied": direction_ok,
            "unintended_fall": fell,
            "max_joint_displacement_rad": movement,
        }
    )
    return {
        "passed": semantic_satisfied,
        "contract_passed": bool(contract_passed),
        "semantic_satisfied": semantic_satisfied,
        "actual_duration_s": actual_duration,
        "detected_cycle_count": detected_cycles,
        "achieved_angle_deg": achieved_angle,
        "complete_event_passed": bool(evidence.get("complete_event", {}).get("passed", False)),
        "terminal_state_passed": bool(evidence.get("complete_event", {}).get("terminal_state_passed", False)),
        "evidence": evidence,
    }


def _yaw_degrees(quat_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(quat_xyzw, dtype=np.float64).T
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.degrees(np.unwrap(yaw))


def _detect_cycles(skill: Any, motion_semantics: str = "") -> tuple[int, str]:
    metadata = dict(getattr(getattr(skill, "source", None), "metadata", {}) or {})
    if metadata.get("detected_cycles") is not None:
        return int(metadata["detected_cycles"]), "generator_report"
    semantic = str(motion_semantics).lower()
    features = dict(getattr(skill, "features", {}) or {})
    contact = features.get("left_foot_contact")
    if contact is not None and any(word in semantic for word in ("walk", "run", "gait")):
        values = np.asarray(contact, dtype=bool).reshape(-1)
        if values.size:
            count = int(np.count_nonzero(~values[:-1] & values[1:]))
            if count:
                return count, "left_foot_contact"
    semantic_signal, semantic_source = _semantic_signal(skill, semantic)
    if semantic_signal is not None:
        count = _count_signal_cycles(semantic_signal, float(skill.fps))
        return count, semantic_source
    # ponytail: the fallback is intentionally generic; registered semantics use
    # the explicit signals above, and new semantics can add one measured signal.
    dof = np.asarray(skill.qpos, dtype=np.float64)[:, 7:]
    if dof.shape[0] < 3 or dof.shape[1] == 0:
        return 0, "none"
    index = int(np.argmax(np.ptp(dof, axis=0)))
    return _count_signal_cycles(dof[:, index], float(skill.fps)), f"dominant_joint:{index}"


def _complete_event(skill: Any, request: "GenerationRequest") -> Dict[str, Any]:
    qpos = np.asarray(skill.qpos, dtype=np.float64)
    qvel = np.asarray(skill.qvel, dtype=np.float64)
    tail = max(1, qpos.shape[0] // 10)
    joint_motion = float(np.max(np.linalg.norm(qpos[:, 7:] - qpos[0, 7:], axis=1)))
    height_drop = float(qpos[0, 2] - np.min(qpos[:, 2]))
    root_recovered = abs(float(np.mean(qpos[-tail:, 2])) - float(qpos[0, 2])) <= 0.15
    terminal_speed = float(np.mean(np.linalg.norm(qvel[-tail:], axis=1)))
    terminal_state_passed = root_recovered and terminal_speed <= 1.5
    semantic = request.motion_semantics.lower()
    signal, signal_source = _semantic_signal(skill, semantic)
    if signal is None:
        signal = np.linalg.norm(qpos[:, 7:] - qpos[0, 7:], axis=1)
        signal_source = "joint_displacement_norm"
    baseline_frames = max(1, int(round(0.1 * signal.shape[0])))
    baseline = float(np.median(signal[:baseline_frames]))
    excursion = np.abs(np.asarray(signal, dtype=np.float64) - baseline)
    peak_index = int(np.argmax(excursion))
    peak_excursion = float(excursion[peak_index])
    threshold = 0.25 if "fall" in semantic else (0.06 if any(x in semantic for x in ("crouch", "squat", "jump")) else 0.12)
    onset_candidates = np.flatnonzero(excursion[: peak_index + 1] >= 0.2 * peak_excursion)
    completion_candidates = np.flatnonzero(excursion[peak_index:] <= 0.3 * peak_excursion)
    onset_index = int(onset_candidates[0]) if onset_candidates.size else None
    completion_index = (
        int(peak_index + completion_candidates[0]) if completion_candidates.size else None
    )
    event_detected = bool(
        peak_excursion >= threshold
        and onset_index is not None
        and completion_index is not None
        and onset_index < peak_index < completion_index
    )
    return {
        "passed": bool(event_detected and (terminal_state_passed or not request.constraints.must_return_to_stand)),
        "event_detected": bool(event_detected),
        "onset_frame": onset_index,
        "peak_frame": peak_index,
        "completion_frame": completion_index,
        "peak_excursion": peak_excursion,
        "signal_source": signal_source,
        "terminal_state_passed": bool(terminal_state_passed),
        "height_drop_m": height_drop,
        "terminal_speed": terminal_speed,
    }


def _count_signal_cycles(values: np.ndarray, fps: float) -> int:
    return int(_signal_cycle_peaks(values, fps).size)


def _signal_cycle_peaks(values: np.ndarray, fps: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size < 3:
        return np.empty(0, dtype=np.int64)
    window = max(1, int(round(0.15 * fps)))
    if window > 1:
        padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
        values = np.convolve(padded, np.ones(window) / window, mode="valid")
    span = float(np.ptp(values))
    if span < 1e-4:
        return np.empty(0, dtype=np.int64)
    peaks, _ = find_peaks(
        values,
        prominence=max(1e-4, 0.2 * span),
        distance=max(1, int(round(0.5 * fps))),
    )
    return peaks.astype(np.int64)


def completed_cycle_boundary(
    skill: Any, motion_semantics: str, requested_cycles: int
) -> Optional[int]:
    """Return the frame after a completed requested semantic cycle."""
    signal, _ = _semantic_signal(skill, str(motion_semantics).lower())
    if signal is None or requested_cycles <= 0:
        return None
    values = np.asarray(signal, dtype=np.float64).reshape(-1)
    peaks = _signal_cycle_peaks(values, float(skill.fps))
    if peaks.size <= requested_cycles:
        return None
    left = int(peaks[requested_cycles - 1])
    right = int(peaks[requested_cycles])
    if right <= left + 1:
        return None
    return left + int(np.argmin(values[left : right + 1])) + 1


def _semantic_signal(skill: Any, semantic: str) -> tuple[Optional[np.ndarray], str]:
    qpos = np.asarray(skill.qpos, dtype=np.float64)
    dof = qpos[:, 7:]
    if "fall" in semantic or "crouch" in semantic or "squat" in semantic:
        return -qpos[:, 2], "root_height_drop"
    if "jump" in semantic:
        return qpos[:, 2], "root_height"
    bodies = _body_positions(skill, ["left_rubber_hand", "right_rubber_hand"])
    if bodies is not None:
        left, right = bodies["left_rubber_hand"], bodies["right_rubber_hand"]
        if "clap" in semantic:
            return -np.linalg.norm(left - right, axis=1), "hand_proximity"
        if "wave" in semantic:
            return right[:, 2], "right_hand_height"
        if "spread" in semantic:
            return np.linalg.norm(left - right, axis=1), "hand_separation"
        if "raise" in semantic:
            return 0.5 * (left[:, 2] + right[:, 2]), "mean_hand_height"
        if "punch" in semantic:
            reach = np.maximum(
                np.linalg.norm(left[:, :2] - qpos[:, :2], axis=1),
                np.linalg.norm(right[:, :2] - qpos[:, :2], axis=1),
            )
            return reach, "hand_reach"
    if "kick" in semantic and dof.shape[1] >= 12:
        side = dof[:, 6:12] if "right" in semantic else dof[:, 0:6]
        return np.linalg.norm(side - side[0], axis=1), f"{'right' if 'right' in semantic else 'left'}_leg_excursion"
    if "sway" in semantic and dof.shape[1] > 13:
        return dof[:, 13], "waist_roll"
    return None, "none"


def _body_positions(skill: Any, body_names: List[str]) -> Optional[Dict[str, np.ndarray]]:
    try:
        import mujoco

        model_path = Path(__file__).resolve().parents[2] / "assets" / "robots" / "g1" / "g1.xml"
        model = mujoco.MjModel.from_xml_path(str(model_path))
        data = mujoco.MjData(model)
        ids = {
            name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in body_names
        }
        if any(index < 0 for index in ids.values()):
            return None
        out = {name: np.zeros((skill.qpos.shape[0], 3), dtype=np.float64) for name in body_names}
        for frame_index, frame in enumerate(np.asarray(skill.qpos, dtype=np.float64)):
            data.qpos[:] = frame
            data.qpos[3:7] = frame[[6, 3, 4, 5]]
            mujoco.mj_forward(model, data)
            for name, body_id in ids.items():
                out[name][frame_index] = data.xpos[body_id]
        return out
    except Exception:  # noqa: BLE001
        return None


def _direction_satisfied(
    displacement: np.ndarray,
    conditions: Mapping[str, Any],
    *,
    initial_yaw_deg: float = 0.0,
    forward_axis: Optional[np.ndarray] = None,
) -> bool:
    vx = float(conditions.get("linear_velocity_x", 0.0) or 0.0)
    vy = float(conditions.get("linear_velocity_y", 0.0) or 0.0)
    direction = str(conditions.get("direction") or "").strip().lower()
    if direction in {"forward", "forwards"}:
        vx = 1.0
    elif direction in {"backward", "backwards"}:
        vx = -1.0
    elif direction in {"left", "lateral_left"}:
        vy = 1.0
    elif direction in {"right", "lateral_right"}:
        vy = -1.0
    if forward_axis is None:
        yaw = math.radians(initial_yaw_deg)
        forward_axis = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    else:
        forward_axis = np.asarray(forward_axis, dtype=np.float64)
        forward_axis = forward_axis / max(float(np.linalg.norm(forward_axis)), 1e-9)
    left_axis = np.array([-forward_axis[1], forward_axis[0]], dtype=np.float64)
    forward_displacement = float(np.dot(displacement[:2], forward_axis))
    lateral_displacement = float(np.dot(displacement[:2], left_axis))
    if abs(vx) > 1e-6 and math.copysign(1.0, forward_displacement) != math.copysign(1.0, vx):
        return False
    if abs(vy) > 1e-6 and math.copysign(1.0, lateral_displacement) != math.copysign(1.0, vy):
        return False
    return True


def _optional_float(value: Any) -> Optional[float]:
    return float(value) if value is not None else None


def _optional_int(value: Any) -> Optional[int]:
    return int(value) if value is not None else None
