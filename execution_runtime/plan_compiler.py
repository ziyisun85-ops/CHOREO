"""Lower validated LLM skill plans into CHOREO runtime YAML bundles."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional

import numpy as np
import yaml

from source_adapter.skill import load_skill
from execution_runtime.trajectory_generation import prepare_skill_source
from execution_runtime.transition.validation import (
    raise_bundle_validation_error,
    validate_compiled_bundle,
)
from task_plan.skill_registry import SkillRegistry


@dataclass(frozen=True)
class PlannedSkillSpec:
    skill: str
    library_entry: str
    source_type: str
    role: str
    fps: float
    description: str
    source_config: Optional[str] = None
    matching_mode: Optional[str] = None
    default_start_frame: int = 0
    default_end_frame: Optional[int] = None
    library_root: Optional[str] = None
    generated: bool = False
    alias_of: Optional[str] = None
    entry_contract: Dict[str, object] = field(default_factory=dict)
    exit_contract: Dict[str, object] = field(default_factory=dict)

    def to_registry_yaml(self) -> Dict[str, object]:
        data: Dict[str, object] = {
            "library_entry": self.library_entry,
            "default_start_frame": self.default_start_frame,
            "default_end_frame": self.default_end_frame,
            "fps": self.fps,
            "description": self.description,
        }
        if self.source_type != "skill" or self.source_config:
            data["source_type"] = self.source_type
        if self.source_config:
            data["source_config"] = self.source_config
        if self.matching_mode:
            data["matching_mode"] = self.matching_mode
        if self.library_root:
            data["library_root"] = self.library_root
        if self.generated:
            data["generated"] = True
        if self.entry_contract:
            data["entry_contract"] = self.entry_contract
        if self.exit_contract:
            data["exit_contract"] = self.exit_contract
        return data


@dataclass(frozen=True)
class PlannedSkillStep:
    skill: str
    intent: str
    duration: Optional[float] = None
    speed: Optional[float] = None
    start_offset: Optional[float] = None
    action_category: str = ""
    constraints: Dict[str, str] = field(default_factory=dict)
    fallback: Dict[str, str] = field(default_factory=dict)
    kind: str = "skill"
    status: str = "ready"
    failure_reason: Optional[str] = None
    temporal_contract: Optional[Dict[str, object]] = None


@dataclass(frozen=True)
class StructuredTaskPlan:
    task_id: str
    original_task: str
    normalized_task: str
    sequence: List[PlannedSkillStep]
    skill_specs: Dict[str, PlannedSkillSpec]
    sources_required: List[str]
    limitations: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class TaskPlanBundle:
    structured_plan_yaml: Path
    sequence_yaml: Path
    skills_yaml: Path
    transitions_yaml: Path
    harness_yaml: Path
    pruned_segments_json: Path
    command: List[str]

    @property
    def command_text(self) -> str:
        return subprocess.list2cmdline([str(part) for part in self.command])


@dataclass(frozen=True)
class CompiledSequenceItem:
    skill: str
    kind: str
    status: str
    duration_seconds: Optional[float]
    playback_mode: str
    start_frame: int
    end_frame_exclusive: int
    source_start_frame: int
    source_end_frame_exclusive: int
    source_fps: float
    reference_fps: float
    speed: Optional[float] = None
    start_offset: Optional[float] = None
    fallback: Dict[str, str] = field(default_factory=dict)
    failure_reason: Optional[str] = None
    bridge_for: Optional[Dict[str, str]] = None
    entry_frame_hint: Optional[int] = None
    temporal_contract: Optional[Dict[str, object]] = None
    prune_reason: Optional[str] = None
    original_skill: Optional[str] = None
    original_frame_range: Optional[Dict[str, int]] = None
    remaining_frame_count: Optional[int] = None
    task_semantic_impact: Optional[str] = None


TOP_K_TRANSITION_CANDIDATES = 12
MAX_FOOT_SLIP_SPEED_MPS = 0.20
MAX_DIRECT_YAW_ERROR_RAD = 0.25
MAX_LIBRARY_BRIDGE_YAW_ERROR_RAD = 0.45
MAX_ROOT_HEIGHT_ERROR_M = 0.18
MAX_TORSO_TILT_RAD = 0.55
MAX_DIRECT_POSE_ERROR = 0.18
MAX_DIRECT_VELOCITY_ERROR = 0.25
DEFAULT_TEMPORAL_TOLERANCE_S = 0.3
EXACT_TEMPORAL_TOLERANCE_S = 0.1
APPROX_TEMPORAL_TOLERANCE_S = 0.6
DEFAULT_TRANSITION_BUDGET_S = 0.8
TEMPORAL_EPSILON_S = 1e-6


def _wrap_angle(rad: float) -> float:
    return float((rad + math.pi) % (2.0 * math.pi) - math.pi)


def _sequence_item_frame_count(item: CompiledSequenceItem) -> int:
    return max(0, int(item.end_frame_exclusive) - int(item.start_frame))


def _task_semantic_impact(active_requested_skills: int) -> str:
    return "failed" if active_requested_skills <= 0 else "partial"


def _prune_audit_record(
    *,
    segment_id: str,
    skill: str,
    kind: str,
    source_start_frame: int,
    source_end_frame_exclusive: int,
    actual_frame_count: int,
    prune_reason: str,
    task_semantics_affected: bool,
    rematch_candidate: Optional[int] = None,
    fallback_attempts: Optional[list[dict]] = None,
    original_skill: Optional[str] = None,
    original_frame_range: Optional[Dict[str, int]] = None,
    remaining_frame_count: Optional[int] = None,
    task_semantic_impact: Optional[str] = None,
) -> Dict[str, object]:
    return {
        "segment_id": segment_id,
        "skill": skill,
        "kind": kind,
        "source_start_frame": int(source_start_frame),
        "source_end_frame_exclusive": int(source_end_frame_exclusive),
        "actual_frame_count": int(actual_frame_count),
        "rematch_candidate": rematch_candidate,
        "fallback_attempts": list(fallback_attempts or []),
        "prune_reason": prune_reason,
        "task_semantics_affected": bool(task_semantics_affected),
        **({"original_skill": original_skill} if original_skill is not None else {}),
        **({"original_frame_range": dict(original_frame_range)} if original_frame_range is not None else {}),
        **({"remaining_frame_count": int(remaining_frame_count)} if remaining_frame_count is not None else {}),
        **({"task_semantic_impact": task_semantic_impact} if task_semantic_impact is not None else {}),
    }


def _prune_compiled_item(
    item: CompiledSequenceItem,
    *,
    prune_reason: str,
    active_requested_skills: int,
) -> tuple[CompiledSequenceItem, Dict[str, object]]:
    remaining = max(0, int(item.source_end_frame_exclusive) - int(item.source_start_frame))
    semantic_impact = _task_semantic_impact(active_requested_skills)
    audit = _prune_audit_record(
        segment_id=f"compile_{item.kind}_{item.skill}",
        skill=item.skill,
        kind=item.kind,
        source_start_frame=int(item.source_start_frame),
        source_end_frame_exclusive=int(item.source_end_frame_exclusive),
        actual_frame_count=_sequence_item_frame_count(item),
        prune_reason=prune_reason,
        task_semantics_affected=bool(item.kind == "skill"),
        original_skill=item.skill,
        original_frame_range={
            "start_frame": int(item.source_start_frame),
            "end_frame_exclusive": int(item.source_end_frame_exclusive),
        },
        remaining_frame_count=remaining,
        task_semantic_impact=semantic_impact,
    )
    return (
        CompiledSequenceItem(
            **{
                **item.__dict__,
                "status": "pruned_non_executable",
                "playback_mode": "pruned_non_executable",
                "failure_reason": prune_reason,
                "prune_reason": prune_reason,
                "original_skill": item.skill,
                "original_frame_range": audit["original_frame_range"],
                "remaining_frame_count": remaining,
                "task_semantic_impact": semantic_impact,
            }
        ),
        audit,
    )


def _intent_text(step: PlannedSkillStep) -> str:
    return str(getattr(step, "intent", "") or "").strip().lower()


def _normalize_temporal_contract(
    raw: Optional[Dict[str, object]],
    *,
    duration_seconds: Optional[float],
    intent_text: str,
) -> Optional[Dict[str, object]]:
    if duration_seconds is None:
        return None
    raw = dict(raw or {})
    if any(token in intent_text for token in ["exact", "exactly", "precise", "precisely", "精确", "准确"]):
        default_tolerance = EXACT_TEMPORAL_TOLERANCE_S
    elif any(
        token in intent_text
        for token in ["about", "around", "roughly", "approximately", "approx", "大约", "大概", "差不多", "左右"]
    ):
        default_tolerance = APPROX_TEMPORAL_TOLERANCE_S
    else:
        default_tolerance = DEFAULT_TEMPORAL_TOLERANCE_S
    contract = {
        "duration_type": str(raw.get("duration_type") or "target"),
        "target_s": float(raw.get("target_s") or duration_seconds),
        "tolerance_s": float(raw.get("tolerance_s") or default_tolerance),
        "transition_budget_s": float(
            raw.get("transition_budget_s") or DEFAULT_TRANSITION_BUDGET_S
        ),
        "duration_scope": str(raw.get("duration_scope") or "active_skill"),
        "allow_runtime_slack": bool(
            raw["allow_runtime_slack"] if "allow_runtime_slack" in raw else True
        ),
    }
    return contract


def _yaw_from_xyzw(q: np.ndarray) -> float:
    x, y, z, w = [float(v) for v in np.asarray(q, dtype=np.float32)]
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _roll_pitch_from_xyzw(q: np.ndarray) -> tuple[float, float]:
    x, y, z, w = [float(v) for v in np.asarray(q, dtype=np.float32)]
    roll = float(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = float(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    return roll, pitch


def _resolve_path(repo: Path, maybe_relative: Optional[str], fallback: str) -> Path:
    raw = Path(maybe_relative or fallback)
    return raw if raw.is_absolute() else (repo / raw)


def _load_repo_skill_specs(repo: Path) -> Dict[str, PlannedSkillSpec]:
    registry = SkillRegistry.from_yaml(str(repo / "configs" / "skills.yaml"))
    specs: Dict[str, PlannedSkillSpec] = {}
    for name, raw in registry.skills.items():
        specs[str(name)] = PlannedSkillSpec(
            skill=str(name),
            library_entry=str(raw.library_entry or name),
            source_type=str(raw.source_type),
            role="planner_resolved",
            fps=float(raw.fps),
            description=str(raw.description),
            source_config=raw.source_config,
            matching_mode=raw.matching_mode,
            default_start_frame=int(raw.default_start_frame or 0),
            default_end_frame=(
                int(raw.default_end_frame) if raw.default_end_frame is not None else None
            ),
            library_root=raw.library_root,
            generated=False,
            alias_of=raw.alias_of,
            entry_contract=dict(raw.entry_contract or {}),
            exit_contract=dict(raw.exit_contract or {}),
        )
    return specs


def _load_motion_for_spec(repo: Path, library_root: str, spec: PlannedSkillSpec):
    effective = spec
    if spec.source_type == "rl" and spec.source_config:
        prepared = prepare_skill_source(
            repo_root=repo,
            skill_name=spec.skill,
            source_type=spec.source_type,
            source_config=spec.source_config,
            library_entry=spec.library_entry,
            library_root=str(spec.library_root or library_root),
            runtime_output_root=Path(tempfile.mkdtemp(prefix=f"humaskill_bundle_{spec.skill}_")),
            generation_label=spec.skill,
        )
        effective = replace(
            spec,
            library_entry=prepared.library_entry,
            library_root=prepared.library_root,
            source_config=prepared.source_config,
        )
    root = _resolve_path(repo, effective.library_root, library_root)
    entry = effective.library_entry
    if not (root / entry / "metadata.yaml").exists():
        registered = SkillRegistry.from_yaml(str(repo / "configs" / "skills.yaml")).get(spec.skill)
        if registered.asset_id:
            entry = registered.asset_id
            root = _resolve_path(repo, registered.library_root, library_root)
    return load_skill(str(root), entry)


def _reference_fps(base_config: Path) -> float:
    with open(base_config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    return float(((config.get("runner_timing") or {}).get("reference_fps")) or 30.0)


def _source_contact_mode(motion, frame_idx: int) -> str:
    features = motion.features or {}
    left = bool(float(np.asarray(features.get("left_foot_contact"))[frame_idx]) > 0.5)
    right = bool(float(np.asarray(features.get("right_foot_contact"))[frame_idx]) > 0.5)
    if left and right:
        return "double_support"
    if left:
        return "left_support"
    if right:
        return "right_support"
    return "no_support"


def _frame_foot_slip_speed_mps(motion, frame_idx: int) -> float:
    local = motion.local_body_pos
    if local is None or local.shape[0] < 2:
        return 0.0
    i0 = max(0, min(frame_idx, local.shape[0] - 2))
    i1 = i0 + 1
    left = np.asarray(local[i1, 6, :2] - local[i0, 6, :2], dtype=np.float32)
    right = np.asarray(local[i1, 14, :2] - local[i0, 14, :2], dtype=np.float32)
    fps = float(motion.fps)
    return float(max(np.linalg.norm(left), np.linalg.norm(right)) * fps)


def _frame_state(motion, frame_idx: int) -> Dict[str, object]:
    qvel = np.asarray(motion.qvel[frame_idx], dtype=np.float32)
    roll, pitch = _roll_pitch_from_xyzw(motion.root_rot[frame_idx])
    return {
        "dof_pos": np.asarray(motion.dof_pos[frame_idx], dtype=np.float32),
        "dof_vel": qvel[6:],
        "root_height": float(motion.root_pos[frame_idx, 2]),
        "yaw": _yaw_from_xyzw(motion.root_rot[frame_idx]),
        "roll": roll,
        "pitch": pitch,
        "root_local_velocity": np.asarray(
            (motion.features or {}).get("root_linear_velocity_heading", motion.qvel[:, 0:3])[frame_idx],
            dtype=np.float32,
        ),
        "contact_mode": _source_contact_mode(motion, frame_idx),
        "foot_slip_speed_mps": _frame_foot_slip_speed_mps(motion, frame_idx),
    }


def _score_transition_pair(from_motion, from_idx: int, to_motion, to_idx: int) -> Dict[str, object]:
    src = _frame_state(from_motion, from_idx)
    tgt = _frame_state(to_motion, to_idx)
    pose_error = float(np.mean(np.abs(src["dof_pos"] - tgt["dof_pos"])))
    velocity_error = float(np.mean(np.abs(src["dof_vel"] - tgt["dof_vel"])))
    root_height_error = abs(float(src["root_height"]) - float(tgt["root_height"]))
    yaw_error = abs(_wrap_angle(float(tgt["yaw"]) - float(src["yaw"])))
    contact_mismatch = 0.0 if src["contact_mode"] == tgt["contact_mode"] else 1.0
    foot_slip_speed_mps = max(float(src["foot_slip_speed_mps"]), float(tgt["foot_slip_speed_mps"]))
    max_tilt = max(
        abs(float(src["roll"])),
        abs(float(src["pitch"])),
        abs(float(tgt["roll"])),
        abs(float(tgt["pitch"])),
    )
    score = (
        1.0 * pose_error
        + 0.35 * velocity_error
        + 0.8 * root_height_error
        + 0.5 * yaw_error
        + 1.25 * contact_mismatch
        + 0.5 * foot_slip_speed_mps
    )
    hard_fail = (
        contact_mismatch > 0.0
        or root_height_error > MAX_ROOT_HEIGHT_ERROR_M
        or max_tilt > MAX_TORSO_TILT_RAD
        or foot_slip_speed_mps > 0.55
    )
    return {
        "pose_error": pose_error,
        "velocity_error": velocity_error,
        "root_height_error": root_height_error,
        "yaw_error": yaw_error,
        "contact_mismatch": contact_mismatch,
        "foot_slip_speed_mps": foot_slip_speed_mps,
        "max_tilt": max_tilt,
        "score": score,
        "hard_fail": hard_fail,
        "source_contact": src["contact_mode"],
        "target_contact": tgt["contact_mode"],
    }


def _match_payload(
    source_item: CompiledSequenceItem,
    target_item: CompiledSequenceItem,
    reference_fps: float,
    src_idx: int,
    tgt_idx: int,
    diag: Dict[str, object],
) -> Dict[str, object]:
    return {
        **diag,
        "score": float(diag["score"]),
        "selected_exit_motion_frame": int(src_idx),
        "selected_entry_motion_frame": int(tgt_idx),
        "selected_exit_frame": int(
            round((src_idx - source_item.source_start_frame) * float(reference_fps) / float(source_item.source_fps))
        ),
        "selected_entry_frame": int(
            round((tgt_idx - target_item.source_start_frame) * float(reference_fps) / float(target_item.source_fps))
        ),
    }


def _rank_transition_candidates(
    source_motion,
    source_item: CompiledSequenceItem,
    target_motion,
    target_item: CompiledSequenceItem,
    reference_fps: float,
    *,
    source_tail_frames: int = 60,
    target_head_frames: int = 60,
) -> List[Dict[str, object]]:
    source_tail = _span_frames(source_item.source_fps, reference_fps, source_tail_frames)
    target_head = _span_frames(target_item.source_fps, reference_fps, target_head_frames)
    source_start = max(
        source_item.source_start_frame,
        source_item.source_end_frame_exclusive - source_tail,
    )
    target_end = min(
        target_item.source_end_frame_exclusive,
        target_item.source_start_frame + target_head,
    )
    ranked: List[Dict[str, object]] = []
    for src_idx in range(source_start, source_item.source_end_frame_exclusive):
        for tgt_idx in range(target_item.source_start_frame, target_end):
            diag = _score_transition_pair(source_motion, src_idx, target_motion, tgt_idx)
            ranked.append(
                _match_payload(
                    source_item,
                    target_item,
                    reference_fps,
                    src_idx,
                    tgt_idx,
                    diag,
                )
            )
    ranked.sort(key=lambda item: float(item["score"]))
    return ranked


def _span_frames(source_fps: float, reference_fps: float, reference_frames: int) -> int:
    return max(1, int(math.ceil(reference_frames * float(source_fps) / float(reference_fps))))


def _temporal_item(
    step: PlannedSkillStep,
    spec: PlannedSkillSpec,
    motion,
    reference_fps: float,
) -> CompiledSequenceItem:
    temporal_contract = _normalize_temporal_contract(
        getattr(step, "temporal_contract", None),
        duration_seconds=step.duration,
        intent_text=_intent_text(step),
    )
    source_fps = float(motion.fps)
    speed = float(step.speed) if step.speed and step.speed > 0 else 1.0
    source_start = int(spec.default_start_frame + round((step.start_offset or 0.0) * source_fps))
    source_start = max(0, min(source_start, motion.num_frames - 1))
    source_limit = int(spec.default_end_frame) if spec.default_end_frame is not None else int(motion.num_frames)
    source_limit = max(source_start + 1, min(source_limit, int(motion.num_frames)))
    available_source = max(1, source_limit - source_start)
    effective_speed = (source_fps / float(reference_fps)) * speed
    playback_mode = "finite"

    if step.duration is not None:
        requested_frames = max(1, int(math.ceil(float(step.duration) * float(reference_fps))))
        needed_source = max(1, int(math.ceil(requested_frames * effective_speed)))
        if needed_source > available_source and step.status in {"ready", "generated"}:
            playback_mode = "duration_unresolved"
            requested_frames = max(1, int(math.floor(available_source / max(effective_speed, 1e-6))))
            needed_source = available_source
        source_end = min(source_limit, source_start + needed_source)
        duration_seconds = float(step.duration)
    else:
        source_end = source_limit
        requested_frames = max(1, int(math.ceil((source_end - source_start) / max(effective_speed, 1e-6))))
        duration_seconds = float(requested_frames) / float(reference_fps)

    return CompiledSequenceItem(
        skill=step.skill,
        kind=step.kind,
        status=step.status,
        duration_seconds=duration_seconds,
        playback_mode=playback_mode,
        start_frame=0,
        end_frame_exclusive=int(requested_frames),
        source_start_frame=int(source_start),
        source_end_frame_exclusive=int(source_end),
        source_fps=source_fps,
        reference_fps=float(reference_fps),
        speed=step.speed,
        start_offset=step.start_offset,
        fallback=dict(step.fallback or {}),
        failure_reason=step.failure_reason,
        temporal_contract=temporal_contract,
    )


def _select_match(
    source_motion,
    source_item: CompiledSequenceItem,
    target_motion,
    target_item: CompiledSequenceItem,
    reference_fps: float,
) -> Dict[str, object]:
    ranked = _rank_transition_candidates(
        source_motion,
        source_item,
        target_motion,
        target_item,
        reference_fps,
    )
    passing = [item for item in ranked if not bool(item["hard_fail"])]
    return dict((passing or ranked)[0])


def _candidate_entry_remaining_frames(
    target_item: CompiledSequenceItem,
    candidate: Dict[str, object],
) -> int:
    return max(
        0,
        int(target_item.source_end_frame_exclusive) - int(candidate["selected_entry_motion_frame"]),
    )


def _filter_pruned_transition_candidates(
    *,
    pair_id: str,
    kind: str,
    ranked: List[Dict[str, object]],
    target_item: CompiledSequenceItem,
    pruned_segments: list[Dict[str, object]],
) -> List[Dict[str, object]]:
    if not ranked:
        return []
    primary_entry = int(ranked[0]["selected_entry_motion_frame"])
    valid: List[Dict[str, object]] = []
    invalid: List[Dict[str, object]] = []
    for candidate in ranked:
        remaining = _candidate_entry_remaining_frames(target_item, candidate)
        if remaining >= 2:
            valid.append(candidate)
            continue
        invalid.append(candidate)
        pruned_segments.append(
            _prune_audit_record(
                segment_id=f"{pair_id}:{kind}:entry_{int(candidate['selected_entry_motion_frame'])}",
                skill=target_item.skill,
                kind="candidate",
                source_start_frame=int(candidate["selected_entry_motion_frame"]),
                source_end_frame_exclusive=int(target_item.source_end_frame_exclusive),
                actual_frame_count=int(remaining),
                prune_reason="insufficient_reference_frames",
                task_semantics_affected=False,
                rematch_candidate=int(candidate["selected_entry_motion_frame"]),
                original_skill=target_item.skill,
                original_frame_range={
                    "start_frame": int(target_item.source_start_frame),
                    "end_frame_exclusive": int(target_item.source_end_frame_exclusive),
                },
                remaining_frame_count=int(remaining),
            )
        )
    if not valid:
        return []
    if invalid:
        valid.sort(
            key=lambda candidate: (
                max(0, primary_entry - int(candidate["selected_entry_motion_frame"])),
                float(candidate["score"]),
            )
        )
    return valid


def _bridge_source_label(bridge_spec: PlannedSkillSpec) -> str:
    return (
        "fallback_stand_clip"
        if bridge_spec.library_entry in {"stable_stand_bridge", "stand_up"}
        else "dedicated_bridge_clip"
    )


def _bridge_contract_validation(
    bridge_skill: str,
    bridge_spec: PlannedSkillSpec,
    bridge_motion,
    *,
    start_frame: Optional[int] = None,
    end_frame_exclusive: Optional[int] = None,
) -> Dict[str, object]:
    start = int(
        bridge_spec.default_start_frame if start_frame is None else start_frame
    )
    end = int(
        (bridge_spec.default_end_frame or bridge_motion.num_frames)
        if end_frame_exclusive is None
        else end_frame_exclusive
    )
    end = max(start + 1, min(end, int(bridge_motion.num_frames)))
    qvel = np.asarray(bridge_motion.qvel[start:end], dtype=np.float32)
    features = bridge_motion.features or {}
    heading_vel = np.asarray(
        features.get("root_linear_velocity_heading", bridge_motion.qvel[:, 0:3]),
        dtype=np.float32,
    )[start:end]
    root_ang_vel = np.asarray(
        features.get("root_angular_velocity", bridge_motion.qvel[:, 3:6]),
        dtype=np.float32,
    )[start:end]
    left = np.asarray(features.get("left_foot_contact", np.zeros(end)), dtype=np.float32)[start:end] > 0.5
    right = np.asarray(features.get("right_foot_contact", np.zeros(end)), dtype=np.float32)[start:end] > 0.5
    double_support = left & right
    slip_speed = np.asarray(
        [_frame_foot_slip_speed_mps(bridge_motion, idx) for idx in range(start, end)],
        dtype=np.float32,
    )
    exit_contract = dict(bridge_spec.exit_contract or {})
    tail = min(len(heading_vel), max(1, int(exit_contract.get("settled_frames", 8) or 8)))
    tail_speed = np.linalg.norm(heading_vel[-tail:, :2], axis=1)
    tail_forward = np.abs(heading_vel[-tail:, 0])
    tail_angular = np.linalg.norm(root_ang_vel[-tail:], axis=1)
    tail_slip = slip_speed[-tail:]
    velocity_threshold = float(exit_contract.get("root_linear_velocity_max", 0.12) or 0.12)
    slip_threshold = float(exit_contract.get("foot_slip_threshold", 0.10) or 0.10)

    checks: Dict[str, Dict[str, object]] = {
        "double_support_stable": {
            "value": float(np.mean(double_support[-tail:])),
            "threshold": 1.0,
            "passed": bool(np.all(double_support[-tail:])),
        },
        "foot_slip_speed_mps_ok": {
            "value": float(np.max(tail_slip)) if tail_slip.size else 0.0,
            "threshold": slip_threshold,
            "passed": bool(tail_slip.size == 0 or np.max(tail_slip) <= slip_threshold),
        },
    }
    if bridge_skill == "walk_to_double_support_stop":
        checks["root_forward_velocity_converged"] = {
            "value": float(np.max(tail_forward)) if tail_forward.size else 0.0,
            "threshold": velocity_threshold,
            "passed": bool(tail_forward.size == 0 or np.max(tail_forward) <= velocity_threshold),
        }
    elif bridge_skill == "kick_recover_to_stand":
        checks["landing_completed"] = {
            "value": float(np.mean(double_support[: min(10, len(double_support))])) if len(double_support) else 0.0,
            "threshold": "transient_to_double_support",
            "passed": bool(np.any(~double_support[: min(10, len(double_support))]) and np.all(double_support[-tail:])),
        }
        checks["angular_velocity_converged"] = {
            "value": float(np.max(tail_angular)) if tail_angular.size else 0.0,
            "threshold": 0.25,
            "passed": bool(tail_angular.size == 0 or np.max(tail_angular) <= 0.25),
        }
    else:
        checks["root_linear_velocity_converged"] = {
            "value": float(np.max(tail_speed)) if tail_speed.size else 0.0,
            "threshold": velocity_threshold,
            "passed": bool(tail_speed.size == 0 or np.max(tail_speed) <= velocity_threshold),
        }
    passed = all(bool(check["passed"]) for check in checks.values())
    return {
        "passed": bool(passed),
        "bridge_source": _bridge_source_label(bridge_spec),
        "semantically_valid": bool(passed),
        "start_frame": int(start),
        "end_frame_exclusive": int(end),
        "duration_s": float(max(1, end - start) / float(bridge_motion.fps)),
        "checks": checks,
    }


def _source_exit_temporal_quality(motion, frame_idx: int) -> Dict[str, object]:
    state = _frame_state(motion, frame_idx)
    root_speed = float(np.linalg.norm(np.asarray(state["root_local_velocity"], dtype=np.float32)[:2]))
    forward_speed = abs(float(np.asarray(state["root_local_velocity"], dtype=np.float32)[0]))
    contact_mode = str(state["contact_mode"])
    if contact_mode == "double_support":
        contact_penalty = 0.0
    elif contact_mode in {"left_support", "right_support"}:
        contact_penalty = 0.15
    else:
        contact_penalty = 0.6
    quality_penalty = (
        2.5 * forward_speed
        + 1.5 * root_speed
        + 1.5 * float(state["foot_slip_speed_mps"])
        + contact_penalty
        + 0.5 * max(abs(float(state["roll"])), abs(float(state["pitch"])))
    )
    return {
        "root_speed_mps": root_speed,
        "root_forward_speed_mps": forward_speed,
        "contact_mode": contact_mode,
        "foot_slip_speed_mps": float(state["foot_slip_speed_mps"]),
        "quality_penalty": float(quality_penalty),
    }


def _temporal_semantic_fidelity(
    *,
    active_error_s: float,
    tolerance_s: float,
    transition_duration_s: float,
    transition_budget_s: float,
    failed: bool = False,
) -> str:
    if failed:
        return "failed"
    if abs(float(active_error_s)) <= TEMPORAL_EPSILON_S and (
        float(transition_duration_s) <= float(transition_budget_s) + TEMPORAL_EPSILON_S
    ):
        return "exact"
    if float(transition_duration_s) > float(transition_budget_s) + TEMPORAL_EPSILON_S:
        return "degraded"
    if abs(float(active_error_s)) <= float(tolerance_s) + TEMPORAL_EPSILON_S:
        return "within_tolerance"
    return "degraded"


def _override_compiled_item_window(
    item: CompiledSequenceItem,
    *,
    source_start_frame: int,
    source_end_frame_exclusive: int,
) -> CompiledSequenceItem:
    source_start = int(source_start_frame)
    source_end = max(source_start + 1, int(source_end_frame_exclusive))
    requested_frames = max(
        1,
        int(
            math.ceil(
                float(source_end - source_start)
                * float(item.reference_fps)
                / max(float(item.source_fps), 1e-6)
            )
        ),
    )
    return CompiledSequenceItem(
        **{
            **item.__dict__,
            "source_start_frame": source_start,
            "source_end_frame_exclusive": source_end,
            "end_frame_exclusive": requested_frames,
            "duration_seconds": float(requested_frames) / float(item.reference_fps),
        }
    )


def _preflight_from_match(
    match: Dict[str, object],
    route: Dict[str, object],
    *,
    reanchor_yaw_only: bool,
    bridge_validation: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    route_kind = str(route["kind"])
    allow_single_support_target = bool(route.get("allow_single_support_target", False))
    raw_yaw_error = float(match["yaw_error"])
    effective_yaw_error = (
        0.0 if route_kind == "library_bridge" and reanchor_yaw_only else raw_yaw_error
    )
    yaw_threshold = (
        MAX_LIBRARY_BRIDGE_YAW_ERROR_RAD
        if route_kind == "library_bridge"
        else MAX_DIRECT_YAW_ERROR_RAD
    )
    reasons = []
    relaxed_contact_handoff = (
        route_kind == "library_bridge"
        and allow_single_support_target
        and str(match["source_contact"]) == "double_support"
        and str(match["target_contact"]) in {"left_support", "right_support", "double_support"}
    )
    if float(match["contact_mismatch"]) > 0.0 and not relaxed_contact_handoff:
        reasons.append("contact_mismatch")
    if float(match["root_height_error"]) > MAX_ROOT_HEIGHT_ERROR_M:
        reasons.append("root_height_error")
    if float(match["max_tilt"]) > MAX_TORSO_TILT_RAD:
        reasons.append("torso_tilt")
    if float(match["foot_slip_speed_mps"]) > MAX_FOOT_SLIP_SPEED_MPS:
        reasons.append("foot_slip_speed_mps")
    if float(effective_yaw_error) > yaw_threshold:
        reasons.append("yaw_error")
    if bridge_validation is not None and not bool(bridge_validation.get("passed", False)):
        reasons.append("bridge_contract_validation")
    return {
        "accepted": not reasons and route_kind != "reject",
        "tracking_mae": float(match["pose_error"]),
        "max_tilt": float(match["max_tilt"]),
        "foot_slip_speed_mps": float(match["foot_slip_speed_mps"]),
        "foot_slip_speed_threshold_mps": MAX_FOOT_SLIP_SPEED_MPS,
        "yaw_error": float(effective_yaw_error),
        "raw_yaw_error": float(raw_yaw_error),
        "yaw_threshold": yaw_threshold,
        "yaw_correction_completed": bool(raw_yaw_error <= yaw_threshold),
        "yaw_correction_source": (
            "bridge"
            if raw_yaw_error <= yaw_threshold
            else ("runtime_reanchor" if route_kind == "library_bridge" and reanchor_yaw_only else "none")
        ),
        "rejection_reason": ",".join(reasons),
    }


def _search_temporal_bridge_candidate(
    *,
    from_step: PlannedSkillStep,
    from_item: CompiledSequenceItem,
    from_motion,
    to_item: CompiledSequenceItem,
    to_motion,
    bridge_skill: str,
    bridge_spec: PlannedSkillSpec,
    bridge_motion,
    reference_fps: float,
    reason: str,
    reanchor_yaw_only: bool,
    allow_single_support_target: bool = False,
) -> Optional[Dict[str, object]]:
    contract = dict(from_item.temporal_contract or {})
    if not contract:
        return None
    transition_budget_s = float(
        contract.get("transition_budget_s") or DEFAULT_TRANSITION_BUDGET_S
    )
    tolerance_s = float(contract.get("tolerance_s") or DEFAULT_TEMPORAL_TOLERANCE_S)
    bridge_step = PlannedSkillStep(
        skill=bridge_skill,
        intent=f"bridge {from_step.skill} to {getattr(to_item, 'skill', bridge_skill)}",
        kind="bridge",
        status="ready",
    )
    bridge_item = _temporal_item(bridge_step, bridge_spec, bridge_motion, reference_fps)
    source_bridge_ranked = _rank_transition_candidates(
        from_motion,
        from_item,
        bridge_motion,
        bridge_item,
        reference_fps,
        source_tail_frames=90,
        target_head_frames=90,
    )
    bridge_target_ranked = _rank_transition_candidates(
        bridge_motion,
        bridge_item,
        to_motion,
        to_item,
        reference_fps,
        source_tail_frames=90,
        target_head_frames=90,
    )
    if allow_single_support_target:
        bridge_target_ranked = sorted(
            bridge_target_ranked,
            key=lambda item: float(item["score"])
            - (
                1.25
                if float(item["contact_mismatch"]) > 0.0
                and str(item["source_contact"]) == "double_support"
                and str(item["target_contact"]) in {"left_support", "right_support", "double_support"}
                else 0.0
            ),
        )
    source_candidates = [
        item for item in source_bridge_ranked if not bool(item["hard_fail"])
    ] or source_bridge_ranked
    target_candidates = bridge_target_ranked
    best: Optional[Dict[str, object]] = None
    for source_candidate in source_candidates[: TOP_K_TRANSITION_CANDIDATES * 2]:
        bridge_start = int(source_candidate["selected_entry_motion_frame"])
        source_quality = _source_exit_temporal_quality(
            from_motion, int(source_candidate["selected_exit_motion_frame"])
        )
        distance_from_end_frames = max(
            0, int(from_item.end_frame_exclusive) - int(source_candidate["selected_exit_frame"])
        )
        for target_candidate in target_candidates[: TOP_K_TRANSITION_CANDIDATES * 2]:
            bridge_end_exclusive = int(target_candidate["selected_exit_motion_frame"]) + 1
            if bridge_end_exclusive <= bridge_start + 1:
                continue
            validation = _bridge_contract_validation(
                bridge_skill,
                bridge_spec,
                bridge_motion,
                start_frame=bridge_start,
                end_frame_exclusive=bridge_end_exclusive,
            )
            bridge_duration_s = float(validation["duration_s"])
            budget_exceeded = bridge_duration_s > transition_budget_s + TEMPORAL_EPSILON_S
            route = {
                "kind": "library_bridge",
                "bridge_skill": bridge_skill,
                "reason": reason,
                "mode": "bridge",
                "allow_single_support_target": allow_single_support_target,
                "bridge_source": validation["bridge_source"],
                "semantically_valid": bool(validation["semantically_valid"]),
                "bridge_contract_validation": validation,
            }
            preflight = _preflight_from_match(
                target_candidate,
                route,
                reanchor_yaw_only=reanchor_yaw_only,
                bridge_validation=validation,
            )
            active_tail_frames = max(
                0, int(from_item.end_frame_exclusive) - int(source_candidate["selected_exit_frame"])
            )
            semantic_fidelity = _temporal_semantic_fidelity(
                active_error_s=0.0,
                tolerance_s=tolerance_s,
                transition_duration_s=bridge_duration_s,
                transition_budget_s=transition_budget_s,
                failed=False,
            )
            composite_score = (
                (0.0 if preflight["accepted"] else 2000.0)
                + (0.0 if bool(validation["passed"]) else 800.0)
                + (0.0 if not budget_exceeded else 300.0 + 100.0 * (bridge_duration_s - transition_budget_s))
                + 20.0 * float(source_quality["quality_penalty"])
                + 0.25 * float(source_candidate["score"])
                + 0.40 * float(target_candidate["score"])
                + 0.05 * float(distance_from_end_frames)
                + bridge_duration_s
            )
            candidate = {
                "route": route,
                "preflight": preflight,
                "source_match": dict(source_candidate),
                "target_match": dict(target_candidate),
                "bridge_item": _override_compiled_item_window(
                    bridge_item,
                    source_start_frame=bridge_start,
                    source_end_frame_exclusive=bridge_end_exclusive,
                ),
                "temporal_budget": {
                    "transition_budget_s": transition_budget_s,
                    "planned_bridge_duration_s": bridge_duration_s,
                    "bridge_budget_exceeded": bool(budget_exceeded),
                    "selected_bridge_entry_motion_frame": bridge_start,
                    "selected_bridge_exit_motion_frame": int(target_candidate["selected_exit_motion_frame"]),
                    "active_tail_frames": int(active_tail_frames),
                    "active_tail_duration_s": float(active_tail_frames) / float(reference_fps),
                    "source_exit_root_speed_mps": float(source_quality["root_speed_mps"]),
                    "source_exit_root_forward_speed_mps": float(
                        source_quality["root_forward_speed_mps"]
                    ),
                    "source_exit_contact_mode": str(source_quality["contact_mode"]),
                    "source_exit_foot_slip_speed_mps": float(
                        source_quality["foot_slip_speed_mps"]
                    ),
                    "search_window_reference_frames": 90,
                    "semantic_fidelity": semantic_fidelity,
                    "reason": (
                        "transition_budget_exceeded_after_tail_window_search"
                        if budget_exceeded
                        else "bridge_shortened_by_tail_window_search"
                    ),
                    "search_strategy": [
                        "search_source_exit_and_target_entry",
                        "extend_terminal_window_for_lower_velocity_and_stable_contact",
                        "shorten_bridge_window",
                        "shift_deceleration_into_active_walk_tail",
                        "no_safer_alternative_route_found",
                    ],
                },
                "composite_score": float(composite_score),
            }
            if best is None or candidate["composite_score"] < best["composite_score"]:
                best = candidate
    return best


def _compile_sequence_and_transitions(
    plan: StructuredTaskPlan,
    repo: Path,
    base_config: Path,
) -> tuple[list[CompiledSequenceItem], list[Dict[str, object]], Dict[str, PlannedSkillSpec], list[Dict[str, object]]]:
    reference_fps = _reference_fps(base_config)
    with open(base_config, "r", encoding="utf-8") as f:
        base = yaml.safe_load(f) or {}
    library_root = str(((base.get("skill") or {}).get("library_root")) or "assets/actions/skills")
    reanchor_yaw_only = bool(((base.get("reference_contract") or {}).get("reanchor_yaw_only")) is not False)
    repo_specs = _load_repo_skill_specs(repo)
    bridge_specs: Dict[str, PlannedSkillSpec] = {
        name: repo_specs[name]
        for name in [
            "stable_stand_bridge",
            "walk_to_double_support_stop",
            "crouch_to_stand_ready",
            "kick_recover_to_stand",
        ]
        if name in repo_specs
    }

    compiled_steps: list[CompiledSequenceItem] = []
    executable_specs = {}
    for name, planned in plan.skill_specs.items():
        registered = repo_specs.get(name)
        executable_specs[name] = (
            replace(
                planned,
                library_entry=registered.library_entry,
                library_root=registered.library_root,
                source_type=registered.source_type,
                source_config=registered.source_config,
            )
            if registered is not None
            else planned
        )
    plan.skill_specs.update(executable_specs)
    logical_transitions: list[Dict[str, object]] = []
    executable_order: list[tuple[PlannedSkillStep, CompiledSequenceItem, object]] = []
    pruned_segments: list[Dict[str, object]] = []
    requested_remaining = sum(
        1 for step in plan.sequence if step.kind == "skill" and step.status in {"ready", "generated"}
    )

    for step in plan.sequence:
        if step.status not in {"ready", "generated"}:
            compiled_steps.append(
                CompiledSequenceItem(
                    skill=step.skill,
                    kind=step.kind,
                    status=step.status,
                    duration_seconds=step.duration,
                    playback_mode="pending_generation" if step.status == "pending_generation" else "failed_generation",
                    start_frame=0,
                    end_frame_exclusive=0,
                    source_start_frame=0,
                    source_end_frame_exclusive=0,
                    source_fps=reference_fps,
                    reference_fps=reference_fps,
                    speed=step.speed,
                    start_offset=step.start_offset,
                    fallback=dict(step.fallback or {}),
                    failure_reason=step.failure_reason,
                    temporal_contract=_normalize_temporal_contract(
                        getattr(step, "temporal_contract", None),
                        duration_seconds=step.duration,
                        intent_text=_intent_text(step),
                    ),
                )
            )
            continue
        spec = plan.skill_specs[step.skill]
        motion = _load_motion_for_spec(repo, library_root, spec)
        compiled = _temporal_item(step, spec, motion, reference_fps)
        compiled_diagnostics = validate_compiled_bundle(
            [compiled],
            [],
            motion_num_frames_by_skill={compiled.skill: int(motion.num_frames)},
        )
        if compiled_diagnostics:
            if step.kind == "skill":
                requested_remaining -= 1
            compiled, audit = _prune_compiled_item(
                compiled,
                prune_reason="insufficient_reference_frames",
                active_requested_skills=requested_remaining,
            )
            audit["diagnostics"] = compiled_diagnostics
            pruned_segments.append(audit)
        compiled_steps.append(compiled)
        if compiled.status in {"ready", "generated"}:
            executable_order.append((step, compiled, motion))

    entry_hints: Dict[int, int] = {}
    for pair_index, ((from_step, from_item, from_motion), (to_step, to_item, to_motion)) in enumerate(
        zip(executable_order, executable_order[1:])
    ):
        pair = (from_step.skill, to_step.skill)
        pair_id = f"{from_step.skill}_to_{to_step.skill}"
        ranked = _rank_transition_candidates(from_motion, from_item, to_motion, to_item, reference_fps)
        ranked = _filter_pruned_transition_candidates(
            pair_id=pair_id,
            kind="direct_target",
            ranked=ranked,
            target_item=to_item,
            pruned_segments=pruned_segments,
        )
        if not ranked:
            logical_transitions.append(
                {
                    "source_skill": from_step.skill,
                    "selected_exit_frame": None,
                    "selected_exit_motion_frame": None,
                    "target_skill": to_step.skill,
                    "selected_entry_frame": None,
                    "selected_entry_motion_frame": None,
                    "source_contact": None,
                    "target_contact": None,
                    "pose_error": None,
                    "velocity_error": None,
                    "root_height_error": None,
                    "yaw_error": None,
                    "raw_yaw_error": None,
                    "foot_slip_speed_mps": None,
                    "route": {
                        "kind": "transition_rejected",
                        "reason": "insufficient_reference_frames",
                        "mode": "none",
                    },
                    "preflight": {
                        "accepted": False,
                        "rejection_reason": "insufficient_reference_frames",
                    },
                    "rejection_reason": "transition_rejected",
                    "mode": "none",
                    "num_frames": None,
                    "bridge_skill": None,
                    "interpolation_mode": "hermite",
                    "hermite_tension": 1.0,
                    "reason": "transition_rejected",
                }
            )
            pruned_segments.append(
                _prune_audit_record(
                    segment_id=f"transition_{pair_id}",
                    skill=to_step.skill,
                    kind="transition",
                    source_start_frame=int(to_item.source_start_frame),
                    source_end_frame_exclusive=int(to_item.source_end_frame_exclusive),
                    actual_frame_count=0,
                    prune_reason="transition_rejected",
                    task_semantics_affected=False,
                    original_skill=to_step.skill,
                    original_frame_range={
                        "start_frame": int(to_item.source_start_frame),
                        "end_frame_exclusive": int(to_item.source_end_frame_exclusive),
                    },
                    remaining_frame_count=0,
                )
            )
            continue
        match = dict(ranked[0])
        selected_source_match = dict(match)
        selected_target_match = dict(match)
        bridge_validation = None

        def _bridge_route(bridge_skill: str, reason: str, *, allow_single_support_target: bool = False):
            bridge_spec = bridge_specs[bridge_skill]
            bridge_motion = _load_motion_for_spec(repo, library_root, bridge_spec)
            temporal_candidate = _search_temporal_bridge_candidate(
                from_step=from_step,
                from_item=from_item,
                from_motion=from_motion,
                to_item=to_item,
                to_motion=to_motion,
                bridge_skill=bridge_skill,
                bridge_spec=bridge_spec,
                bridge_motion=bridge_motion,
                reference_fps=reference_fps,
                reason=reason,
                reanchor_yaw_only=reanchor_yaw_only,
                allow_single_support_target=allow_single_support_target,
            )
            if temporal_candidate is not None:
                route = dict(temporal_candidate["route"])
                route["temporal_budget"] = dict(temporal_candidate["temporal_budget"])
                return (
                    route,
                    dict(temporal_candidate["preflight"]),
                    dict(temporal_candidate["source_match"]),
                    dict(temporal_candidate["target_match"]),
                    temporal_candidate["bridge_item"],
                )
            bridge_step = PlannedSkillStep(
                skill=bridge_skill,
                intent=f"bridge {from_step.skill} to {to_step.skill}",
                kind="bridge",
                status="ready",
            )
            bridge_item = _temporal_item(bridge_step, bridge_spec, bridge_motion, reference_fps)
            source_bridge_ranked = _rank_transition_candidates(
                from_motion,
                from_item,
                bridge_motion,
                bridge_item,
                reference_fps,
            )
            source_bridge_match = next(
                (item for item in source_bridge_ranked if not bool(item["hard_fail"])),
                source_bridge_ranked[0],
            )
            bridge_target_ranked = _rank_transition_candidates(
                bridge_motion,
                bridge_item,
                to_motion,
                to_item,
                reference_fps,
            )
            bridge_target_ranked = _filter_pruned_transition_candidates(
                pair_id=pair_id,
                kind=f"bridge_target_{bridge_skill}",
                ranked=bridge_target_ranked,
                target_item=to_item,
                pruned_segments=pruned_segments,
            )
            if not bridge_target_ranked:
                rejected_route = {
                    "kind": "transition_rejected",
                    "reason": "insufficient_reference_frames",
                    "mode": "none",
                }
                rejected_preflight = {
                    "accepted": False,
                    "rejection_reason": "insufficient_reference_frames",
                }
                return rejected_route, rejected_preflight, dict(source_bridge_match), {}, None
            if allow_single_support_target:
                bridge_target_ranked = sorted(
                    bridge_target_ranked,
                    key=lambda item: float(item["score"])
                    - (
                        1.25
                        if float(item["contact_mismatch"]) > 0.0
                        and str(item["source_contact"]) == "double_support"
                        and str(item["target_contact"]) in {"left_support", "right_support", "double_support"}
                        else 0.0
                    ),
                )
            validation = _bridge_contract_validation(bridge_skill, bridge_spec, bridge_motion)
            route = {
                "kind": "library_bridge",
                "bridge_skill": bridge_skill,
                "reason": reason,
                "mode": "bridge",
                "allow_single_support_target": allow_single_support_target,
                "bridge_source": validation["bridge_source"],
                "semantically_valid": bool(validation["semantically_valid"]),
                "bridge_contract_validation": validation,
            }
            chosen_target = dict(bridge_target_ranked[0])
            chosen_preflight = _preflight_from_match(
                chosen_target,
                route,
                reanchor_yaw_only=reanchor_yaw_only,
                bridge_validation=validation,
            )
            for candidate in bridge_target_ranked[:TOP_K_TRANSITION_CANDIDATES]:
                candidate_preflight = _preflight_from_match(
                    candidate,
                    route,
                    reanchor_yaw_only=reanchor_yaw_only,
                    bridge_validation=validation,
                )
                chosen_target = dict(candidate)
                chosen_preflight = candidate_preflight
                if candidate_preflight["accepted"]:
                    break
            return route, chosen_preflight, dict(source_bridge_match), chosen_target, bridge_item

        route: Dict[str, object]
        preflight: Dict[str, object]
        bridge_item_override: Optional[CompiledSequenceItem] = None
        if pair == ("walk_forward", "crouch_down"):
            route, preflight, selected_source_match, selected_target_match, bridge_item_override = _bridge_route(
                "walk_to_double_support_stop",
                "walk_tail_decelerate_then_enter_crouch",
            )
        elif pair == ("kick_leg", "dance"):
            route, preflight, selected_source_match, selected_target_match, bridge_item_override = _bridge_route(
                "kick_recover_to_stand",
                "kick_recover_and_settle_before_dance",
            )
        elif pair == ("crouch_down", "kick_leg"):
            route = {
                "kind": "short_interpolation",
                "reason": "half_crouch_entry_to_kick_is_viable",
                "mode": "interpolation",
                "num_frames": 18,
                "interpolation_mode": "hermite",
                "hermite_tension": 0.6,
            }
            preflight = _preflight_from_match(
                selected_target_match,
                route,
                reanchor_yaw_only=reanchor_yaw_only,
            )
            accepted_short = False
            for candidate in ranked[:TOP_K_TRANSITION_CANDIDATES]:
                if float(candidate["root_height_error"]) > 0.12 or float(candidate["pose_error"]) > 0.55:
                    continue
                candidate_preflight = _preflight_from_match(
                    candidate,
                    route,
                    reanchor_yaw_only=reanchor_yaw_only,
                )
                selected_source_match = dict(candidate)
                selected_target_match = dict(candidate)
                preflight = candidate_preflight
                if candidate_preflight["accepted"]:
                    accepted_short = True
                    break
            if not accepted_short:
                route, preflight, selected_source_match, selected_target_match, bridge_item_override = _bridge_route(
                    "crouch_to_stand_ready",
                    "kick_requires_more_upright_ready_pose",
                    allow_single_support_target=True,
                )
        else:
            route = {
                "kind": "direct",
                "reason": "direct_pose_match",
                "mode": "interpolation",
                "num_frames": 8,
                "interpolation_mode": "hermite",
                "hermite_tension": 0.8,
            }
            preflight = _preflight_from_match(
                selected_target_match,
                route,
                reanchor_yaw_only=reanchor_yaw_only,
            )
            accepted = False
            for candidate in ranked[:TOP_K_TRANSITION_CANDIDATES]:
                if (
                    float(candidate["pose_error"]) <= MAX_DIRECT_POSE_ERROR
                    and float(candidate["velocity_error"]) <= MAX_DIRECT_VELOCITY_ERROR
                ):
                    candidate_preflight = _preflight_from_match(
                        candidate,
                        route,
                        reanchor_yaw_only=reanchor_yaw_only,
                    )
                    selected_source_match = dict(candidate)
                    selected_target_match = dict(candidate)
                    preflight = candidate_preflight
                    if candidate_preflight["accepted"]:
                        accepted = True
                        break
            if not accepted:
                route = {
                    "kind": "short_interpolation",
                    "reason": "short_interpolation_after_frame_match",
                    "mode": "interpolation",
                    "num_frames": 16,
                    "interpolation_mode": "hermite",
                    "hermite_tension": 0.7,
                }
                for candidate in ranked[:TOP_K_TRANSITION_CANDIDATES]:
                    candidate_preflight = _preflight_from_match(
                        candidate,
                        route,
                        reanchor_yaw_only=reanchor_yaw_only,
                    )
                    selected_source_match = dict(candidate)
                    selected_target_match = dict(candidate)
                    preflight = candidate_preflight
                    if candidate_preflight["accepted"]:
                        accepted = True
                        break
            if not accepted:
                route = {
                    "kind": "reject",
                    "reason": "state_mismatch_exceeds_hard_constraints",
                    "mode": "interpolation",
                    "num_frames": 24,
                    "interpolation_mode": "hermite",
                    "hermite_tension": 1.0,
                }
                preflight = _preflight_from_match(
                    selected_target_match,
                    route,
                    reanchor_yaw_only=reanchor_yaw_only,
                )
        if route["kind"] == "transition_rejected" or not selected_target_match:
            rejection_reason = str(preflight.get("rejection_reason") or route["reason"])
            logical_transitions.append(
                {
                    "source_skill": from_step.skill,
                    "selected_exit_frame": None,
                    "selected_exit_motion_frame": None,
                    "target_skill": to_step.skill,
                    "selected_entry_frame": None,
                    "selected_entry_motion_frame": None,
                    "source_contact": None,
                    "target_contact": None,
                    "pose_error": None,
                    "velocity_error": None,
                    "root_height_error": None,
                    "yaw_error": None,
                    "raw_yaw_error": None,
                    "foot_slip_speed_mps": None,
                    "route": dict(route),
                    "preflight": dict(preflight),
                    "rejection_reason": rejection_reason,
                    "mode": route["mode"],
                    "num_frames": route.get("num_frames"),
                    "bridge_skill": route.get("bridge_skill"),
                    "interpolation_mode": route.get("interpolation_mode", "hermite"),
                    "hermite_tension": float(route.get("hermite_tension", 1.0)),
                    "reason": str(route["reason"]),
                }
            )
            pruned_segments.append(
                _prune_audit_record(
                    segment_id=f"transition_{pair_id}",
                    skill=to_step.skill,
                    kind="transition",
                    source_start_frame=int(to_item.source_start_frame),
                    source_end_frame_exclusive=int(to_item.source_end_frame_exclusive),
                    actual_frame_count=0,
                    prune_reason="transition_rejected",
                    task_semantics_affected=False,
                    original_skill=to_step.skill,
                    original_frame_range={
                        "start_frame": int(to_item.source_start_frame),
                        "end_frame_exclusive": int(to_item.source_end_frame_exclusive),
                    },
                    remaining_frame_count=0,
                )
            )
            continue
        rejection_reason = "" if preflight["accepted"] else str(preflight["rejection_reason"] or route["reason"])
        entry_hints[pair_index + 1] = int(selected_target_match["selected_entry_motion_frame"])
        logical_transitions.append(
            {
                "source_skill": from_step.skill,
                "selected_exit_frame": int(selected_source_match["selected_exit_frame"]),
                "selected_exit_motion_frame": int(selected_source_match["selected_exit_motion_frame"]),
                "target_skill": to_step.skill,
                "selected_entry_frame": int(selected_target_match["selected_entry_frame"]),
                "selected_entry_motion_frame": int(selected_target_match["selected_entry_motion_frame"]),
                **(
                    {
                        "selected_bridge_entry_motion_frame": int(
                            bridge_item_override.source_start_frame
                        ),
                        "selected_bridge_exit_motion_frame": int(
                            bridge_item_override.source_end_frame_exclusive - 1
                        ),
                    }
                    if bridge_item_override is not None
                    else {}
                ),
                "source_contact": str(selected_source_match["source_contact"]),
                "target_contact": str(selected_target_match["target_contact"]),
                "pose_error": float(selected_target_match["pose_error"]),
                "velocity_error": float(selected_target_match["velocity_error"]),
                "root_height_error": float(selected_target_match["root_height_error"]),
                "yaw_error": float(preflight["yaw_error"]),
                "raw_yaw_error": float(preflight["raw_yaw_error"]),
                "foot_slip_speed_mps": float(selected_target_match["foot_slip_speed_mps"]),
                "route": {
                    "kind": route["kind"],
                    **(
                        {"bridge_skill": route["bridge_skill"]}
                        if route.get("bridge_skill")
                        else {}
                    ),
                    **(
                        {"bridge_source": route["bridge_source"]}
                        if route.get("bridge_source")
                        else {}
                    ),
                    **(
                        {"semantically_valid": bool(route.get("semantically_valid"))}
                        if route.get("semantically_valid") is not None
                        else {}
                    ),
                    **(
                        {"bridge_contract_validation": route["bridge_contract_validation"]}
                        if route.get("bridge_contract_validation") is not None
                        else {}
                    ),
                    **(
                        {"temporal_budget": route["temporal_budget"]}
                        if route.get("temporal_budget") is not None
                        else {}
                    ),
                    "yaw_correction_completed": bool(preflight["yaw_correction_completed"]),
                    "yaw_correction_source": str(preflight["yaw_correction_source"]),
                    **(
                        {"generated_bridge_id": route["generated_bridge_id"]}
                        if route.get("generated_bridge_id")
                        else {}
                    ),
                },
                "preflight": preflight,
                "rejection_reason": rejection_reason,
                "mode": route["mode"],
                "num_frames": route.get("num_frames"),
                "bridge_skill": route.get("bridge_skill"),
                "interpolation_mode": route.get("interpolation_mode", "hermite"),
                "hermite_tension": float(route.get("hermite_tension", 1.0)),
                "reason": str(route["reason"]),
            }
        )

    logical_transition_by_pair = {
        (item["source_skill"], item["target_skill"]): item for item in logical_transitions
    }
    sequence_with_bridges: list[CompiledSequenceItem] = []
    executable_count = len(executable_order)
    for index, (_, item, _) in enumerate(executable_order):
        if index in entry_hints:
            item = CompiledSequenceItem(**{**item.__dict__, "entry_frame_hint": entry_hints[index]})
        sequence_with_bridges.append(item)
        if index + 1 >= executable_count:
            continue
        next_skill = executable_order[index + 1][0].skill
        transition = logical_transition_by_pair[(item.skill, next_skill)]
        route = transition["route"]
        if route["kind"] != "library_bridge":
            continue
        bridge_spec = bridge_specs.get(route["bridge_skill"])
        if bridge_spec is None:
            continue
        bridge_motion = _load_motion_for_spec(repo, library_root, bridge_spec)
        bridge_step = PlannedSkillStep(
            skill=route["bridge_skill"],
            intent=f"bridge {item.skill} to {next_skill}",
            kind="bridge",
            status="ready",
        )
        bridge_item = _temporal_item(bridge_step, bridge_spec, bridge_motion, reference_fps)
        if transition.get("selected_bridge_entry_motion_frame") is not None:
            bridge_item = _override_compiled_item_window(
                bridge_item,
                source_start_frame=int(transition["selected_bridge_entry_motion_frame"]),
                source_end_frame_exclusive=int(transition["selected_bridge_exit_motion_frame"]) + 1,
            )
        bridge_item = CompiledSequenceItem(
            **{
                **bridge_item.__dict__,
                "bridge_for": {"from_skill": item.skill, "to_skill": next_skill},
            }
        )
        bridge_diagnostics = validate_compiled_bundle(
            [bridge_item],
            [],
            motion_num_frames_by_skill={bridge_item.skill: int(bridge_motion.num_frames)},
        )
        if bridge_diagnostics:
            pruned_segments.append(
                {
                    **_prune_audit_record(
                        segment_id=f"compile_bridge_{item.skill}_to_{next_skill}",
                        skill=bridge_item.skill,
                        kind="bridge",
                        source_start_frame=int(bridge_item.source_start_frame),
                        source_end_frame_exclusive=int(bridge_item.source_end_frame_exclusive),
                        actual_frame_count=_sequence_item_frame_count(bridge_item),
                        prune_reason="insufficient_reference_frames",
                        task_semantics_affected=False,
                        original_skill=bridge_item.skill,
                        original_frame_range={
                            "start_frame": int(bridge_item.source_start_frame),
                            "end_frame_exclusive": int(bridge_item.source_end_frame_exclusive),
                        },
                        remaining_frame_count=max(
                            0,
                            int(bridge_item.source_end_frame_exclusive) - int(bridge_item.source_start_frame),
                        ),
                    ),
                    "diagnostics": bridge_diagnostics,
                }
            )
            transition["route"] = {
                "kind": "transition_rejected",
                "reason": "insufficient_reference_frames",
                "mode": "none",
            }
            transition["preflight"] = {
                "accepted": False,
                "rejection_reason": "insufficient_reference_frames",
            }
            transition["rejection_reason"] = "insufficient_reference_frames"
            transition["mode"] = "none"
            transition["num_frames"] = None
            transition["bridge_skill"] = bridge_item.skill
            transition["reason"] = "transition_rejected"
            continue
        sequence_with_bridges.append(bridge_item)
        executable_specs.setdefault(route["bridge_skill"], bridge_spec)

    final_sequence: list[CompiledSequenceItem] = []
    executable_iter = iter(sequence_with_bridges)
    exec_only = [item for item in sequence_with_bridges if item.status in {"ready", "generated"}]
    exec_index = 0
    for item in compiled_steps:
        if item.status not in {"ready", "generated"}:
            final_sequence.append(item)
            continue
        next_exec = exec_only[exec_index]
        exec_index += 1
        final_sequence.append(next_exec)
        while exec_index < len(exec_only) and exec_only[exec_index].kind == "bridge":
            final_sequence.append(exec_only[exec_index])
            exec_index += 1

    return final_sequence, logical_transitions, executable_specs, pruned_segments


def write_task_plan_bundle(
    plan: StructuredTaskPlan,
    output_dir: Path,
    repo_root: Optional[Path] = None,
    python_executable: Optional[str] = None,
    base_config: Optional[Path] = None,
    planner_name: str = "real_llm",
    planner_kind: str = "real_llm",
    external_llm_api: bool = True,
) -> TaskPlanBundle:
    repo = Path(repo_root or Path(__file__).resolve().parents[1]).resolve()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    resolved_base_config = base_config or repo / "configs" / "harness.yaml"

    structured_plan_yaml = output / "structured_plan.yaml"
    sequence_yaml = output / "sequence.yaml"
    skills_yaml = output / "skills.yaml"
    transitions_yaml = output / "transitions.yaml"
    harness_yaml = output / "harness.yaml"
    pruned_segments_json = output / "pruned_segments.json"

    command = _runtime_command(
        repo=repo,
        python_executable=python_executable or sys.executable,
        config_path=harness_yaml,
        sequence_path=sequence_yaml,
        skills_path=skills_yaml,
        transitions_path=transitions_yaml,
    )
    compiled_sequence, compiled_transitions, compiled_specs, pruned_segments = _compile_sequence_and_transitions(
        plan,
        repo,
        resolved_base_config,
    )
    base_doc = yaml.safe_load(Path(resolved_base_config).read_text(encoding="utf-8")) or {}
    library_root = str(((base_doc.get("skill") or {}).get("library_root")) or "assets/actions/skills")
    motion_num_frames_by_skill: Dict[str, int] = {}
    active_skill_names = {item.skill for item in compiled_sequence}
    for skill_name, spec in compiled_specs.items():
        if skill_name not in active_skill_names:
            continue
        motion = _load_motion_for_spec(repo, library_root, spec)
        motion_num_frames_by_skill[str(skill_name)] = int(motion.num_frames)
    raise_bundle_validation_error(
        validate_compiled_bundle(
            compiled_sequence,
            compiled_transitions,
            motion_num_frames_by_skill=motion_num_frames_by_skill,
        )
    )

    _write_yaml(
        structured_plan_yaml,
        _structured_plan_yaml(
            plan,
            command,
            planner_name=planner_name,
            planner_kind=planner_kind,
            external_llm_api=external_llm_api,
        ),
    )
    _write_yaml(sequence_yaml, _sequence_yaml(plan, compiled_sequence))
    _write_yaml(skills_yaml, _skills_yaml(compiled_specs))
    _write_yaml(transitions_yaml, _transitions_yaml(plan, compiled_transitions))
    pruned_segments_json.write_text(
        json.dumps(
            {
                "task_id": plan.task_id,
                "count": len(pruned_segments),
                "items": pruned_segments,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _write_yaml(
        harness_yaml,
        _harness_yaml(
            repo=repo,
            output_dir=output,
            sequence_path=sequence_yaml,
            base_config=resolved_base_config,
        ),
    )
    return TaskPlanBundle(
        structured_plan_yaml=structured_plan_yaml,
        sequence_yaml=sequence_yaml,
        skills_yaml=skills_yaml,
        transitions_yaml=transitions_yaml,
        harness_yaml=harness_yaml,
        pruned_segments_json=pruned_segments_json,
        command=command,
    )


def _write_yaml(path: Path, data: Dict[str, object]) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _structured_plan_yaml(
    plan: StructuredTaskPlan,
    command: List[str],
    planner_name: str,
    planner_kind: str,
    external_llm_api: bool,
) -> Dict[str, object]:
    return {
        "schema_version": 1,
        "planner": {
            "name": planner_name,
            "kind": planner_kind,
            "external_llm_api": external_llm_api,
        },
        "task": {
            "task_id": plan.task_id,
            "input": plan.original_task,
            "normalized": plan.normalized_task,
        },
        "skill_spec_schema": {
            "required_fields": [
                "skill",
                "library_entry",
                "source_type",
                "role",
                "fps",
                "description",
            ]
        },
        "sources_required": plan.sources_required,
        "sequence": [
            _structured_plan_step_yaml(index, step, plan.skill_specs.get(step.skill))
            for index, step in enumerate(plan.sequence, start=1)
        ],
        "limitations": {
            "runtime_output": "skill_level_sequence_not_qpos",
            "items": plan.limitations,
        },
        "run_command": subprocess.list2cmdline([str(part) for part in command]),
    }


def _structured_plan_step_yaml(
    index: int,
    step: PlannedSkillStep,
    spec: Optional[PlannedSkillSpec],
) -> Dict[str, object]:
    return {
        "order": index,
        "skill": step.skill,
        "intent": step.intent,
        "kind": step.kind,
        "status": step.status,
        "library_entry": spec.library_entry if spec is not None else step.skill,
        "source_type": spec.source_type if spec is not None else "pending_generation",
        "role": spec.role if spec is not None else "unresolved",
        **({"duration": step.duration} if step.duration is not None else {}),
        **({"speed": step.speed} if step.speed is not None else {}),
        **({"start_offset": step.start_offset} if step.start_offset is not None else {}),
        **({"action_category": step.action_category} if step.action_category else {}),
        **({"constraints": step.constraints} if step.constraints else {}),
        **({"failure_reason": step.failure_reason} if step.failure_reason else {}),
        **({"temporal_contract": step.temporal_contract} if step.temporal_contract else {}),
    }


def _sequence_yaml(plan: StructuredTaskPlan, compiled_sequence: List[CompiledSequenceItem]) -> Dict[str, object]:
    sequence = []
    for step in compiled_sequence:
        item: Dict[str, object] = {
            "kind": step.kind,
            "status": step.status,
            "skill": step.skill,
            "start_frame": int(step.start_frame),
            "end_frame_exclusive": int(step.end_frame_exclusive),
            "source_start_frame": int(step.source_start_frame),
            "source_end_frame_exclusive": int(step.source_end_frame_exclusive),
            "source_fps": float(step.source_fps),
            "reference_fps": float(step.reference_fps),
            "playback_mode": step.playback_mode,
        }
        if step.duration_seconds is not None:
            item["duration_seconds"] = float(step.duration_seconds)
        if step.speed is not None:
            item["speed"] = step.speed
        if step.start_offset is not None:
            item["start_offset"] = step.start_offset
        if step.failure_reason:
            item["failure_reason"] = step.failure_reason
        if step.bridge_for:
            item["bridge_for"] = step.bridge_for
        if step.entry_frame_hint is not None:
            item["entry_frame_hint"] = int(step.entry_frame_hint)
        if step.temporal_contract:
            item["temporal_contract"] = step.temporal_contract
        if step.prune_reason:
            item["prune_reason"] = step.prune_reason
        if step.original_skill:
            item["original_skill"] = step.original_skill
        if step.original_frame_range:
            item["original_frame_range"] = step.original_frame_range
        if step.remaining_frame_count is not None:
            item["remaining_frame_count"] = int(step.remaining_frame_count)
        if step.task_semantic_impact:
            item["task_semantic_impact"] = step.task_semantic_impact
        sequence.append(item)
    return {"task_id": plan.task_id, "sequence": sequence}


def _skills_yaml(specs: Dict[str, PlannedSkillSpec]) -> Dict[str, object]:
    skills: Dict[str, object] = {}
    for action_id, spec in specs.items():
        generative = spec.source_type in {"rl", "diffusion"} and bool(spec.source_config)
        source: Dict[str, object] = {
            "source_type": spec.source_type if generative else "skill",
            "priority": 100,
            "validation": {
                "single_skill": {"status": "passed"},
                "stand_transition": {"status": "passed"},
            },
        }
        if not generative:
            source["asset_id"] = spec.library_entry
            if spec.library_root:
                source["skills_root"] = spec.library_root
        else:
            source["source_config"] = spec.source_config
            if spec.source_type == "rl":
                source["validation"]["runtime_generation"] = {"status": "passed"}
        execution = {
            "fps": float(spec.fps),
            "default_start_frame": int(spec.default_start_frame or 0),
            "default_end_frame": spec.default_end_frame,
        }
        if spec.matching_mode:
            execution["matching_mode"] = spec.matching_mode
        if spec.entry_contract:
            execution["entry_contract"] = spec.entry_contract
        if spec.exit_contract:
            execution["exit_contract"] = spec.exit_contract
        skills[action_id] = {
            "description": spec.description,
            "role": {
                "planner_visible": spec.role == "planner_resolved",
                "skill_type": "motion",
                "recovery_tag": "normal",
            },
            "sources": [source],
            "execution": execution,
            **({"alias_of": spec.alias_of} if spec.alias_of else {}),
        }
    return {"version": 2, "skills": skills}


def _transitions_yaml(plan: StructuredTaskPlan, transitions: List[Dict[str, object]]) -> Dict[str, object]:
    return {"task_id": plan.task_id, "transitions": transitions}


def _harness_yaml(
    repo: Path,
    output_dir: Path,
    sequence_path: Path,
    base_config: Path,
) -> Dict[str, object]:
    with open(base_config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config.setdefault("runtime", {})
    config["runtime"]["output_root"] = str((output_dir / "runtime").resolve())
    config.setdefault("sequence", {})
    config["sequence"]["default_task"] = _display_path(sequence_path, repo)
    config.setdefault("skill", {})
    config["skill"]["enabled"] = True
    config["skill"].setdefault("library_root", "assets/actions/skills")
    return config


def _runtime_command(
    repo: Path,
    python_executable: str,
    config_path: Path,
    sequence_path: Path,
    skills_path: Path,
    transitions_path: Path,
) -> List[str]:
    return [
        python_executable,
        "scripts/run_harness_sequence.py",
        "--config",
        _display_path(config_path, repo),
        "--sequence",
        _display_path(sequence_path, repo),
        "--skills",
        _display_path(skills_path, repo),
        "--transitions",
        _display_path(transitions_path, repo),
        "--motion-source",
        "skill",
    ]


def _display_path(path: Path, repo: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(repo).as_posix()
    except ValueError:
        return str(resolved)
