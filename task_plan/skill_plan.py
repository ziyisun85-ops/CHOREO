from dataclasses import dataclass
from typing import Optional

import yaml


@dataclass
class SkillPlanItem:
    skill: str
    duration: Optional[float] = None
    speed: Optional[float] = None
    start_offset: Optional[float] = None
    loopable: Optional[bool] = None
    fallback: Optional[dict] = None
    kind: str = "skill"
    status: str = "ready"
    start_frame: Optional[int] = None
    end_frame_exclusive: Optional[int] = None
    source_start_frame: Optional[int] = None
    source_end_frame_exclusive: Optional[int] = None
    source_fps: Optional[float] = None
    reference_fps: Optional[float] = None
    playback_mode: Optional[str] = None
    failure_reason: Optional[str] = None
    entry_frame_hint: Optional[int] = None
    bridge_for: Optional[dict] = None
    temporal_contract: Optional[dict] = None
    prune_reason: Optional[str] = None
    original_skill: Optional[str] = None
    original_frame_range: Optional[dict] = None
    remaining_frame_count: Optional[int] = None
    task_semantic_impact: Optional[str] = None

    @property
    def action_id(self) -> str:
        return self.skill


@dataclass
class SkillPlan:
    task_id: str
    sequence: list


def parse_task_sequence(yaml_path: str) -> SkillPlan:
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Task sequence YAML must be a mapping: {yaml_path}")
    task_id = data.get("task_id")
    if not task_id:
        raise ValueError("Task sequence requires task_id")
    raw_sequence = data.get("sequence")
    if not isinstance(raw_sequence, list) or not raw_sequence:
        raise ValueError("Task sequence requires a non-empty sequence list")

    sequence = []
    for index, item in enumerate(raw_sequence):
        if not isinstance(item, dict):
            raise ValueError(f"sequence[{index}] must be a mapping")
        skill = item.get("action_id") or item.get("skill")
        if not skill:
            raise ValueError(f"sequence[{index}] requires skill")
        kind = str(item.get("kind", "skill"))
        status = str(item.get("status", "ready"))
        duration = item.get("duration")
        if duration is not None:
            duration = float(duration)
        duration_seconds = item.get("duration_seconds")
        if duration is None and duration_seconds is not None:
            duration = float(duration_seconds)
        speed = item.get("speed")
        if speed is not None:
            speed = float(speed)
        start_offset = item.get("start_offset")
        if start_offset is not None:
            start_offset = float(start_offset)
        loopable = item.get("loopable")
        if loopable is not None:
            loopable = bool(loopable)
        fallback = item.get("fallback")
        if fallback is not None and not isinstance(fallback, dict):
            raise ValueError(f"sequence[{index}] fallback must be a mapping")
        start_frame = item.get("start_frame")
        end_frame_exclusive = item.get("end_frame_exclusive")
        source_start_frame = item.get("source_start_frame")
        source_end_frame_exclusive = item.get("source_end_frame_exclusive")
        source_fps = item.get("source_fps")
        reference_fps = item.get("reference_fps")
        playback_mode = item.get("playback_mode")
        failure_reason = item.get("failure_reason")
        entry_frame_hint = item.get("entry_frame_hint")
        bridge_for = item.get("bridge_for")
        temporal_contract = item.get("temporal_contract")
        prune_reason = item.get("prune_reason")
        original_skill = item.get("original_skill")
        original_frame_range = item.get("original_frame_range")
        remaining_frame_count = item.get("remaining_frame_count")
        task_semantic_impact = item.get("task_semantic_impact")
        sequence.append(
            SkillPlanItem(
                skill=str(skill),
                duration=duration,
                speed=speed,
                start_offset=start_offset,
                loopable=loopable,
                fallback=fallback,
                kind=kind,
                status=status,
                start_frame=int(start_frame) if start_frame is not None else None,
                end_frame_exclusive=(
                    int(end_frame_exclusive) if end_frame_exclusive is not None else None
                ),
                source_start_frame=(
                    int(source_start_frame) if source_start_frame is not None else None
                ),
                source_end_frame_exclusive=(
                    int(source_end_frame_exclusive)
                    if source_end_frame_exclusive is not None
                    else None
                ),
                source_fps=float(source_fps) if source_fps is not None else None,
                reference_fps=float(reference_fps) if reference_fps is not None else None,
                playback_mode=str(playback_mode) if playback_mode is not None else None,
                failure_reason=str(failure_reason) if failure_reason is not None else None,
                entry_frame_hint=int(entry_frame_hint) if entry_frame_hint is not None else None,
                bridge_for=dict(bridge_for) if isinstance(bridge_for, dict) else None,
                temporal_contract=(
                    dict(temporal_contract) if isinstance(temporal_contract, dict) else None
                ),
                prune_reason=str(prune_reason) if prune_reason is not None else None,
                original_skill=str(original_skill) if original_skill is not None else None,
                original_frame_range=(
                    dict(original_frame_range) if isinstance(original_frame_range, dict) else None
                ),
                remaining_frame_count=(
                    int(remaining_frame_count) if remaining_frame_count is not None else None
                ),
                task_semantic_impact=(
                    str(task_semantic_impact) if task_semantic_impact is not None else None
                ),
            )
        )

    return SkillPlan(task_id=str(task_id), sequence=sequence)
