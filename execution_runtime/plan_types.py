"""Data-only types used by the runtime plan compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import subprocess
from typing import Dict, List, Optional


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
