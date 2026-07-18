"""Structured request object for missing Skill generation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class TaskContext:
    previous_skill: Optional[str] = None
    next_skill: Optional[str] = None
    requires_locomotion: bool = False
    requires_contact_change: bool = False


@dataclass(frozen=True)
class GenerationConstraints:
    robot: str = "Unitree G1"
    runtime: str = "CHOREO"
    must_return_to_stand: bool = True


@dataclass(frozen=True)
class MissingSkillRequest:
    intent: str
    canonical_skill: str
    params: Dict[str, Any]
    task_context: TaskContext
    constraints: GenerationConstraints
    library_matches: List[str] = field(default_factory=list)
    action_category: str = ""

    @classmethod
    def from_retrieval_record(cls, record, step, task_context: TaskContext) -> "MissingSkillRequest":
        raw_constraints = dict(getattr(step, "constraints", {}) or {})
        must_return = str(raw_constraints.get("must_return_to_stand", "true")).lower()
        return cls(
            intent=str(getattr(record, "intent", None) or getattr(step, "intent", "")),
            canonical_skill=str(
                getattr(record, "canonical_skill", None)
                or getattr(step, "canonical_skill", "")
            ),
            params=dict(getattr(step, "params", {}) or {}),
            task_context=task_context,
            action_category=str(getattr(step, "action_category", "") or ""),
            constraints=GenerationConstraints(
                must_return_to_stand=must_return not in {"false", "0", "no"}
            ),
            library_matches=(
                [str(getattr(record, "matched_skill"))]
                if getattr(record, "matched_skill", None)
                else []
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
