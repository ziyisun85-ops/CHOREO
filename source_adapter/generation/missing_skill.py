"""Structured, request-driven contract for missing Skill generation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"", "false", "0", "no", "off"}
    return bool(value)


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
class GenerationRequest:
    intent: str
    canonical_skill: str
    params: Dict[str, Any]
    task_context: TaskContext
    constraints: GenerationConstraints
    library_matches: List[str] = field(default_factory=list)
    action_category: str = ""
    motion_semantics: str = ""
    semantic_category: str = ""
    input_conditions: Dict[str, Any] = field(default_factory=dict)
    requested_duration_s: Optional[float] = None
    cycle_count: Optional[int] = None
    target_angle_deg: Optional[float] = None
    complete_event: bool = False
    max_duration_s: Optional[float] = None
    seed: int = 10

    def __post_init__(self) -> None:
        modes = [
            self.requested_duration_s is not None,
            self.cycle_count is not None,
            self.target_angle_deg is not None,
            bool(self.complete_event),
        ]
        if sum(modes) != 1:
            raise ValueError(
                "GenerationRequest requires exactly one of requested_duration_s, "
                "cycle_count, target_angle_deg, or complete_event"
            )
        if self.requested_duration_s is not None and self.requested_duration_s <= 0:
            raise ValueError("requested_duration_s must be positive")
        if self.cycle_count is not None and self.cycle_count <= 0:
            raise ValueError("cycle_count must be positive")
        if self.target_angle_deg is not None and self.target_angle_deg == 0:
            raise ValueError("target_angle_deg must be non-zero")
        if self.max_duration_s is not None and self.max_duration_s <= 0:
            raise ValueError("max_duration_s must be positive")
        if not str(self.motion_semantics or self.canonical_skill or self.intent).strip():
            raise ValueError("motion_semantics, canonical_skill, or intent is required")

    @property
    def completion_mode(self) -> str:
        if self.requested_duration_s is not None:
            return "duration"
        if self.cycle_count is not None:
            return "cycle_count"
        if self.target_angle_deg is not None:
            return "target_angle"
        return "complete_event"

    @classmethod
    def from_retrieval_record(cls, record, step, task_context: TaskContext) -> "GenerationRequest":
        raw_constraints = dict(getattr(step, "constraints", {}) or {})
        params = dict(getattr(step, "params", {}) or {})
        must_return = str(raw_constraints.get("must_return_to_stand", "true")).lower()
        duration = params.get("requested_duration_s", params.get("duration_seconds"))
        cycles = params.get("cycle_count")
        angle = params.get("target_angle_deg", params.get("angle_degrees"))
        explicit_event = params.get("complete_event")
        if duration is None and cycles is None and angle is None and explicit_event is None:
            # Existing planner steps describe complete primitives; the factory makes
            # that legacy contract explicit before constructing the strict object.
            explicit_event = True
        contract_keys = {
            "requested_duration_s", "duration_seconds", "cycle_count",
            "target_angle_deg", "angle_degrees", "complete_event", "seed",
            "max_duration_s", "motion_semantics",
        }
        return cls(
            intent=str(getattr(record, "intent", None) or getattr(step, "intent", "")),
            canonical_skill=str(
                getattr(record, "canonical_skill", None)
                or getattr(step, "canonical_skill", "")
            ),
            params=params,
            task_context=task_context,
            action_category=str(getattr(step, "action_category", "") or ""),
            motion_semantics=str(
                params.get("motion_semantics")
                or getattr(record, "canonical_skill", None)
                or getattr(step, "canonical_skill", "")
                or getattr(step, "intent", "")
            ),
            semantic_category=str(getattr(step, "action_category", "") or ""),
            input_conditions={
                str(key): value for key, value in params.items() if key not in contract_keys
            },
            requested_duration_s=float(duration) if duration is not None else None,
            cycle_count=int(cycles) if cycles is not None else None,
            target_angle_deg=float(angle) if angle is not None else None,
            complete_event=_as_bool(explicit_event) if explicit_event is not None else False,
            max_duration_s=(
                float(params["max_duration_s"])
                if params.get("max_duration_s") is not None
                else None
            ),
            seed=int(params.get("seed", 10)),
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


# Backward-compatible import name; construction now enforces a real contract.
MissingSkillRequest = GenerationRequest
