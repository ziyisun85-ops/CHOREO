"""Shared planner interface and registry for CHOREO task planning."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Protocol


class PlannerError(ValueError):
    """Raised when a planner cannot produce a structured plan."""


@dataclass(frozen=True)
class LLMSkillStep:
    intent: str
    canonical_skill: str
    params: Dict[str, Any]
    constraints: Dict[str, str]
    fallback: Dict[str, str]
    action_category: str = ""

    def __post_init__(self) -> None:
        # Missing-skill handling belongs to planning; execution recovery does not.
        object.__setattr__(
            self,
            "fallback",
            ({"on_missing": self.fallback["on_missing"]} if "on_missing" in self.fallback else {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LLMTaskPlan:
    task_text: str
    planner_type: str
    skills: List[LLMSkillStep]
    warnings: List[str] = field(default_factory=list)
    schema_version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "task_text": self.task_text,
            "planner_type": self.planner_type,
            "skills": [step.to_dict() for step in self.skills],
            "warnings": list(self.warnings),
        }


class TaskPlanner(Protocol):
    planner_type: str

    def plan_structured(self, task_text: str) -> LLMTaskPlan:
        ...


_PLANNER_FACTORIES: Dict[str, Callable[[], TaskPlanner]] = {}
_BUILTINS_REGISTERED = False


def register_planner(name: str, factory: Callable[[], TaskPlanner]) -> None:
    if not name or not str(name).strip():
        raise PlannerError("planner name must be non-empty")
    _PLANNER_FACTORIES[str(name)] = factory


def _ensure_builtin_planners() -> None:
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return
    _BUILTINS_REGISTERED = True

    from task_plan.planner import RealLLMPlanner

    register_planner("real_llm", lambda: RealLLMPlanner(dry_run=False))


def get_planner(name: str) -> TaskPlanner:
    _ensure_builtin_planners()
    key = str(name or "").strip()
    if key not in _PLANNER_FACTORIES:
        raise PlannerError(
            f"unknown planner {name!r}; expected one of {sorted(_PLANNER_FACTORIES)}"
        )
    return _PLANNER_FACTORIES[key]()
