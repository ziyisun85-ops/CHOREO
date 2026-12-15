"""Shared prompt-only method contract for Table 1."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping


@dataclass
class MethodExecutionResult:
    method: str
    prompt: str
    task_id: str = ""
    predicted_action_ids: list[str] = field(default_factory=list)
    executed_action_ids: list[str] = field(default_factory=list)
    asset_ids: list[str] = field(default_factory=list)
    semantic_events: list[dict[str, Any]] = field(default_factory=list)
    action_events: list[dict[str, Any]] = field(default_factory=list)
    transition_events: list[dict[str, Any]] = field(default_factory=list)
    runtime_events: list[dict[str, Any]] = field(default_factory=list)
    fall_events: list[dict[str, Any]] = field(default_factory=list)
    termination_reason: str | None = None
    simulated_time_s: float = 0.0
    wall_time_s: float = 0.0
    frame_log: list[dict[str, Any]] = field(default_factory=list)
    method_log: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LanguageToMotionMethod(ABC):
    """Gold-free adapter API; evaluation data never enters these calls."""

    @abstractmethod
    def prepare(self, config: Mapping[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def reset(self, seed: int, initial_state: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def execute_prompt(self, prompt: str) -> MethodExecutionResult:
        raise NotImplementedError
