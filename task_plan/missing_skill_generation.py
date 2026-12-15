"""Missing-skill generation helper for TaskPlanAgent and CLI planning."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence

from source_adapter.generation.dynamic_generator import (
    DynamicSkillGenerator,
    GenerationResult,
)
from source_adapter.generation.missing_skill import (
    GenerationRequest,
    MissingSkillRequest,
    TaskContext,
)
from source_adapter.generation.source_selector import RuleBasedSourceSelector


def neighbor_skill(
    steps: Sequence[Any],
    records: Optional[Sequence[Any]],
    index: int,
) -> Optional[str]:
    if index < 0 or index >= len(steps):
        return None
    if records is not None and index < len(records):
        matched = getattr(records[index], "matched_skill", None)
        if matched:
            return str(matched)
    return str(getattr(steps[index], "canonical_skill", "") or "") or None


def task_context_for(
    steps: Sequence[Any],
    index: int,
    *,
    records: Optional[Sequence[Any]] = None,
) -> TaskContext:
    """Build TaskContext with real adjacent skills and category-derived flags."""
    step = steps[index]
    category = str(getattr(step, "action_category", "") or "").strip().lower()
    intent = str(getattr(step, "intent", "") or "").lower()
    requires_locomotion = category == "locomotion" or "walk" in intent or "run" in intent
    requires_contact_change = (
        category in {"upper_body_strike", "full_body_expressive", "high_dynamics_contact"}
        or any(word in intent for word in ["jump", "kick", "dance", "box", "punch", "strike"])
    )
    return TaskContext(
        previous_skill=neighbor_skill(steps, records, index - 1),
        next_skill=neighbor_skill(steps, records, index + 1),
        requires_locomotion=requires_locomotion,
        requires_contact_change=requires_contact_change,
    )


def request_from_step(
    step: Any,
    task_context: TaskContext,
    *,
    record: Any = None,
) -> GenerationRequest:
    """Build a GenerationRequest from a planner step (optional retrieval record)."""
    if record is None:
        record = SimpleNamespace(
            intent=getattr(step, "intent", ""),
            canonical_skill=getattr(step, "canonical_skill", ""),
            matched_skill=None,
        )
    return MissingSkillRequest.from_retrieval_record(record, step, task_context)


def build_dynamic_generator(
    *,
    execute: bool,
    repo_root: str | Path | None = None,
) -> DynamicSkillGenerator:
    """Wire real auditor + registrar only when execute=True (MuJoCo-free otherwise)."""
    tracker_auditor = None
    registrar = None
    if execute:
        from source_adapter.generation.tracker_audit import gmt_tracker_audit
        from source_adapter.validation_gate import ApprovedSkillRegistrar

        root = Path(repo_root) if repo_root is not None else None

        def tracker_auditor(library_root, entry, _root=root):
            return gmt_tracker_audit(library_root, entry, repo_root=_root)

        registrar = ApprovedSkillRegistrar()
    return DynamicSkillGenerator(tracker_auditor=tracker_auditor, registrar=registrar)


def generate_missing_skill(
    step: Any,
    *,
    task_context: TaskContext,
    record: Any = None,
    execute: bool = True,
    selector: Optional[RuleBasedSourceSelector] = None,
    generator: Optional[DynamicSkillGenerator] = None,
    repo_root: str | Path | None = None,
) -> GenerationResult:
    """Select a source and run DynamicSkillGenerator for one missing planner step."""
    request = request_from_step(step, task_context, record=record)
    selector = selector or RuleBasedSourceSelector()
    decision = selector.select(request)
    dynamic = generator or build_dynamic_generator(execute=execute, repo_root=repo_root)
    return dynamic.generate_and_audit(request, decision, execute=execute)
