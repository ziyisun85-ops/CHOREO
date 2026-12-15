"""Decomposition Repair Loop for the CHOREO task-planning pipeline.

When the SkillRetriever reports a (possibly compound) step as missing, reuse the
same LLM planner to decompose that step's intent into sub-steps, re-run retrieval
on the sub-steps, and — when that actually resolves something — expand the parent
into its children in place. Bounded by anti-loop guards so a single run cannot
recurse or fan out indefinitely.

This is a planner/retrieval-orchestration concern only: it produces a new
LLMTaskPlan + aligned retrieval records. Generation, runtime, and artifact writing
are unchanged downstream.
"""
from __future__ import annotations

from dataclasses import replace
import re
from typing import Any, Dict, List, Tuple

from task_plan.planner_interface import LLMSkillStep, LLMTaskPlan


def _norm(value: str) -> str:
    text = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", text)


def _equivalent(child: LLMSkillStep, parent: LLMSkillStep) -> bool:
    """A lone child that is basically the parent again -> stop (no progress)."""
    if _norm(child.intent) == _norm(parent.intent):
        return True
    c, p = _norm(child.canonical_skill), _norm(parent.canonical_skill)
    return bool(c) and c == p


def _inherit(child: LLMSkillStep, parent: LLMSkillStep) -> LLMSkillStep:
    """Carry the parent's execution semantics onto each child when expanded.

    fallback always follows the parent so its Fail semantics are preserved (a
    still-missing child hard-fails exactly as the parent would). params (timing)
    and constraints follow the parent unless the child specified its own.
    """
    return replace(
        child,
        params=dict(child.params) if child.params else dict(parent.params or {}),
        constraints=dict(child.constraints) if child.constraints else dict(parent.constraints or {}),
        fallback=dict(parent.fallback) if parent.fallback else dict(child.fallback or {}),
    )


def repair_decomposition(
    plan: LLMTaskPlan,
    records: List[Any],
    retriever: Any,
    planner: Any,
    max_passes: int = 2,
    max_substeps: int = 5,
) -> Tuple[LLMTaskPlan, List[Any], List[Dict[str, Any]]]:
    """Repair missing steps by reusing the planner to decompose + re-retrieve.

    Returns (repaired_plan, repaired_records, repair_report). The report is a list
    of per-decomposition entries (see validate_decomposition_repair.py).
    """
    report: List[Dict[str, Any]] = []
    decomposed: set = set()  # normalized intents decomposed at most once, globally

    steps, recs = _repair_steps(
        list(plan.skills), list(records), retriever, planner,
        max_passes, max_substeps, decomposed, report, pass_index=1,
    )
    repaired = LLMTaskPlan(
        task_text=plan.task_text,
        planner_type=plan.planner_type,
        skills=steps,
        warnings=list(plan.warnings),
        schema_version=plan.schema_version,
    )
    return repaired, recs, report


def _repair_steps(
    steps, records, retriever, planner, max_passes, max_substeps,
    decomposed, report, pass_index,
):
    out_steps: List[LLMSkillStep] = []
    out_records: List[Any] = []
    for step, record in zip(steps, records):
        if getattr(record, "status", None) == "available" or pass_index > max_passes:
            out_steps.append(step)
            out_records.append(record)
            continue

        norm = _norm(step.intent)
        if not norm or norm in decomposed:
            out_steps.append(step)
            out_records.append(record)
            continue
        decomposed.add(norm)

        entry = {
            "parent_intent": step.intent,
            "parent_canonical_skill": step.canonical_skill or "None",
            "pass_index": pass_index,
            "children": [],
            "replaced_parent": False,
            "reason": "",
        }

        try:
            child_plan = planner.plan_structured(step.intent)
            children = list(getattr(child_plan, "skills", []) or [])
        except Exception as exc:  # noqa: BLE001 — repair must never crash planning
            entry["reason"] = f"decomposition_failed:{type(exc).__name__}:{exc}"
            report.append(entry)
            out_steps.append(step)
            out_records.append(record)
            continue

        if not children or len(children) > max_substeps:
            entry["reason"] = (
                "no_substeps" if not children
                else f"too_many_substeps:{len(children)}>{max_substeps}"
            )
            report.append(entry)
            out_steps.append(step)
            out_records.append(record)
            continue

        if len(children) == 1 and _equivalent(children[0], step):
            entry["reason"] = "single_equivalent_child"
            report.append(entry)
            out_steps.append(step)
            out_records.append(record)
            continue

        children = [_inherit(child, step) for child in children]
        child_records = [retriever.resolve(child) for child in children]
        entry["children"] = [
            {
                "intent": c.intent,
                "canonical_skill": c.canonical_skill,
                "retrieval_status": getattr(r, "status", "unknown"),
            }
            for c, r in zip(children, child_records)
        ]

        rep_steps, rep_records = _repair_steps(
            children, child_records, retriever, planner,
            max_passes, max_substeps, decomposed, report, pass_index + 1,
        )

        if any(getattr(r, "status", None) == "available" for r in rep_records):
            entry["replaced_parent"] = True
            entry["reason"] = "Successfully decomposed and retrieved."
            report.append(entry)
            out_steps.extend(rep_steps)
            out_records.extend(rep_records)
        else:
            entry["reason"] = "no_child_retrievable"
            report.append(entry)
            out_steps.append(step)
            out_records.append(record)
    return out_steps, out_records
