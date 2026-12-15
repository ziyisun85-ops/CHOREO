"""Validate unresolved skills remain in the lowered task plan with explicit status."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.plan_choreo_task as planner_cli
from execution_runtime.plan_compiler import PlannedSkillSpec


class _Retriever:
    def __init__(self) -> None:
        self.entries = {"stable_stand_bridge": object(), "walk_forward": object()}

    def spec_for(self, skill_name: str) -> PlannedSkillSpec:
        return SimpleNamespace(
            library_entry=skill_name,
            fps=30.0,
            description=f"{skill_name} spec",
            matching_mode=None,
            default_start_frame=0,
            default_end_frame=None,
            library_root=None,
        )


def _step(name: str, fallback=None):
    return SimpleNamespace(
        intent=name,
        params={},
        action_category="",
        constraints={},
        fallback=fallback or {},
        canonical_skill=name,
    )


def _record(status: str, matched_skill=None, source_type="skill"):
    return SimpleNamespace(status=status, matched_skill=matched_skill, source_type=source_type)


def main() -> int:
    llm_plan = SimpleNamespace(
        skills=[
            _step("walk_forward"),
            _step("missing_dance", fallback={"on_missing": "continue"}),
            _step("generated_wave", fallback={"on_missing": "continue"}),
        ]
    )
    retriever = _Retriever()
    records = [
        _record("available", matched_skill="walk_forward"),
        _record("missing"),
        _record("missing"),
    ]
    dynamic_results = {
        1: {"status": "blocked", "failure_reason": "no_backend"},
        2: {"status": "inserted", "library_entry": "generated_wave", "library_root": "assets/actions/candidates/generated/approved", "source_type": "diffusion_generated", "fps": 30.0},
    }

    lowered = planner_cli._lower_resolved_plan(
        "walk then maybe dance",
        llm_plan,
        retriever,
        records,
        dynamic_results,
    )

    assert len(lowered.sequence) == 3, lowered.sequence
    statuses = [item.status for item in lowered.sequence]
    assert statuses == ["ready", "failed_generation", "generated"], statuses
    print("1. unresolved/generated skills remain in the lowered plan with explicit status")

    missing_item = lowered.sequence[1]
    assert missing_item.skill == "missing_dance", missing_item
    assert missing_item.failure_reason == "no_backend", missing_item
    print("2. failed generation reason is preserved on the missing skill step")

    print("Task-plan missing-skill status validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
