"""Validate MissingSkillRequest construction from planner retrieval records."""
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from middle_architecture.motion_generation.missing_skill import (
    MissingSkillRequest,
    TaskContext,
)
from task_plan.llm_planner.planner_interface import LLMSkillStep
from task_plan.llm_planner.skill_retriever import SkillRetrievalRecord


def main() -> None:
    step = LLMSkillStep(
        intent="perform a new dance",
        canonical_skill="generated_dance",
        params={"style": "in_place"},
        constraints={"must_return_to_stand": "true"},
        fallback={
            "on_missing": "invoke_motion_source_selector",
            "on_failure": "recover_to_stand",
        },
    )
    record = SkillRetrievalRecord(
        intent=step.intent,
        canonical_skill=step.canonical_skill,
        matched_skill=None,
        library_entry=None,
        match_stage="missing",
        status="missing",
        score=0.0,
        message="missing",
    )
    ctx = TaskContext(
        previous_skill="stable_stand_bridge",
        next_skill="stable_stand_bridge",
        requires_locomotion=False,
        requires_contact_change=True,
    )
    request = MissingSkillRequest.from_retrieval_record(record, step, ctx)
    assert request.intent == "perform a new dance"
    assert request.canonical_skill == "generated_dance"
    assert request.params["style"] == "in_place"
    assert request.constraints.robot == "Unitree G1"
    assert request.task_context.previous_skill == "stable_stand_bridge"
    print("MissingSkillRequest validation passed.")


if __name__ == "__main__":
    main()
