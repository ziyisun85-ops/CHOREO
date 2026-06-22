"""Validate the CHOREO LLM planner output schema."""
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task_plan.llm_planner.plan_schema import assert_valid, validate_llm_plan


VALID_PLAN = {
    "schema_version": 1,
    "task_text": "Walk over there, wave, then crouch down.",
    "planner_type": "real_llm",
    "skills": [
        {
            "intent": "walk forward",
            "canonical_skill": "walk_forward",
            "params": {"distance": "short"},
            "constraints": {
                "start_state": "stand_ready",
                "end_state": "stand_ready_or_moving",
            },
            "fallback": {
                "on_missing": "invoke_motion_source_selector",
                "on_failure": "recover_to_stand",
            },
        }
    ],
    "warnings": [],
}


def _expect_error(label, plan, expected):
    errors = validate_llm_plan(plan)
    assert any(expected in item for item in errors), (label, errors)
    print(f"{label}: expected schema error OK -> {errors[0]}")


def main() -> None:
    assert validate_llm_plan(VALID_PLAN) == []
    assert_valid(VALID_PLAN)

    malformed = dict(VALID_PLAN)
    malformed.pop("task_text")
    _expect_error("missing_task_text", malformed, "task_text")

    malformed = dict(VALID_PLAN, planner_type="rule_based")
    _expect_error("bad_planner_type", malformed, "planner_type")

    malformed = dict(VALID_PLAN, skills=[])
    _expect_error("empty_skills", malformed, "skills")

    malformed = dict(VALID_PLAN)
    malformed["skills"] = [dict(VALID_PLAN["skills"][0], params=[])]
    _expect_error("params_not_dict", malformed, "params")

    malformed = dict(VALID_PLAN)
    bad_step = dict(VALID_PLAN["skills"][0])
    bad_step["fallback"] = dict(bad_step["fallback"], on_missing="guess")
    malformed["skills"] = [bad_step]
    _expect_error("bad_on_missing", malformed, "fallback.on_missing")

    malformed = dict(VALID_PLAN)
    bad_step = dict(VALID_PLAN["skills"][0])
    bad_step["fallback"] = dict(bad_step["fallback"], on_failure="ignore")
    malformed["skills"] = [bad_step]
    _expect_error("bad_on_failure", malformed, "fallback.on_failure")

    print("LLM plan schema validation passed.")


if __name__ == "__main__":
    main()
