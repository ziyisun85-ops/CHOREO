"""Aggregate the small, offline Task Plan Agent checks."""
from pathlib import Path

from _validation_group import run_group


REPO_ROOT = Path(__file__).resolve().parents[2]
VALIDATORS = [
    ["scripts/validation/validate_llm_plan_schema.py"],
    ["scripts/validation/validate_real_llm_planner_live_interface.py"],
    ["scripts/validation/validate_skill_retriever.py"],
    ["scripts/validation/validate_decomposition_repair.py"],
    ["scripts/validation/validate_task_plan_finishing.py"],
    ["scripts/validation/validate_task_plan_missing_skill_status.py"],
    ["scripts/validation/validate_bundle_insertion.py"],
]


if __name__ == "__main__":
    run_group(
        REPO_ROOT,
        VALIDATORS,
        [REPO_ROOT / "configs", REPO_ROOT / "assets/actions/skills"],
    )
    print("Task Plan Agent validation passed.")
