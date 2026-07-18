"""Schema gate for CHOREO LLM task plans."""
from __future__ import annotations

from typing import Any, Dict, List


PLAN_SCHEMA_VERSION = 1
PLANNER_TYPES = {"real_llm"}
ON_MISSING = {"invoke_motion_source_selector", "fail"}
ON_FAILURE = {"recover_to_stand", "abort"}


class PlanSchemaError(ValueError):
    """Raised when a structured LLM task plan fails schema validation."""


def _is_dict(value: Any) -> bool:
    return isinstance(value, dict)


def validate_llm_plan(plan_dict: dict) -> List[str]:
    errors: List[str] = []
    if not isinstance(plan_dict, dict):
        return ["plan must be a mapping"]

    schema_version = int(plan_dict.get("schema_version", PLAN_SCHEMA_VERSION))
    if schema_version != PLAN_SCHEMA_VERSION:
        errors.append(
            f"schema_version must be {PLAN_SCHEMA_VERSION}, got {schema_version}"
        )

    task_text = plan_dict.get("task_text")
    if not isinstance(task_text, str) or not task_text.strip():
        errors.append("task_text must be a non-empty string")

    planner_type = plan_dict.get("planner_type")
    if planner_type not in PLANNER_TYPES:
        errors.append(
            f"planner_type must be one of {sorted(PLANNER_TYPES)}, got {planner_type!r}"
        )

    skills = plan_dict.get("skills")
    if not isinstance(skills, list) or not skills:
        errors.append("skills must be a non-empty list")
        return errors

    for index, step in enumerate(skills):
        prefix = f"skills[{index}]"
        if not isinstance(step, dict):
            errors.append(f"{prefix} must be a mapping")
            continue
        for key in ["intent", "canonical_skill"]:
            if key not in step or step[key] is None:
                errors.append(f"{prefix}.{key} is required")
            elif not isinstance(step[key], str):
                errors.append(f"{prefix}.{key} must be a string")
        if "action_category" in step and step["action_category"] is not None:
            if not isinstance(step["action_category"], str):
                errors.append(f"{prefix}.action_category must be a string")
        if not _is_dict(step.get("params")):
            errors.append(f"{prefix}.params must be a mapping")
        if not _is_dict(step.get("constraints")):
            errors.append(f"{prefix}.constraints must be a mapping")
        fallback = step.get("fallback")
        if not _is_dict(fallback):
            errors.append(f"{prefix}.fallback must be a mapping")
            continue
        on_missing = fallback.get("on_missing")
        if on_missing not in ON_MISSING:
            errors.append(
                f"{prefix}.fallback.on_missing must be one of "
                f"{sorted(ON_MISSING)}, got {on_missing!r}"
            )
        on_failure = fallback.get("on_failure")
        if on_failure is not None and on_failure not in ON_FAILURE:
            errors.append(
                f"{prefix}.fallback.on_failure must be one of "
                f"{sorted(ON_FAILURE)}, got {on_failure!r}"
            )
    return errors


def assert_valid(plan_dict: dict) -> None:
    errors = validate_llm_plan(plan_dict)
    if errors:
        raise PlanSchemaError("; ".join(errors))
