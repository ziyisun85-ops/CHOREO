"""Fast Task Plan Agent contract validation."""
from __future__ import annotations

from types import SimpleNamespace

from task_plan.agent import TaskPlanAgent
from task_plan.planner_interface import LLMSkillStep, LLMTaskPlan
from task_plan.skill_registry import SkillRegistry
from execution_runtime.skill_resolver import SkillResolver


class _Planner:
    def plan_structured(self, task_text: str) -> LLMTaskPlan:
        return LLMTaskPlan(
            task_text=task_text,
            planner_type="real_llm",
            skills=[
                LLMSkillStep(
                    intent="walk forward",
                    canonical_skill="walk_forward",
                    params={},
                    constraints={},
                    fallback={"on_missing": "fail"},
                )
            ],
        )


class _MissingPlanner:
    def plan_structured(self, task_text: str) -> LLMTaskPlan:
        return LLMTaskPlan(
            task_text=task_text,
            planner_type="real_llm",
            skills=[
                LLMSkillStep(
                    intent="do a novel dance",
                    canonical_skill="novel_missing_dance",
                    params={},
                    constraints={},
                    fallback={"on_missing": "fail"},
                    action_category="full_body_expressive",
                )
            ],
        )


def _stub_inserted(step, context, *, execute=True):
    return SimpleNamespace(
        status="inserted",
        failure_reason=None,
        library_entry=str(step.canonical_skill),
        library_root="assets/actions/candidates/generated/approved",
        skill=str(step.canonical_skill),
    )


def _stub_blocked(step, context, *, execute=True):
    return SimpleNamespace(
        status="blocked",
        failure_reason="no_backend_for_test",
        library_entry=None,
        library_root=None,
        skill=str(step.canonical_skill),
    )


def main() -> None:
    registry = SkillRegistry.from_yaml("configs/skills.yaml")
    assert registry.planner_actions(), "no planner actions"
    assert registry.runtime_actions(), "no runtime actions"
    assert all(spec.recovery_tag != "recovery_only" for spec in registry.planner_actions().values())
    plan = TaskPlanAgent(_Planner(), registry, generate_missing=False).plan("walk forward")
    assert len(plan.sequence) == 1
    assert plan.sequence[0].action_id == "walk_forward"
    assert plan.sequence[0].status == "ready"
    assert not hasattr(plan.sequence[0], "asset_id")
    print(f"1. library hit stays ready ({len(registry.planner_actions())} planner actions)")

    generated = TaskPlanAgent(
        _MissingPlanner(),
        registry,
        generate_missing=True,
        execute_generation=False,
        missing_skill_generator=_stub_inserted,
        skills_config=None,
    ).plan("do a novel dance")
    assert len(generated.sequence) == 1
    assert generated.sequence[0].action_id == "novel_missing_dance"
    assert generated.sequence[0].status == "generated"
    assert generated.sequence[0].failure_reason is None
    assert not hasattr(generated.sequence[0], "asset_id")
    assert registry.has("novel_missing_dance")
    assert registry.get("novel_missing_dance").planner_eligible
    print("2. stub inserted generation marks status=generated and patches registry")

    failed = TaskPlanAgent(
        _MissingPlanner(),
        SkillRegistry.from_yaml("configs/skills.yaml"),
        generate_missing=True,
        execute_generation=False,
        missing_skill_generator=_stub_blocked,
        skills_config=None,
    ).plan("do a novel dance")
    assert len(failed.sequence) == 1
    assert failed.sequence[0].status == "failed_generation"
    assert failed.sequence[0].failure_reason == "no_backend_for_test"
    assert not hasattr(failed.sequence[0], "asset_id")
    print("3. stub blocked generation marks status=failed_generation with reason")

    disabled = TaskPlanAgent(
        _MissingPlanner(),
        SkillRegistry.from_yaml("configs/skills.yaml"),
        generate_missing=False,
    ).plan("do a novel dance")
    assert disabled.sequence[0].status == "missing"
    required = SkillResolver().required_skill_names(disabled)
    assert "novel_missing_dance" not in required
    print("4. generate_missing=False keeps status=missing")

    print("Task Plan validation passed")


if __name__ == "__main__":
    main()
