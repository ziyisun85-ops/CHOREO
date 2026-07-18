"""Fast Task Plan Agent contract validation."""
from __future__ import annotations

from task_plan.agent import TaskPlanAgent
from task_plan.planner_interface import LLMSkillStep, LLMTaskPlan
from task_plan.skill_registry import SkillRegistry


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


def main() -> None:
    registry = SkillRegistry.from_yaml("configs/skills.yaml")
    assert registry.planner_actions(), "no planner actions"
    assert registry.runtime_actions(), "no runtime actions"
    assert all(spec.recovery_tag != "recovery_only" for spec in registry.planner_actions().values())
    plan = TaskPlanAgent(_Planner(), registry).plan("walk forward")
    assert len(plan.sequence) == 1
    assert plan.sequence[0].action_id == "walk_forward"
    assert plan.sequence[0].status == "ready"
    assert not hasattr(plan.sequence[0], "asset_id")
    print(f"Task Plan validation passed: {len(registry.planner_actions())} planner actions")


if __name__ == "__main__":
    main()
