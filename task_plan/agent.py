"""Single Task Plan Agent entry point."""
from __future__ import annotations

import hashlib
import re

from task_plan.skill_plan import SkillPlan, SkillPlanItem


class TaskPlanAgent:
    def __init__(self, planner, skill_registry) -> None:
        self.planner = planner
        self.skill_registry = skill_registry

    def plan(self, task_text: str) -> SkillPlan:
        text = str(task_text or "").strip()
        if not text:
            raise ValueError("task_text must be non-empty")
        structured = self.planner.plan_structured(text)
        sequence = []
        for step in structured.skills:
            action_id = str(step.canonical_skill)
            registered = self.skill_registry.has(action_id)
            eligible = registered and self.skill_registry.get(action_id).planner_eligible
            sequence.append(
                SkillPlanItem(
                    skill=action_id,
                    duration=(float(step.params["duration"]) if step.params.get("duration") is not None else None),
                    fallback=dict(step.fallback or {}),
                    status="ready" if eligible else "missing",
                    failure_reason=(None if eligible else f"action_id is not planner-eligible: {action_id}"),
                )
            )
        slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:32] or "task"
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
        return SkillPlan(task_id=f"{slug}_{digest}", sequence=sequence)
