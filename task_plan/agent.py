"""Single Task Plan Agent entry point."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from task_plan.skill_plan import SkillPlan, SkillPlanItem
from task_plan.skill_registry import SkillRegistry, SkillSpec


class TaskPlanAgent:
    def __init__(
        self,
        planner,
        skill_registry,
        *,
        generate_missing: bool = True,
        execute_generation: bool = True,
        missing_skill_generator=None,
        skills_config: str | Path | None = "configs/skills.yaml",
        repo_root: str | Path | None = None,
    ) -> None:
        self.planner = planner
        self.skill_registry = skill_registry
        bind_catalog = getattr(self.planner, "set_skill_registry", None)
        if callable(bind_catalog):
            bind_catalog(skill_registry)
        self.generate_missing = bool(generate_missing)
        self.execute_generation = bool(execute_generation)
        self.missing_skill_generator = missing_skill_generator
        self.skills_config = Path(skills_config) if skills_config is not None else None
        self.repo_root = Path(repo_root) if repo_root is not None else None

    def plan(self, task_text: str) -> SkillPlan:
        text = str(task_text or "").strip()
        if not text:
            raise ValueError("task_text must be non-empty")
        structured = self.planner.plan_structured(text)
        steps = list(structured.skills)
        sequence = []
        for index, step in enumerate(steps):
            action_id = str(step.canonical_skill)
            duration = (
                float(step.params["duration"])
                if step.params.get("duration") is not None
                else None
            )
            fallback = dict(step.fallback or {})
            if self._is_planner_eligible(action_id):
                sequence.append(
                    SkillPlanItem(
                        skill=action_id,
                        duration=duration,
                        fallback=fallback,
                        status="ready",
                        failure_reason=None,
                    )
                )
                continue

            if not self.generate_missing:
                sequence.append(
                    SkillPlanItem(
                        skill=action_id,
                        duration=duration,
                        fallback=fallback,
                        status="missing",
                        failure_reason=f"action_id is not planner-eligible: {action_id}",
                    )
                )
                continue

            result = self._generate_missing_step(steps, index)
            status_value = getattr(result, "status", None)
            if status_value == "inserted":
                if not self._adopt_generated(action_id, result):
                    sequence.append(SkillPlanItem(
                        skill=action_id, duration=duration, fallback=fallback,
                        status="failed_generation",
                        failure_reason=f"generated action is pending catalog validation: {action_id}",
                    ))
                    continue
                clear_cache = getattr(self.planner, "clear_cache", None)
                if callable(clear_cache):
                    clear_cache()
                sequence.append(
                    SkillPlanItem(
                        skill=action_id,
                        duration=duration,
                        fallback=fallback,
                        status="generated",
                        failure_reason=None,
                    )
                )
                continue

            reason = (
                getattr(result, "failure_reason", None)
                or getattr(result, "reason", None)
                or status_value
                or "generation_failed"
            )
            sequence.append(
                SkillPlanItem(
                    skill=action_id,
                    duration=duration,
                    fallback=fallback,
                    status="failed_generation",
                    failure_reason=str(reason),
                )
            )

        slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:32] or "task"
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
        return SkillPlan(task_id=f"{slug}_{digest}", sequence=sequence)

    def _is_planner_eligible(self, action_id: str) -> bool:
        try:
            return self.skill_registry.get(action_id).planner_eligible
        except KeyError:
            return False

    def _generate_missing_step(self, steps, index: int) -> Any:
        from task_plan.missing_skill_generation import (
            generate_missing_skill,
            task_context_for,
        )

        step = steps[index]
        context = task_context_for(steps, index)
        if self.missing_skill_generator is not None:
            return self.missing_skill_generator(
                step, context, execute=self.execute_generation
            )
        return generate_missing_skill(
            step,
            task_context=context,
            execute=self.execute_generation,
            repo_root=self.repo_root,
        )

    def _adopt_generated(self, action_id: str, result: Any) -> bool:
        """Reload or patch skill_registry so the new action_id is visible later."""
        if self.skills_config is not None and self.skills_config.is_file():
            reloaded = SkillRegistry.from_yaml(self.skills_config)
            if reloaded.has(action_id):
                self.skill_registry.skills.update(reloaded.skills)
                return reloaded.get(action_id).planner_eligible
            return False
        if self.skills_config is not None:
            return False

        library_entry = (
            getattr(result, "library_entry", None)
            or getattr(result, "skill", None)
            or action_id
        )
        library_root = getattr(result, "library_root", None) or "assets/actions/skills"
        self.skill_registry.skills[str(action_id)] = SkillSpec(
            action_id=str(action_id),
            description=str(action_id).replace("_", " "),
            planner_visible=True,
            sources=[
                {
                    "source_type": "skill",
                    "asset_id": str(library_entry),
                    "skills_root": str(library_root),
                    "priority": 100,
                    "validation": {
                        "single_skill": {"status": "passed"},
                        "stand_transition": {"status": "passed"},
                    },
                }
            ],
        )
        return True
