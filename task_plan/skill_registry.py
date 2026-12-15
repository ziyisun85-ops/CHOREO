from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from task_plan.skill_plan import SkillPlan


DEFAULT_SKILLS_ROOT = "assets/actions/skills"


def _passed(source: Dict[str, Any], check: str) -> bool:
    result = dict(source.get("validation") or {}).get(check) or {}
    return str(result.get("status") or "").lower() == "passed"


@dataclass
class SkillSpec:
    """One planner action and its ranked concrete/generative sources."""

    action_id: str
    description: str = ""
    planner_visible: bool = False
    skill_type: str = "motion"
    recovery_tag: str = "normal"
    sources: List[Dict[str, Any]] = field(default_factory=list)
    aliases: List[str] = field(default_factory=list)
    alias_of: Optional[str] = None
    default_start_frame: int = 0
    default_end_frame: Optional[int] = None
    matching_mode: Optional[str] = None
    entry_contract: Optional[Dict[str, Any]] = None
    exit_contract: Optional[Dict[str, Any]] = None
    fps: float = 30.0
    motion_file: Optional[str] = None
    purpose: str = "task"
    default_asset_id: Optional[str] = None

    @property
    def name(self) -> str:
        return self.action_id

    @property
    def asset_id(self) -> Optional[str]:
        if self.default_asset_id:
            return self.default_asset_id
        for source in self.source_candidates():
            if source["source_type"] == "skill" and source.get("asset_id"):
                return str(source["asset_id"])
        return None

    def source_candidates(self) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        for raw in self.sources:
            source = dict(raw)
            source["source_type"] = str(source.get("source_type") or "skill")
            source["priority"] = int(source.get("priority", 0) or 0)
            if source.get("asset_id") is not None:
                source["asset_id"] = str(source["asset_id"])
            if source.get("source_config") is not None:
                # Registry files are shared between Windows authoring machines
                # and Linux benchmark workers.  Forward slashes are accepted by
                # pathlib on both platforms; backslashes are only separators on
                # Windows and otherwise turn valid relative paths into literal
                # filenames on Linux.
                source["source_config"] = str(source["source_config"]).replace("\\", "/")
            if source.get("skills_root") is not None:
                source["skills_root"] = str(source["skills_root"]).replace("\\", "/")
            candidates.append(source)
        return sorted(
            candidates,
            key=lambda item: (bool(self.default_asset_id) and item.get("asset_id") == self.default_asset_id, item["priority"]),
            reverse=True,
        )

    @property
    def runtime_callable(self) -> bool:
        return any(_passed(source, "single_skill") for source in self.sources)

    @property
    def planner_eligible(self) -> bool:
        if self.purpose == "internal" or not self.planner_visible or self.recovery_tag == "recovery_only":
            return False
        return any(
            _passed(source, "single_skill") and _passed(source, "stand_transition")
            for source in self.sources
        )

    @property
    def catalog_status(self) -> str:
        if self.purpose == "internal":
            return "internal"
        return "mainline" if self.planner_eligible else "pending"

    @property
    def catalog_reason(self) -> str:
        if self.catalog_status == "internal":
            return "runtime transition or recovery helper"
        if self.planner_eligible:
            return "validated task action"
        if not self.runtime_callable:
            return "single_skill validation missing or not passed"
        if not any(_passed(s, "single_skill") and _passed(s, "stand_transition") for s in self.sources):
            return "stand_transition validation missing or not passed for the same source"
        return "planner disabled in legacy registry"

    # ponytail: old runtime fields remain read-only until every experiment script
    # is migrated; they resolve to the new asset identity and do not duplicate data.
    @property
    def library_entry(self) -> str:
        return self.asset_id or self.action_id

    @property
    def library_root(self) -> str:
        sources = self.source_candidates()
        return str(sources[0].get("skills_root") or "") if sources else ""

    @property
    def source_type(self) -> str:
        sources = self.source_candidates()
        return str(sources[0].get("source_type") or "skill") if sources else "skill"

    @property
    def source_config(self) -> Optional[str]:
        sources = self.source_candidates()
        value = sources[0].get("source_config") if sources else None
        return str(value) if value else None

class SkillRegistry:
    def __init__(self, skills: Dict[str, SkillSpec]):
        self.skills = dict(skills)

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "SkillRegistry":
        path = Path(yaml_path)
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        raw_skills = data.get("skills")
        if not isinstance(raw_skills, dict):
            raise ValueError(f"Skill registry YAML must contain a skills mapping: {path}")
        unified_catalog = int(data.get("version", 2)) >= 3

        skills: Dict[str, SkillSpec] = {}
        for action_id, raw_value in raw_skills.items():
            raw = dict(raw_value or {})
            role = dict(raw.get("role") or {})
            purpose = str(role.get("purpose") or "task")
            if purpose not in {"task", "internal"}:
                raise ValueError(f"Skill {action_id} has invalid purpose: {purpose}")
            if unified_catalog and "planner_visible" in role:
                raise ValueError(f"Skill {action_id}: version 3 uses role.purpose and validation, not planner_visible")
            execution = dict(raw.get("execution") or {})
            sources = raw.get("sources") or []
            if not isinstance(sources, list):
                raise ValueError(f"Skill {action_id} sources must be a list")
            for index, source in enumerate(sources):
                if not isinstance(source, dict):
                    raise ValueError(f"Skill {action_id} sources[{index}] must be a mapping")
                kind = str(source.get("source_type") or "skill")
                if kind == "skill" and not source.get("asset_id"):
                    raise ValueError(f"Skill {action_id} source {index} is missing asset_id")
                if kind != "skill" and not source.get("source_config"):
                    raise ValueError(f"Skill {action_id} source {index} is missing source_config")

            end = execution.get("default_end_frame")
            skills[str(action_id)] = SkillSpec(
                action_id=str(action_id),
                description=str(raw.get("description") or ""),
                planner_visible=(purpose == "task" if unified_catalog else bool(role.get("planner_visible", False))),
                purpose=purpose,
                default_asset_id=(str(execution["default_asset_id"]) if execution.get("default_asset_id") else None),
                skill_type=str(role.get("skill_type") or "motion"),
                recovery_tag=str(role.get("recovery_tag") or "normal"),
                sources=[dict(source) for source in sources],
                aliases=[str(value) for value in raw.get("aliases") or []],
                alias_of=(str(raw["alias_of"]) if raw.get("alias_of") else None),
                default_start_frame=int(execution.get("default_start_frame", 0) or 0),
                default_end_frame=(int(end) if end is not None else None),
                matching_mode=execution.get("matching_mode"),
                entry_contract=(dict(execution["entry_contract"]) if execution.get("entry_contract") else None),
                exit_contract=(dict(execution["exit_contract"]) if execution.get("exit_contract") else None),
                fps=float(execution.get("fps", 30.0) or 30.0),
            )

        for action_id, spec in list(skills.items()):
            if not spec.alias_of:
                continue
            if spec.alias_of not in skills:
                raise ValueError(f"Skill {action_id} aliases unknown action {spec.alias_of}")
            canonical = skills[spec.alias_of]
            skills[action_id] = replace(spec, sources=[dict(item) for item in canonical.sources])
        for action_id, spec in skills.items():
            if spec.default_asset_id and not any(
                source.get("asset_id") == spec.default_asset_id
                for source in spec.sources
            ):
                raise ValueError(f"Skill {action_id}: default_asset_id is not a registered source")
        return cls(skills)

    def has(self, action_id: str) -> bool:
        return action_id in self.skills

    def get(self, action_id: str) -> SkillSpec:
        if action_id not in self.skills:
            raise KeyError(f"Unknown action_id: {action_id}")
        return self.skills[action_id]

    def validate(self, skill_plan: SkillPlan) -> None:
        for item in skill_plan.sequence:
            if getattr(item, "status", "ready") in {"ready", "generated"}:
                self.get(item.skill)

    def mainline_actions(self) -> Dict[str, SkillSpec]:
        return {name: spec for name, spec in self.skills.items() if spec.planner_eligible}

    def planner_actions(self) -> Dict[str, SkillSpec]:
        return self.mainline_actions()

    def catalog(self) -> Dict[str, Any]:
        actions = {
            name: {"status": spec.catalog_status, "reason": spec.catalog_reason,
                   "description": spec.description, "default_asset_id": spec.asset_id}
            for name, spec in self.skills.items()
        }
        return {
            "mainline_action_count": len(self.mainline_actions()),
            "internal_action_count": sum(row["status"] == "internal" for row in actions.values()),
            "pending_action_count": sum(row["status"] == "pending" for row in actions.values()),
            "actions": {name: row for name, row in actions.items() if row["status"] == "mainline"},
            "internal_actions": {name: row for name, row in actions.items() if row["status"] == "internal"},
            "pending_actions": {name: row for name, row in actions.items() if row["status"] == "pending"},
        }

    def runtime_actions(self) -> Dict[str, SkillSpec]:
        return {name: spec for name, spec in self.skills.items() if spec.runtime_callable}


def load_active_planner_skills(
    curated_config: str | Path = "configs/skills.yaml",
    generated_config: str | Path | None = None,
    compatibility_config: str | Path | None = None,
) -> SkillRegistry:
    """Load the single registry and return only validated planner actions."""
    registry = SkillRegistry.from_yaml(curated_config)
    return SkillRegistry(registry.planner_actions())
