from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import yaml

from task_plan.skill_plan import SkillPlan


@dataclass
class SkillSpec:
    name: str
    library_entry: str = ""
    library_root: Optional[str] = None
    motion_file: Optional[str] = None
    default_start_frame: int = 0
    default_end_frame: Optional[int] = None
    fps: float = 30.0
    description: str = ""
    matching_mode: Optional[str] = None


class SkillRegistry:
    def __init__(self, skills):
        self.skills = dict(skills)

    @staticmethod
    def from_yaml(yaml_path: str) -> "SkillRegistry":
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict) or not isinstance(data.get("skills"), dict):
            raise ValueError(f"Skill registry YAML must contain a skills mapping: {yaml_path}")

        skills = {}
        for name, raw in data["skills"].items():
            if not isinstance(raw, dict):
                raise ValueError(f"Skill {name} spec must be a mapping")
            skills[name] = SkillSpec(
                name=str(name),
                library_entry=str(raw.get("library_entry") or name),
                library_root=(
                    str(raw["library_root"]) if raw.get("library_root") is not None else None
                ),
                motion_file=(
                    str(raw["motion_file"]) if raw.get("motion_file") is not None else None
                ),
                default_start_frame=int(raw.get("default_start_frame", 0)),
                default_end_frame=raw.get("default_end_frame"),
                fps=float(raw.get("fps", 30.0)),
                description=str(raw.get("description", "")),
                matching_mode=raw.get("matching_mode"),
            )
            if skills[name].default_end_frame is not None:
                skills[name].default_end_frame = int(skills[name].default_end_frame)
        return SkillRegistry(skills)

    def has(self, skill_name: str) -> bool:
        return skill_name in self.skills

    def get(self, skill_name: str) -> SkillSpec:
        if skill_name not in self.skills:
            raise KeyError(f"Unknown skill: {skill_name}")
        return self.skills[skill_name]

    def validate(self, skill_plan: SkillPlan) -> None:
        for item in skill_plan.sequence:
            self.get(item.skill)


def _load_yaml(path: str | Path) -> Dict:
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _specs_from_planner_config(path: str | Path) -> Dict[str, SkillSpec]:
    data = _load_yaml(path)
    default_root = data.get("library_root")
    specs: Dict[str, SkillSpec] = {}
    sections = ["core_planner_skills", "semantic_planner_skills", "skills"]
    for section in sections:
        raw_items = data.get(section) or {}
        if not isinstance(raw_items, dict):
            continue
        for name, raw in raw_items.items():
            raw = raw or {}
            specs[str(name)] = SkillSpec(
                name=str(name),
                library_entry=str(raw.get("library_entry") or name),
                library_root=(
                    str(raw.get("library_root") or default_root)
                    if raw.get("library_root") or default_root
                    else None
                ),
                default_start_frame=int(raw.get("default_start_frame", 0) or 0),
                default_end_frame=raw.get("default_end_frame"),
                fps=float(raw.get("fps", 30.0) or 30.0),
                description=str(raw.get("description", "")),
                matching_mode=raw.get("matching_mode"),
            )
            if specs[str(name)].default_end_frame is not None:
                specs[str(name)].default_end_frame = int(specs[str(name)].default_end_frame)
    return specs


def load_active_planner_skills(
    curated_config: str | Path = "configs/final_planner_skills.yaml",
    generated_config: str | Path = "configs/generated_planner_skills.yaml",
) -> SkillRegistry:
    """Merge curated and approved generated planner skills.

    Pending/rejected generated_motions directories are intentionally ignored.
    Curated entries win on name conflicts.
    """
    generated = _specs_from_planner_config(generated_config)
    curated = _specs_from_planner_config(curated_config)
    merged = dict(generated)
    merged.update(curated)
    return SkillRegistry(merged)
