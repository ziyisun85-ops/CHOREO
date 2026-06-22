"""Validate SkillMotion resolver availability checks and missing-entry hints."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml

from middle_architecture.motion_resolver import MissingSkillMotionError, SkillMotionResolver
from task_plan.skill_plan import parse_task_sequence
from task_plan.skill_registry import SkillRegistry
from middle_architecture.transition_registry import TransitionRegistry


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / "configs" / "harness.yaml"
SKILLS = REPO_ROOT / "configs" / "skills.yaml"
SEQUENCE = REPO_ROOT / "configs" / "sequences" / "demo_walk_kick_crouch_stand.yaml"
TRANSITIONS = REPO_ROOT / "configs" / "transitions.yaml"


config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
registry = SkillRegistry.from_yaml(str(SKILLS))
plan = parse_task_sequence(str(SEQUENCE))
transitions = TransitionRegistry.from_yaml(str(TRANSITIONS))

resolver = SkillMotionResolver(
    library_root=str(REPO_ROOT / "skillmotion_library"),
    source_config_dir=str(REPO_ROOT / "configs" / "sources"),
)
records = resolver.ensure_available(registry, plan, transitions, config)
assert records
assert {record.status for record in records} == {"available"}
assert "stable_stand_bridge" in {record.skill_name for record in records}
print(f"available SkillMotion records OK: {len(records)}")

with tempfile.TemporaryDirectory() as tmp:
    empty_resolver = SkillMotionResolver(
        library_root=tmp,
        source_config_dir=str(REPO_ROOT / "configs" / "sources"),
    )
    try:
        empty_resolver.ensure_available(registry, plan, transitions, config)
    except MissingSkillMotionError as exc:
        text = str(exc)
        assert "Missing SkillMotion entries" in text
        assert "convert_qpos_clips_to_skillmotion.py" in text
        assert "configs/sources/qpos_clip_import.yaml" in text.replace("\\", "/")
        print("missing-entry generator hint OK")
    else:
        raise AssertionError("expected MissingSkillMotionError for empty library")

print("SkillMotion resolver validation passed.")
