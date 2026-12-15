"""Validate Skill resolver availability checks and missing-entry hints."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml

from execution_runtime.skill_resolver import MissingSkillError, SkillResolver
from task_plan.skill_plan import parse_task_sequence
from task_plan.skill_registry import SkillRegistry
from execution_runtime.transition.registry import TransitionRegistry


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / "configs" / "harness.yaml"
SKILLS = REPO_ROOT / "configs" / "skills.yaml"
SEQUENCE = REPO_ROOT / "configs" / "sequences" / "demo_walk_kick_crouch_stand.yaml"
TRANSITIONS = REPO_ROOT / "configs" / "transitions.yaml"


config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
registry = SkillRegistry.from_yaml(str(SKILLS))
plan = parse_task_sequence(str(SEQUENCE))
transitions = TransitionRegistry.from_yaml(str(TRANSITIONS))

resolver = SkillResolver(
    library_root=str(REPO_ROOT / "assets/actions/skills"),
    source_config_dir=str(REPO_ROOT / "configs" / "sources"),
)
records = resolver.ensure_available(registry, plan, transitions, config)
assert records
assert {record.status for record in records} <= {"available", "generatable"}
assert "available" in {record.status for record in records}
assert "stable_stand_bridge" in {record.skill_name for record in records}
print(f"available Skill records OK: {len(records)}")

with tempfile.TemporaryDirectory() as tmp:
    empty_resolver = SkillResolver(
        library_root=tmp,
        source_config_dir=str(REPO_ROOT / "configs" / "sources"),
    )
    try:
        empty_resolver.ensure_available(registry, plan, transitions, config)
    except MissingSkillError as exc:
        text = str(exc)
        assert "Unavailable actions" in text
        assert "not found under" in text
        assert "walk_forward" in text
        print("missing asset report OK")
    else:
        raise AssertionError("expected MissingSkillError for empty library")

# rl_rollout skills without a library entry are runtime-generatable, not missing.
with tempfile.TemporaryDirectory() as tmp:
    rl_skills = Path(tmp) / "skills_rl_runtime.yaml"
    rl_skills.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "skills": {
                    "rl_runtime_probe": {
                        "role": {"planner_visible": True, "skill_type": "stabilization", "recovery_tag": "normal"},
                        "sources": [{
                            "source_type": "rl",
                            "source_config": "configs/sources/rl_rollout_gmt_stand.yaml",
                            "priority": 100,
                            "validation": {
                                "runtime_generation": {"status": "passed"},
                                "single_skill": {"status": "passed"},
                                "stand_transition": {"status": "passed"},
                            },
                        }],
                        "execution": {"fps": 50.0},
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    rl_registry = SkillRegistry.from_yaml(str(rl_skills))
    record = resolver.resolve_skill(rl_registry, "rl_runtime_probe")
    assert record.status == "generatable", record
    assert "runtime trajectory generation" in str(record.generator_hint)
    print("runtime-generatable rl_rollout record OK")

# A skill may prefer a formal Skill and fall through to an RL source when
# that formal entry is absent. The resolver selects one source; runtime remains
# unaware of the candidate list.
with tempfile.TemporaryDirectory() as tmp:
    multi_source = Path(tmp) / "skills_multi_source.yaml"
    multi_source.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "skills": {
                    "multi_source_probe": {
                        "role": {"planner_visible": True, "skill_type": "locomotion", "recovery_tag": "normal"},
                        "sources": [
                            {
                                "source_type": "skill",
                                "asset_id": "sm_missing_formal_probe",
                                "priority": 100,
                                "validation": {"single_skill": {"status": "passed"}},
                            },
                            {
                                "source_type": "rl",
                                "source_config": "configs/sources/rl_rollout_gmt_stand.yaml",
                                "priority": 90,
                                "validation": {
                                    "runtime_generation": {"status": "passed"},
                                    "single_skill": {"status": "passed"},
                                    "stand_transition": {"status": "passed"},
                                },
                            },
                        ],
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    multi_registry = SkillRegistry.from_yaml(str(multi_source))
    record = resolver.resolve_skill(multi_registry, "multi_source_probe")
    assert record.status == "generatable", record
    assert record.source_type == "rl", record
    assert record.library_entry == "multi_source_probe", record
    print("prioritized multi-source fallback to RL generation OK")

print("Skill resolver validation passed.")
