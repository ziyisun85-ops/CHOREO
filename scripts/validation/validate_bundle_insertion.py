"""Validate plan-time insertion of a generated skill into a runnable bundle.

A generated Skill spec must carry library_root so the runtime resolver
loads it from the bundle-local candidate dir, and must appear in the emitted
sequence + transitions YAML.
"""
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml
from source_adapter.skill import load_skill, save_skill

from execution_runtime.skill_resolver import SkillResolver
from execution_runtime.plan_compiler import (
    PlannedSkillSpec,
    PlannedSkillStep,
    StructuredTaskPlan,
    write_task_plan_bundle,
)
from task_plan.skill_registry import SkillRegistry


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        main_registry = SkillRegistry.from_yaml(REPO_ROOT / "configs" / "skills.yaml")
        walk_asset_id = main_registry.get("walk_forward").asset_id
        kick_asset_id = main_registry.get("kick_leg").asset_id
        assert walk_asset_id and kick_asset_id
        candidate = load_skill(str(REPO_ROOT / "assets/actions/skills"), kick_asset_id)
        # Deliberately reuse a registered canonical name. Generated refinement
        # candidates do this in production and must not be replaced by the
        # registry's older asset during bundle compilation.
        candidate.name = "kick_leg"
        candidate.action_id = "kick_leg"
        candidate.asset_id = None
        generated_path = save_skill(candidate, str(tmp_root / "generated_library"))
        curated = PlannedSkillSpec(
            skill="walk_forward", library_entry=walk_asset_id, source_type="skill",
            role="locomotion", fps=30.0, description="curated",
        )
        generated = PlannedSkillSpec(
            skill="kick_leg", library_entry=generated_path.name,
            source_type="diffusion_generated", role="generated", fps=30.0,
            description="generated candidate", library_root=str(generated_path.parent),
            generated=True,
        )
        plan = StructuredTaskPlan(
            task_id="bundle_insertion_test", original_task="walk then box",
            normalized_task="walk then box",
            sequence=[PlannedSkillStep("walk_forward", "walk forward"), PlannedSkillStep("kick_leg", "kick")],
            skill_specs={"walk_forward": curated, "kick_leg": generated},
            sources_required=["skill", "diffusion"],
        )
        bundle = write_task_plan_bundle(
            plan, output_dir=tmp_root / "bundle", repo_root=REPO_ROOT
        )

        # skills.yaml carries the generated entry's library_root + generated flag.
        registry = SkillRegistry.from_yaml(str(bundle.skills_yaml))
        spec = registry.get("kick_leg")
        assert Path(spec.library_root) == generated_path.parent, spec.library_root
        assert spec.asset_id == generated_path.name

        # Resolver loads it as available via the per-skill library_root.
        resolver = SkillResolver(library_root="not_a_real_default_root")
        record = resolver.resolve_skill(registry, "kick_leg")
        assert record.status == "available", record.message

        # The generated skill is present in the sequence + transitions.
        seq = yaml.safe_load(bundle.sequence_yaml.read_text(encoding="utf-8"))
        skills = [item["skill"] for item in seq["sequence"]]
        assert "kick_leg" in skills, skills
        trans = yaml.safe_load(bundle.transitions_yaml.read_text(encoding="utf-8"))
        pairs = [
            (
                t.get("from_skill", t.get("source_skill")),
                t.get("to_skill", t.get("target_skill")),
            )
            for t in trans["transitions"]
            if t.get("from_skill", t.get("source_skill")) and t.get("to_skill", t.get("target_skill"))
        ]
        assert ("walk_forward", "kick_leg") in pairs, pairs

    print("Bundle insertion validation passed.")


if __name__ == "__main__":
    main()
