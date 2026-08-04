"""Validate the primary registry's motion/model/Tracker asset references."""
from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task_plan.skill_registry import SkillRegistry


registry = SkillRegistry.from_yaml(str(REPO_ROOT / "configs" / "skills.yaml"))
registry_entries = len(registry.skills)
planner_actions = sum(spec.planner_visible for spec in registry.skills.values())
runtime_actions = len(registry.runtime_actions())
aliases = sum(spec.alias_of is not None for spec in registry.skills.values())
source_less = sum(not spec.sources and not spec.alias_of for spec in registry.skills.values())
for name, spec in registry.skills.items():
    for source in spec.source_candidates():
        source_type = source["source_type"]
        if source_type == "skill":
            root = Path(source.get("skills_root") or REPO_ROOT / "assets/actions/skills")
            if not root.is_absolute():
                root = REPO_ROOT / root
            entry = root / source["asset_id"]
            assert (entry / "metadata.yaml").exists(), f"{name}: missing {entry / 'metadata.yaml'}"
        elif source_type in {"rl", "diffusion"}:
            config = Path(str(source.get("source_config") or ""))
            if not config.is_absolute():
                config = REPO_ROOT / config
            assert config.is_file(), f"{name}: missing source config {config}"
        else:
            raise AssertionError(f"{name}: unsupported top-level source type {source_type}")

required_files = {
    "metadata.yaml", "qpos.npy", "qvel.npy", "features.npz",
    "validation_report.json", "tracker_audit.json",
}
library = REPO_ROOT / "assets/actions/skills"
entries = 0
for metadata in library.glob("*/metadata.yaml"):
    entries += 1
    assert metadata.read_text(encoding="utf-8").startswith("schema_version: skill_asset_v2\n")
    missing = required_files - {path.name for path in metadata.parent.iterdir() if path.is_file()}
    assert not missing, f"{metadata.parent}: missing {sorted(missing)}"

assert entries > 0, "formal Skill library is empty"
assert (REPO_ROOT / "assets" / "robots" / "g1" / "g1.xml").is_file()
assert (REPO_ROOT / "assets" / "trackers" / "gmt_g1" / "pretrained.pt").is_file()
print(
    "Digital asset inventory passed: "
    f"registry entries={registry_entries}, "
    f"planner-visible actions={planner_actions}, "
    f"runtime-callable actions={runtime_actions}, "
    f"aliases={aliases}, source-less entries={source_less}, "
    f"SkillMotion assets={entries}."
)
