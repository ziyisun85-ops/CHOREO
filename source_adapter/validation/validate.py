"""Fast Qpos/RL/Diffusion and Skill-format validation."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile

from source_adapter.skill import load_skill, save_skill


def main() -> None:
    root = Path("assets/actions/skills")
    entries = sorted(path.parent for path in root.glob("*/metadata.yaml"))
    assert entries, "no formal Skill assets"
    for entry in entries:
        skill = load_skill(str(root), entry.name)
        assert skill.asset_id == entry.name
        assert skill.action_id
        assert skill.qpos.shape[0] == skill.qvel.shape[0]
        assert skill.qpos.shape[1] == 7 + skill.dof
        assert skill.qvel.shape[1] == 6 + skill.dof

    sample = load_skill(str(root), entries[0].name)
    with tempfile.TemporaryDirectory() as tmp:
        probe = replace(sample, name="validation_probe", asset_id=None, action_id="validation_probe")
        first = save_skill(probe, tmp)
        loaded = load_skill(tmp, first.name)
        assert loaded.asset_id == first.name
        assert loaded.action_id == "validation_probe"
    print(f"Source Adapter validation passed: {len(entries)} Skill assets")


if __name__ == "__main__":
    main()
