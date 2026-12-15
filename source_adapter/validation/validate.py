"""Fast Qpos/RL/Diffusion and Skill-format validation."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile

from source_adapter.skill import (
    load_skill,
    release_manifest_path,
    save_skill,
    withheld_payload_absent,
)


def main() -> None:
    root = Path("assets/actions/skills")
    entries = sorted(path.parent for path in root.glob("*/metadata.yaml"))
    assert entries, "no formal Skill assets"
    # Assets the public release ships without their motion payload (source
    # license) are listed in the release manifest; they are skipped explicitly.
    # Any other missing payload still fails inside load_skill.
    withheld = {entry for entry in entries if withheld_payload_absent(entry.name, root)}
    loadable = [entry for entry in entries if entry not in withheld]
    assert loadable, "no formal Skill asset with a shipped motion payload"
    for entry in loadable:
        skill = load_skill(str(root), entry.name)
        assert skill.asset_id == entry.name
        assert skill.action_id
        assert skill.qpos.shape[0] == skill.qvel.shape[0]
        assert skill.qpos.shape[1] == 7 + skill.dof
        assert skill.qvel.shape[1] == 6 + skill.dof

    sample = load_skill(str(root), loadable[0].name)
    with tempfile.TemporaryDirectory() as tmp:
        probe = replace(sample, name="validation_probe", asset_id=None, action_id="validation_probe")
        first = save_skill(probe, tmp)
        loaded = load_skill(tmp, first.name)
        assert loaded.asset_id == first.name
        assert loaded.action_id == "validation_probe"
    message = f"Source Adapter validation passed: {len(loadable)} Skill assets"
    if withheld:
        message += (
            f"; skipped {len(withheld)} assets whose motion payload is withheld from the "
            f"public release (source-dataset license; see {release_manifest_path(root)})"
        )
    print(message)


if __name__ == "__main__":
    main()
