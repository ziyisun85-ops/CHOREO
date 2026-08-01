"""Validate action/robot/tracker assets and their real dimensions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task_plan.skill_registry import SkillRegistry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="load the real GMT checkpoint")
    args = parser.parse_args()

    root = Path("assets/actions/skills")
    registry = SkillRegistry.from_yaml("configs/skills.yaml")
    registry_entries = len(registry.skills)
    planner_actions = sum(spec.planner_visible for spec in registry.skills.values())
    runtime_actions = len(registry.runtime_actions())
    aliases = sum(spec.alias_of is not None for spec in registry.skills.values())
    source_less = sum(not spec.sources and not spec.alias_of for spec in registry.skills.values())
    referenced: dict[str, str] = {}
    for action_id, spec in registry.skills.items():
        if spec.alias_of:
            continue
        for source in spec.sources:
            if source.get("source_type") != "skill":
                continue
            asset_id = str(source["asset_id"])
            assert asset_id not in referenced, f"asset {asset_id} belongs to multiple actions"
            referenced[asset_id] = action_id

    assets = {}
    for metadata_path in sorted(root.glob("*/metadata.yaml")):
        metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
        assert metadata.get("schema_version") == "skill_asset_v2", metadata_path
        identity = dict(metadata.get("identity") or {})
        asset_id = str(identity.get("asset_id") or "")
        action_id = str(identity.get("action_id") or "")
        assert asset_id == metadata_path.parent.name
        assert referenced.get(asset_id) == action_id, (asset_id, action_id, referenced.get(asset_id))
        for filename in ("qpos.npy", "qvel.npy", "features.npz", "tracker_audit.json", "validation_report.json"):
            assert (metadata_path.parent / filename).exists(), metadata_path.parent / filename
        tracker_audit = json.loads(
            (metadata_path.parent / "tracker_audit.json").read_text(encoding="utf-8")
        )
        assert tracker_audit.get("identity") == {
            "asset_id": asset_id,
            "action_id": action_id,
        }
        assets[asset_id] = action_id
    assert assets and assets.keys() == referenced.keys()

    tracker = yaml.safe_load(Path("configs/trackers/gmt_g1.yaml").read_text(encoding="utf-8")) or {}
    assert tracker["robot"] == "g1"
    xml_path = Path(tracker["robot_model"])
    checkpoint = Path(tracker["checkpoint"])
    assert xml_path.exists() and checkpoint.exists()
    actuator = ET.parse(xml_path).getroot().find("actuator")
    actuator_dimension = len(list(actuator)) if actuator is not None else 0
    assert actuator_dimension == int(tracker["actuator_dimension"])

    if args.real:
        import torch

        policy = torch.jit.load(str(checkpoint), map_location="cpu")
        observation_dimension = int(policy.normalizer._mean.numel())
        output = policy(torch.zeros(1, observation_dimension))
        assert observation_dimension == int(tracker["observation_dimension"])
        assert int(output.shape[-1]) == int(tracker["policy_output_dimension"])

    print(json.dumps({
        "registry_entries": registry_entries,
        "planner_visible_actions": planner_actions,
        "runtime_callable_actions": runtime_actions,
        "alias_entries": aliases,
        "source_less_entries": source_less,
        "skillmotion_assets": len(assets),
        "actuators": actuator_dimension,
    }))


if __name__ == "__main__":
    main()
