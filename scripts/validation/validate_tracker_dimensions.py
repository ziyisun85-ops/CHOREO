"""Validate configured Tracker dimensions; --real inspects the XML and checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.tracker.adapter import load_tracker_spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="load the repository checkpoint and inspect G1 XML")
    args = parser.parse_args()

    spec = load_tracker_spec(str(REPO_ROOT / "configs" / "trackers" / "gmt_g1.yaml"))
    dimensions = {
        spec.reference_joint_dimension,
        spec.policy_output_dimension,
        spec.controlled_joint_dimension,
        spec.actuator_dimension,
    }
    assert all(value > 0 for value in dimensions)
    if not args.real:
        print("Tracker dimension config contract passed (use --real for asset evidence).")
        return

    xml_path = REPO_ROOT / "assets" / "robots" / "g1" / "g1.xml"
    root = ET.parse(xml_path).getroot()
    actuator = root.find("actuator")
    actual_actuators = len(list(actuator)) if actuator is not None else 0
    assert actual_actuators == spec.actuator_dimension, (actual_actuators, spec.actuator_dimension)
    reference_widths = {
        int(np.load(path, mmap_mode="r").shape[1] - 7)
        for path in (REPO_ROOT / "assets" / "actions" / "skills").glob("*/qpos.npy")
    }
    assert reference_widths == {spec.reference_joint_dimension}, reference_widths
    tracker_config = yaml.safe_load(
        (REPO_ROOT / "configs" / "trackers" / "gmt_g1.yaml").read_text(encoding="utf-8")
    )
    assert len(tracker_config["pd_gains"]["stiffness"]) == spec.controlled_joint_dimension
    assert len(tracker_config["pd_gains"]["damping"]) == spec.controlled_joint_dimension

    import torch

    policy = torch.jit.load(
        str(REPO_ROOT / tracker_config["checkpoint"]),
        map_location="cpu",
    )
    observation_dimension = int(policy.normalizer._mean.numel())
    output = policy(torch.zeros(1, observation_dimension))
    assert observation_dimension == spec.observation_dimension
    assert tuple(output.shape) == (1, spec.policy_output_dimension)
    print(
        f"Tracker asset dimensions verified: reference={spec.reference_joint_dimension}, "
        f"observation={observation_dimension}, policy={output.shape[-1]}, "
        f"controlled={spec.controlled_joint_dimension}, actuators={actual_actuators}."
    )


if __name__ == "__main__":
    main()
