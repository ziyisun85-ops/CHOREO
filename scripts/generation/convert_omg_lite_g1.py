"""Convert an official OMG-Lite 38D sample to CHOREO's GMT G1 reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from execution_runtime.g1_joints import JOINT_ORDERS, convert_g1_joints  # noqa: E402


def convert(source: Path, kinematics: Path, target: Path) -> dict:
    with np.load(source, allow_pickle=False) as sample:
        qpos = np.asarray(sample["qpos_36"], dtype=np.float32)
        fps = float(sample["fps"])
        caption = str(sample["caption"])
        seed = int(sample["seed"])
    if qpos.ndim != 2 or qpos.shape[1] != 36 or len(qpos) < 2 or fps != 50 or not np.isfinite(qpos).all():
        raise ValueError("expected finite OMG-Lite G1 qpos [T,36] at 50 FPS")
    official_names = json.loads(kinematics.read_text())["joint_order"]
    if official_names != JOINT_ORDERS["g1_29"]:
        raise ValueError("official OMG-Lite G1 joint order differs from CHOREO")
    norm = np.linalg.norm(qpos[:, 3:7], axis=1)
    if np.max(np.abs(norm - 1.0)) > 0.02:
        raise ValueError("invalid OMG-Lite root quaternion")
    limits = {joint.get("name"): np.fromstring(joint.get("range", ""), sep=" ")
              for joint in ET.parse(ROOT / "assets/robots/g1/g1.xml").iter("joint")}
    joints23 = convert_g1_joints(qpos[:, 7:], "g1_29", "gmt_g1_23")
    corrections = []
    for column, name in enumerate(JOINT_ORDERS["gmt_g1_23"]):
        bound = limits.get(name)
        if bound is None or bound.shape != (2,):
            raise ValueError(f"missing GMT G1 joint limit: {name}")
        clipped = np.clip(joints23[:, column], *bound)
        corrections.append(float(np.max(np.abs(clipped - joints23[:, column]))))
        joints23[:, column] = clipped
    max_correction = max(corrections)
    if max_correction > 0.02:
        raise ValueError(f"OMG-Lite joint-limit overshoot: {max_correction:.6f} rad")
    mapped = np.concatenate((qpos[:, :3], qpos[:, [4, 5, 6, 3]] / norm[:, None], joints23), axis=1)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, qpos=mapped, fps=np.float32(fps), robot="g1",
                        joint_order="gmt_g1_23", root_quat_order="xyzw", prompt=caption,
                        source_model="OMG-Lite 38D", seed=np.int64(seed),
                        native_dof=np.int64(29), tracked_dof=np.int64(23),
                        joint_limit_clamp_max_rad=np.float32(max_correction),
                        test_time_gradient_updates=np.int64(0))
    return {"output": str(target), "frames": len(qpos), "fps": fps,
            "prompt": caption, "joint_limit_clamp_max_rad": max_correction}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--kinematics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.input, args.kinematics, args.output)))
