"""Convert a validated HoloSoma G1 MuJoCo rollout into CHOREO's 23-joint qpos."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution_runtime.tracker.external import G1_23_JOINT_NAMES, G1_29_JOINT_NAMES


def convert(source: Path, target: Path, start_frame: int, policy: str) -> None:
    rows = np.loadtxt(source, delimiter=",", ndmin=2)
    if rows.shape[1] != 72 or len(rows) < start_frame + 2 or not np.isfinite(rows).all():
        raise ValueError(f"expected finite (N, 72) HoloSoma G1 rollout, got {rows.shape}")
    if not np.array_equal(rows[:, 0], np.arange(len(rows))):
        raise ValueError("rollout frame indices must be consecutive")
    native = rows[start_frame:, 1:37]
    if not np.allclose(np.linalg.norm(native[:, 3:7], axis=1), 1, atol=1e-3):
        raise ValueError("invalid root quaternion")
    joint_indices = [G1_29_JOINT_NAMES.index(name) for name in G1_23_JOINT_NAMES]
    dof = native[:, 7:][:, joint_indices]
    limits = {
        joint.get("name"): np.fromstring(joint.get("range", ""), sep=" ")
        for joint in ET.parse(ROOT / "assets/robots/g1/g1.xml").iter("joint")
    }
    for index, name in enumerate(G1_23_JOINT_NAMES):
        bound = limits.get(name)
        if bound is None or bound.shape != (2,) or (dof[:, index] < bound[0] - 1e-5).any() or (dof[:, index] > bound[1] + 1e-5).any():
            raise ValueError(f"HoloSoma rollout violates CHOREO joint range: {name}")
    qpos = np.concatenate((native[:, :3], native[:, [4, 5, 6, 3]], dof), axis=1)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        qpos=qpos.astype(np.float32),
        fps=np.float32(50),
        robot="g1",
        joint_order="gmt_g1_23",
        source_model=f"amazon-far/holosoma/{policy}_g1_29dof",
        velocity_command_mps=np.float32(0.5),
        source_joint_order=np.asarray(G1_29_JOINT_NAMES),
        dropped_joints=np.asarray([name for name in G1_29_JOINT_NAMES if name not in G1_23_JOINT_NAMES]),
    )
    print(f"{target}: {len(qpos)} frames, 50 fps, 29 to 23 joints, dx={qpos[-1, 0]-qpos[0, 0]:.3f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--start-frame", type=int, default=80)
    parser.add_argument("--policy", choices=["fastsac", "ppo"], required=True)
    args = parser.parse_args()
    convert(args.source, args.target, args.start_frame, args.policy)
