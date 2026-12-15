"""Convert a nanoG1 host rollout CSV to CHOREO's 23-joint G1 qpos format."""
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


def convert(source: Path, target: Path) -> None:
    # native_rollout.c writes frame index, MuJoCo qpos[36] (wxyz), qvel[35].
    rows = np.loadtxt(source, delimiter=",", ndmin=2)
    if rows.shape[1] != 72 or len(rows) < 2 or not np.all(np.isfinite(rows)):
        raise ValueError(f"expected finite (N, 72) nanoG1 rollout, got {rows.shape}")
    if not np.array_equal(rows[:, 0], np.arange(len(rows))):
        raise ValueError("rollout frame indices must be consecutive from zero")
    native = rows[:, 1:37]
    if not np.allclose(np.linalg.norm(native[:, 3:7], axis=1), 1, atol=1e-3):
        raise ValueError("invalid native root quaternion")
    joint_indices = [G1_29_JOINT_NAMES.index(name) for name in G1_23_JOINT_NAMES]
    dof = native[:, 7:][:, joint_indices]
    limits = {
        joint.get("name"): np.fromstring(joint.get("range", ""), sep=" ")
        for joint in ET.parse(ROOT / "assets/robots/g1/g1.xml").iter("joint")
    }
    for index, name in enumerate(G1_23_JOINT_NAMES):
        bound = limits.get(name)
        if bound is None or bound.shape != (2,) or np.any(dof[:, index] < bound[0] - 1e-5) or np.any(dof[:, index] > bound[1] + 1e-5):
            raise ValueError(f"nanoG1 rollout violates CHOREO joint range: {name}")
    qpos = np.concatenate((native[:, :3], native[:, [4, 5, 6, 3]], dof), axis=1)
    assert qpos.shape == (len(rows), 30)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        qpos=qpos.astype(np.float32),
        fps=np.float32(50),
        robot="g1",
        joint_order="gmt_g1_23",
        source_model="kingjulio8238/nanoG1",
        velocity_command_mps=np.float32(0.5),
        source_joint_order=np.asarray(G1_29_JOINT_NAMES),
        dropped_joints=np.asarray([name for name in G1_29_JOINT_NAMES if name not in G1_23_JOINT_NAMES]),
    )
    print(f"{target}: {len(rows)} frames, 50 fps, 29 to 23 joints, dx={qpos[-1, 0]-qpos[0, 0]:.3f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    convert(args.source, args.target)
