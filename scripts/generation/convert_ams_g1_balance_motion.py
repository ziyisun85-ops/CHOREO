"""Convert a trusted AMS MotionGen balance sample to CHOREO's G1 qpos layout."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution_runtime.tracker.external import G1_23_JOINT_NAMES, G1_29_JOINT_NAMES


def convert(source: Path, target: Path) -> None:
    samples = joblib.load(source)  # AMS-generated local files only; joblib is unsafe for untrusted input.
    if not isinstance(samples, dict) or len(samples) != 1:
        raise ValueError("expected one AMS balance sample")
    sample = next(iter(samples.values()))
    root = np.asarray(sample["root_trans_offset"], dtype=np.float32)
    quat = np.asarray(sample["root_rot"], dtype=np.float32)
    dof = np.asarray(sample["dof"], dtype=np.float32)
    fps = float(sample["fps"])
    if root.ndim != 2 or root.shape[1] != 3 or quat.shape != (len(root), 4) or dof.shape != (len(root), 29):
        raise ValueError(f"invalid AMS shapes: {root.shape}, {quat.shape}, {dof.shape}")
    if len(root) < 2 or fps <= 0 or not all(np.all(np.isfinite(x)) for x in (root, quat, dof)):
        raise ValueError("invalid AMS timing or nonfinite motion values")
    if not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-3):
        raise ValueError("AMS root quaternions are not unit length")
    indices = [G1_29_JOINT_NAMES.index(name) for name in G1_23_JOINT_NAMES]
    canonical_dof = dof[:, indices].copy()
    robot_xml = ET.parse(ROOT / "assets/robots/g1/g1.xml")
    limits = {
        element.get("name"): np.fromstring(element.get("range", ""), sep=" ")
        for element in robot_xml.iter("joint")
    }
    max_correction = 0.0
    corrected_values = 0
    for index, name in enumerate(G1_23_JOINT_NAMES):
        bound = limits.get(name)
        if bound is None or bound.shape != (2,):
            raise ValueError(f"missing CHOREO joint limits for {name}")
        clipped = np.clip(canonical_dof[:, index], bound[0], bound[1])
        delta = np.abs(clipped - canonical_dof[:, index])
        max_correction = max(max_correction, float(delta.max()))
        corrected_values += int(np.count_nonzero(delta))
        canonical_dof[:, index] = clipped
    if max_correction > 0.001:
        raise ValueError(f"AMS motion exceeds CHOREO joint limits by {max_correction:.6f} rad")
    qpos = np.concatenate((root, quat, canonical_dof), axis=1)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        qpos=qpos,
        fps=np.float32(fps),
        robot="g1",
        joint_order="gmt_g1_23",
        source_model="OpenDriveLab/AMS MotionGen",
        stance_leg=str(sample["stance_leg"]),
        source_joint_order=np.asarray(G1_29_JOINT_NAMES),
        dropped_joints=np.asarray([name for name in G1_29_JOINT_NAMES if name not in G1_23_JOINT_NAMES]),
        joint_limit_corrections=np.int32(corrected_values),
        max_joint_limit_correction_rad=np.float32(max_correction),
    )
    print(f"{target}: {len(root)} frames, {fps:g} fps, 29 to 23 joints, stance={sample['stance_leg']}, corrections={corrected_values}, max={max_correction:.6f} rad")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    convert(args.source, args.target)
