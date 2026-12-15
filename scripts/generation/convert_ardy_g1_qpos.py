"""Project official ARDY G1 MuJoCo qpos onto CHOREO's GMT23 joint order."""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


GMT_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--target-xml", type=Path, default=Path("assets/robots/g1/g1.xml"))
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as source:
        native = source["qpos"].astype(np.float32)
        fps = float(source["fps"])
    joint_names = [item.get("name") for item in ET.parse(args.xml).findall(".//worldbody//joint")]
    if len(joint_names) != 29 or len(set(joint_names)) != 29:
        raise ValueError(f"Official XML must define 29 unique actuated joints, got {joint_names}")
    if native.ndim != 2 or native.shape[1] != 36 or len(native) < 100:
        raise ValueError(f"Expected at least 100 native G1 qpos frames of width 36, got {native.shape}")
    if not np.isfinite(native).all() or abs(fps - 25) > 1e-5:
        raise ValueError("Unexpected native qpos values or frame rate")
    if not set(GMT_JOINTS).issubset(joint_names):
        raise ValueError(f"Missing GMT joints: {set(GMT_JOINTS) - set(joint_names)}")
    qpos = np.empty((len(native), 30), dtype=np.float32)
    qpos[:, :3] = native[:, :3]
    qpos[:, 3:7] = native[:, [4, 5, 6, 3]]  # WXYZ to GMT XYZW.
    qpos[:, 7:] = native[:, [7 + joint_names.index(name) for name in GMT_JOINTS]]
    target_joints = {item.get("name"): item for item in ET.parse(args.target_xml).findall(".//worldbody//joint")}
    corrections = {}
    for column, name in enumerate(GMT_JOINTS, start=7):
        target = target_joints[name]
        if not target.get("range"):
            continue
        lo, hi = (float(value) for value in target.get("range").split())
        original = qpos[:, column].copy()
        qpos[:, column] = np.clip(original, lo, hi)
        delta = np.abs(original - qpos[:, column])
        if delta.max() > 0:
            corrections[name] = {"max_correction_rad": float(delta.max()),
                                 "corrected_frames": int(np.count_nonzero(delta))}
        if delta.max() > 0.1:
            raise ValueError(f"Joint {name} requires excessive correction {delta.max():.4f} rad")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, qpos=qpos, fps=np.float32(fps), robot=np.asarray("g1"),
                        joint_order=np.asarray("gmt_g1_23"), prompt=np.asarray(args.prompt),
                        source_model=np.asarray("ARDY G1 Root2D constraint generation"))
    report = {"source": str(args.input), "source_sha256": digest(args.input),
              "output": str(args.output), "output_sha256": digest(args.output),
              "xml": str(args.xml), "xml_sha256": digest(args.xml),
              "target_xml": str(args.target_xml), "target_xml_sha256": digest(args.target_xml),
              "joint_limit_corrections": corrections,
              "native_joint_count": 29, "projected_joint_count": 23,
              "frames": len(qpos), "fps": fps,
              "root_xy_displacement_m": float(np.linalg.norm(qpos[-1, :2] - qpos[0, :2])),
              "min_root_height_m": float(qpos[:, 2].min())}
    args.output.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
