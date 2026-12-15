"""Generate one MotionBricks style and export a CHOREO GMT G1 qpos NPZ."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from execution_runtime.g1_joints import JOINT_ORDERS, convert_g1_joints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--style", required=True)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw_dir = output / "_official_raw"
    cmd = [
        sys.executable, str(ROOT / "scripts/generation/generate_motionbricks_g1.py"),
        "--source", str(args.source), "--styles", args.style,
        "--seed", str(args.seed), "--frames", str(args.frames),
        "--output-dir", str(raw_dir),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    files = list(raw_dir.glob(f"{args.style}_*.npz"))
    if len(files) != 1:
        raise RuntimeError(f"expected one official {args.style} qpos file, got {len(files)}")
    with np.load(files[0]) as sample:
        qpos = np.asarray(sample["qpos"], dtype=np.float32).copy()
        fps = float(sample["fps"])
        style = str(sample["style"])
        seed = int(sample["seed"])
        revision = str(sample["revision"])
    if qpos.ndim != 2 or qpos.shape[1] != 36 or fps != 30 or style != args.style:
        raise ValueError("official qpos output has an unexpected shape, rate or style")
    xml = args.source / "motionbricks/assets/skeletons/g1/g1_29dof.xml"
    limits = {
        joint.attrib["name"]: [float(value) for value in joint.attrib["range"].split()]
        for joint in ET.parse(xml).getroot().iter("joint")
        if joint.attrib.get("name") in JOINT_ORDERS["g1_29"] and joint.attrib.get("range")
    }
    lower = np.asarray([limits[name][0] for name in JOINT_ORDERS["g1_29"]], dtype=np.float32)
    upper = np.asarray([limits[name][1] for name in JOINT_ORDERS["g1_29"]], dtype=np.float32)
    clipped = np.clip(qpos[:, 7:], lower, upper)
    correction = float(np.max(np.abs(clipped - qpos[:, 7:])))
    if correction > 0.02:
        raise ValueError(f"generated G1 joint-limit overshoot {correction:.6f} rad")
    joints23 = convert_g1_joints(clipped, "g1_29", "gmt_g1_23")
    output_qpos = np.concatenate([qpos[:, :3], qpos[:, [4, 5, 6, 3]], joints23], axis=1)
    path = output / f"motionbricks_{style}.npz"
    np.savez_compressed(
        path, qpos=output_qpos, robot="g1", joint_order="gmt_g1_23",
        root_quat_order="xyzw", fps=np.float32(fps), prompt=style.replace("_", " "),
        seed=np.int64(seed), official_revision=revision,
        joint_limit_clamp_max_rad=np.float32(correction),
        test_time_gradient_updates=np.int64(0),
    )
    print(json.dumps({"output": str(path), "style": style, "frames": len(output_qpos),
                      "fps": fps, "joint_limit_clamp_max_rad": correction}))


if __name__ == "__main__":
    main()
