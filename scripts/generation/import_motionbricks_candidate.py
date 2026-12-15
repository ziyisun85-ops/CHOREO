"""Convert an official MotionBricks qpos sample into an isolated G1 SkillMotion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from execution_runtime.g1_joints import JOINT_ORDERS, convert_g1_joints
from source_adapter.diffusion.diffusion_formats import CanonicalRobotMotion
from source_adapter.qpos.robot_motion_normalizer import RobotMotionNormalizer, RobotMotionNormalizerConfig
from source_adapter.skill import save_skill


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--official-xml", type=Path, required=True)
    parser.add_argument("--joint-order", choices=["g1_29", "gmt_g1_23"], required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--skill-name", required=True)
    parser.add_argument("--clamp-small-limit-overshoot", action="store_true")
    args = parser.parse_args()
    root = ET.parse(args.official_xml).getroot()
    source_names = [j.attrib["name"] for j in root.find("worldbody").findall(".//joint")]
    if source_names != JOINT_ORDERS["g1_29"]:
        raise ValueError("official G1 qpos joint order differs from CHOREO's named 29 joints")
    with np.load(args.input) as sample:
        raw = np.asarray(sample["qpos"], dtype=np.float32)
        fps = float(sample["fps"])
        style = str(sample["style"])
        revision = str(sample["revision"])
        checkpoint_sha256 = json.loads(str(sample["checkpoint_sha256"]))
        seed = int(sample["seed"])
    if raw.ndim != 2 or raw.shape[1] != 36 or fps != 30 or not np.isfinite(raw).all():
        raise ValueError("official G1 sample must be finite 30 FPS 36D qpos")
    limits_xml = args.official_xml.with_name("g1_29dof.xml")
    limits = {
        joint.attrib["name"]: np.array([float(v) for v in joint.attrib["range"].split()])
        for joint in ET.parse(limits_xml).getroot().iter("joint")
        if joint.attrib.get("name") in JOINT_ORDERS["g1_29"] and joint.attrib.get("range")
    }
    lower = np.array([limits[name][0] for name in JOINT_ORDERS["g1_29"]], dtype=np.float32)
    upper = np.array([limits[name][1] for name in JOINT_ORDERS["g1_29"]], dtype=np.float32)
    clipped = np.clip(raw[:, 7:], lower, upper)
    max_correction = float(np.max(np.abs(clipped - raw[:, 7:])))
    if max_correction > 0:
        if not args.clamp_small_limit_overshoot or max_correction > 0.02:
            raise ValueError(f"official G1 joint-limit overshoot {max_correction:.6f} rad")
        raw[:, 7:] = clipped
    joints = convert_g1_joints(raw[:, 7:], "g1_29", args.joint_order)
    qpos = np.concatenate([raw[:, :3], raw[:, [4, 5, 6, 3]], joints], axis=1)
    canonical = CanonicalRobotMotion(
        motion_type="robot_qpos", fps=fps, num_frames=len(qpos),
        source_path=str(args.input.resolve()), source_model="MotionBricks",
        prompt=style.replace("_", " "), robot="g1", qpos=qpos,
        joint_order=args.joint_order, root_quat_order="xyzw",
        metadata={
            "official_repository": "https://github.com/NVlabs/GR00T-WholeBodyControl",
            "official_commit": revision, "official_xml": str(args.official_xml.resolve()),
            "checkpoint_sha256": checkpoint_sha256, "conditioning_style": style,
            "seed": seed, "native_representation": "MuJoCo qpos 36D, G1 29 joints",
            "joint_limit_clamp_max_rad": max_correction,
            "test_time_gradient_updates": 0,
        },
    )
    config = RobotMotionNormalizerConfig(
        dof=len(JOINT_ORDERS[args.joint_order]), joint_order=args.joint_order,
        robot_xml_path=str(limits_xml if args.joint_order == "g1_29" else ROOT / "assets/robots/g1/g1.xml"),
    )
    skill = RobotMotionNormalizer(config).normalize(
        canonical, args.skill_name, source_type="qpos_clip",
    )
    path = save_skill(skill, str(args.output_root))
    print(json.dumps({"asset_id": skill.asset_id, "frames": skill.num_frames,
                      "joint_order": skill.dof_order, "path": str(path)}))


if __name__ == "__main__":
    main()
