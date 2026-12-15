"""Wrap an official OMG-Lite G1 sample as an isolated, unregistered SkillMotion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from execution_runtime.g1_joints import JOINT_ORDERS  # noqa: E402
from source_adapter.diffusion.diffusion_formats import CanonicalRobotMotion  # noqa: E402
from source_adapter.qpos.robot_motion_normalizer import RobotMotionNormalizer, RobotMotionNormalizerConfig  # noqa: E402
from source_adapter.skill import save_skill  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--kinematics", type=Path, required=True)
    parser.add_argument("--official-xml", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--skill-name", required=True)
    args = parser.parse_args()
    names = json.loads(args.kinematics.read_text())["joint_order"]
    xml_names = [joint.get("name") for joint in ET.parse(args.official_xml).iter("joint")
                 if joint.get("name") in JOINT_ORDERS["g1_29"]]
    if names != JOINT_ORDERS["g1_29"] or xml_names != names:
        raise ValueError("OMG-Lite kinematics and official G1 XML joint orders disagree")
    with np.load(args.input, allow_pickle=False) as sample:
        raw = np.asarray(sample["qpos_36"], dtype=np.float32)
        fps, caption, seed = float(sample["fps"]), str(sample["caption"]), int(sample["seed"])
    if raw.ndim != 2 or raw.shape[1] != 36 or len(raw) < 2 or fps != 50 or not np.isfinite(raw).all():
        raise ValueError("invalid native OMG-Lite G1 sample")
    norm = np.linalg.norm(raw[:, 3:7], axis=1)
    if np.max(np.abs(norm - 1.0)) > 0.02:
        raise ValueError("invalid root quaternion")
    qpos = np.concatenate((raw[:, :3], raw[:, [4, 5, 6, 3]] / norm[:, None], raw[:, 7:]), axis=1)
    limits = {joint.get("name"): np.fromstring(joint.get("range", ""), sep=" ")
              for joint in ET.parse(args.official_xml).iter("joint") if joint.get("name") in names}
    clipped = np.column_stack([np.clip(qpos[:, 7 + i], *limits[name]) for i, name in enumerate(names)])
    max_correction = float(np.max(np.abs(clipped - qpos[:, 7:])))
    if max_correction > 0.02:
        raise ValueError(f"OMG-Lite native joint-limit overshoot {max_correction:.6f} rad")
    qpos[:, 7:] = clipped
    canonical = CanonicalRobotMotion(
        motion_type="robot_qpos", fps=fps, num_frames=len(qpos),
        source_path=str(args.input.resolve()), source_model="OMG-Lite 38D", prompt=caption,
        robot="g1", qpos=qpos, joint_order="g1_29", root_quat_order="xyzw",
        metadata={
            "official_repository": "https://github.com/Tsinghua-MARS-Lab/OMG",
            "inference_repository": "https://github.com/KunYing-Lee/OMG-Lite",
            "inference_commit": "f8d5be45979b0ddf4e4cdd49b9a512179200d94f",
            "checkpoint_sha256": args.checkpoint_sha256,
            "native_representation": "G1 qpos 36D, 29 joints, 50 FPS",
            "joint_limit_clamp_max_rad": max_correction,
            "seed": seed, "test_time_gradient_updates": 0,
        },
    )
    config = RobotMotionNormalizerConfig(dof=29, joint_order="g1_29", robot_xml_path=str(args.official_xml))
    skill = RobotMotionNormalizer(config).normalize(canonical, args.skill_name,
                                                     source_type="text_motion_generated")
    path = save_skill(skill, str(args.output_root))
    print(json.dumps({"asset_id": skill.asset_id, "frames": skill.num_frames,
                      "joint_order": skill.dof_order, "path": str(path),
                      "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
