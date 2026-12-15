"""Create an isolated G1 SkillMotion candidate from one decoded ECHO-G sample."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from source_adapter.diffusion.diffusion_formats import CanonicalRobotMotion
from source_adapter.qpos.robot_motion_normalizer import RobotMotionNormalizer
from source_adapter.skill import save_skill


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--transcript-file", type=Path, required=True)
    parser.add_argument("--skill-name", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.input) as data:
        qpos = np.asarray(data["qpos"], dtype=np.float32)
        fps = float(data["fps"])
        seed = int(data["seed"])
        stem = str(data["stem"])
        condition_sha256 = str(data["source_condition_sha256"])
        prediction_sha256 = str(data["source_prediction_sha256"])
    if qpos.ndim != 2 or qpos.shape[1] != 30 or fps != 30.0:
        raise ValueError("decoded ECHO-G sample has invalid GMT G1 shape or FPS")
    transcript = args.transcript_file.read_text(encoding="utf-8").strip()
    canonical = CanonicalRobotMotion(
        motion_type="robot_qpos",
        fps=fps,
        num_frames=len(qpos),
        source_path=str(args.input),
        source_model="ECHO-G",
        prompt=transcript,
        metadata={
            "official_repository": "https://github.com/Mondo-Robotics/ECHO-G",
            "official_commit": "60b85fb932b124b1a2ddd0868f4917a73c383901",
            "checkpoint_sha256": "723a2056e4e43b2d1b55681a3604bbd13b076934f6ce159c35ade2df5329d5b7",
            "condition_sha256": condition_sha256,
            "prediction_sha256": prediction_sha256,
            "stem": stem,
            "seed": seed,
            "native_representation": "G1 physical 39D, including 29 joint angles",
            "test_time_gradient_updates": 0,
        },
        robot="g1",
        qpos=qpos,
        joint_order="gmt_g1_23",
        root_quat_order="xyzw",
    )
    skill = RobotMotionNormalizer().normalize(
        canonical,
        args.skill_name,
        skill_type="full_body",
        source_type="text_motion_generated",
    )
    path = save_skill(skill, str(args.output_root))
    print(json.dumps({"asset_id": skill.asset_id, "frames": skill.num_frames, "path": str(path)}))


if __name__ == "__main__":
    main()
