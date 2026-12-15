"""Run the frozen official DDC policy and export isolated G1 Skill candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from execution_runtime.g1_joints import JOINT_ORDERS  # noqa: E402
from source_adapter.diffusion.diffusion_formats import CanonicalRobotMotion  # noqa: E402
from source_adapter.qpos.robot_motion_normalizer import (  # noqa: E402
    RobotMotionNormalizer, RobotMotionNormalizerConfig,
)
from source_adapter.skill import save_skill  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--official-root", required=True, type=Path)
    ap.add_argument("--output-root", required=True, type=Path)
    ap.add_argument("--motion-id", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--official-commit", required=True)
    args = ap.parse_args()
    official = args.official_root.resolve()
    motion_dir = official / "data/data_stratified_900/test"
    motion_path = motion_dir / f"sample_{args.motion_id}_mj.npz"
    if not motion_path.is_file():
        raise FileNotFoundError(motion_path)
    os.environ["WBT_EVAL_ROBOT_XML"] = str(official / "robot/g1_29dof/g1_29dof.xml")
    os.environ["WBT_EVAL_MOTION_DIR"] = str(motion_dir)
    sys.path.insert(0, str(official / "eval"))
    from fast_policy import FastPolicy  # noqa: E402
    from metrics import compute_metrics  # noqa: E402
    from wbt_rollout import run_rollout  # noqa: E402

    checkpoint = official / "policy/model_0262000.pt"
    policy = FastPolicy(str(checkpoint), str(official / "policy/robot_config.json"))
    if policy.dof_names != JOINT_ORDERS["g1_29"]:
        raise ValueError("official DDC joint order differs from CHOREO G1-29")
    if policy.dof_pos_lower is None or policy.dof_pos_upper is None:
        raise ValueError("official DDC joint limits are missing")
    log = run_rollout(policy, args.motion_id, seed=0, dof_vel_noise=0.0,
                      dof_vel_delay=0, imu_noise=False, use_npz_ref=True)
    native = compute_metrics(log)
    args.output_root.mkdir(parents=True, exist_ok=True)
    stem = args.output_root / args.motion_id
    np.savez_compressed(
        stem.with_suffix(".npz"),
        base_pos=log["base_pos"].astype(np.float32),
        base_quat_xyzw=log["base_quat"].astype(np.float32),
        joint_pos=log["qpos"].astype(np.float32),
        action=log["action"].astype(np.float32),
        contact_fz=np.column_stack((log["fz_l"], log["fz_r"])).astype(np.float32),
        fps=np.float32(50.0),
    )
    report = {
        "motion_id": args.motion_id,
        "official_commit": args.official_commit,
        "checkpoint_sha256": sha256(checkpoint),
        "reference_sha256": sha256(motion_path),
        "native_success": bool(native["success"]),
        "native_fell": bool(native["fell"]),
        "native_metrics": {k: float(v) for k, v in native.items()
                           if isinstance(v, (bool, int, float, np.number))},
        "frames": int(len(log["qpos"])),
        "native_trajectory": str(stem.with_suffix(".npz")),
        "test_time_gradient_updates": 0,
    }
    if not report["native_success"]:
        stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        return
    qpos = np.column_stack((log["base_pos"], log["base_quat"], log["qpos"])).astype(np.float32)
    if qpos.shape != (len(log["qpos"]), 36):
        raise ValueError(f"invalid DDC qpos shape {qpos.shape}")
    corrected = np.clip(qpos[:, 7:], policy.dof_pos_lower, policy.dof_pos_upper)
    correction_max = float(np.max(np.abs(corrected - qpos[:, 7:])))
    if correction_max > 0.02:
        raise ValueError(f"DDC joint-limit correction {correction_max:.6f} rad is too large")
    qpos[:, 7:] = corrected
    report["joint_limit_correction_max_rad"] = correction_max
    canonical = CanonicalRobotMotion(
        motion_type="robot_qpos", fps=50.0, num_frames=len(qpos),
        source_path=str(stem.with_suffix(".npz")), source_model="DDC",
        prompt=f"G1 {args.motion_id} 单腿平衡", robot="g1", qpos=qpos,
        joint_order="g1_29", root_quat_order="xyzw",
        metadata={
            "official_repository": "https://github.com/zhouyikaiii/DDC",
            "official_commit": args.official_commit,
            "checkpoint_sha256": report["checkpoint_sha256"],
            "reference_sha256": report["reference_sha256"],
            "reference_motion": args.motion_id,
            "policy_rollout_native_success": True,
            "joint_limit_correction_max_rad": correction_max,
            "native_representation": "G1 qpos 36D, 29 joints, 50 FPS",
            "test_time_gradient_updates": 0,
        },
    )
    # The released robot XML inherits many joint ranges from <default>. The
    # normalizer expects explicit ranges, so materialize the official policy's
    # named limits solely for validation; the rollout uses the original XML.
    limits_path = args.output_root / "ddc_joint_limits.xml"
    root = ET.Element("mujoco")
    for name, lo, hi in zip(policy.dof_names, policy.dof_pos_lower, policy.dof_pos_upper):
        ET.SubElement(root, "joint", name=name, range=f"{lo:.12g} {hi:.12g}")
    ET.ElementTree(root).write(limits_path)
    skill = RobotMotionNormalizer(RobotMotionNormalizerConfig(
        dof=29, joint_order="g1_29", robot_xml_path=str(limits_path),
    )).normalize(canonical, args.name, source_type="rl_rollout", skill_type="stabilization")
    skill.source.adapter = "DDC frozen policy MuJoCo rollout + RobotMotionNormalizer"
    path = save_skill(skill, str(args.output_root / "skills"))
    report.update({"asset_id": skill.asset_id, "skill_path": str(path)})
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
