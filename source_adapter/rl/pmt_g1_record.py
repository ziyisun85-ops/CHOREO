"""Record one frozen official PMT G1 policy episode without modifying PMT."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--reference", required=True)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--steps", type=int, default=150)
args = parser.parse_args()
OUT = Path(args.output).resolve()
OUT.mkdir(parents=True, exist_ok=True)
CKPT = Path(args.checkpoint).resolve()
CLIP = Path(args.reference).resolve()
if hashlib.sha256(CKPT.read_bytes()).hexdigest() != "dce21ee052099c49b847e04a4bfe5aa4baea94bc8992b72e5f30d2b67f13dd26":
    raise ValueError("PMT checkpoint SHA256 mismatch")
if hashlib.sha256(CLIP.read_bytes()).hexdigest() != "c6e978d9fe7b9b4dc96a78a9feebf9ee3b6d0d5293b0fdbf50c5d812e969629a":
    raise ValueError("PMT reference SHA256 mismatch")

app = AppLauncher(headless=True, device=os.environ.get("PMT_DEVICE", "cuda:0"))
simulation_app = app.app

import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from motion_tracking_rl import registry
from pmt_tasks.builder import build_agent_cfg
from pmt_tasks.isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from pmt_tasks.registry_gym import register_pmt_tasks


def arr(tensor):
    return tensor[0].detach().cpu().numpy().copy().astype(np.float32)


def main():
    torch.manual_seed(args.seed)
    registry.autoload()
    register_pmt_tasks()
    task = "PMT-G1-MultiMotionV2-Flat-v0"
    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent_cfg = build_agent_cfg("multimotionv2_flat")
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = os.environ.get("PMT_DEVICE", "cuda:0")
    env_cfg.seed = args.seed
    agent_cfg.device = env_cfg.sim.device
    env_cfg.commands.motion.motion_files = [str(CLIP)]
    env = RslRlVecEnvWrapper(gym.make(task, cfg=env_cfg, render_mode=None))
    robot = env.unwrapped.scene["robot"]
    joint_names = list(robot.joint_names)
    command = env.unwrapped.command_manager.get_term("motion")
    runner = registry.get_runner(agent_cfg.class_name)(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(str(CKPT))
    policy = runner.get_inference_policy(device=agent_cfg.device)
    print("PMT_POLICY_READY", len(joint_names), flush=True)

    obs = env.get_observations()
    rows = {key: [] for key in ("qpos", "qvel", "reference_joint_pos", "joint_error_norm",
                                  "anchor_error_m", "root_height_m", "done", "policy_action")}
    for step in range(args.steps):
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, done, _ = env.step(actions)
        root_pos = arr(robot.data.root_pos_w)
        quat_wxyz = arr(robot.data.root_quat_w)
        joint_pos = arr(robot.data.joint_pos)
        joint_vel = arr(robot.data.joint_vel)
        qpos = np.concatenate([root_pos, quat_wxyz[[1, 2, 3, 0]], joint_pos])
        qvel = np.concatenate([arr(robot.data.root_lin_vel_w), arr(robot.data.root_ang_vel_w), joint_vel])
        rows["qpos"].append(qpos)
        rows["qvel"].append(qvel)
        rows["reference_joint_pos"].append(arr(command.joint_pos))
        rows["joint_error_norm"].append(float(torch.linalg.norm(command.joint_pos - command.robot_joint_pos, dim=-1)[0].item()))
        rows["anchor_error_m"].append(float(torch.linalg.norm(command.anchor_pos_w - command.robot_anchor_pos_w, dim=-1)[0].item()))
        rows["root_height_m"].append(float(root_pos[2]))
        rows["done"].append(bool(done[0].item()))
        rows["policy_action"].append(arr(actions))
        if (step + 1) % 50 == 0:
            print(f"PMT_STEP {step + 1} done={rows['done'][-1]} height={root_pos[2]:.3f}", flush=True)
    env.close()
    qpos = np.asarray(rows["qpos"])
    qvel = np.asarray(rows["qvel"])
    qpos[:, :2] -= qpos[0, :2]
    np.savez_compressed(OUT / "policy_episode_raw.npz", **{k: np.asarray(v) for k, v in rows.items()},
                        qpos_relative_xy=qpos, qvel_world=qvel, joint_names=np.asarray(joint_names))
    summary = {
        "task": task, "seed": args.seed, "steps": args.steps, "fps": 50.0,
        "checkpoint_sha256": hashlib.sha256(CKPT.read_bytes()).hexdigest(),
        "clip_sha256": hashlib.sha256(CLIP.read_bytes()).hexdigest(),
        "joint_names": joint_names,
        "done_count": int(np.count_nonzero(rows["done"])),
        "mean_joint_error_norm": float(np.mean(rows["joint_error_norm"])),
        "mean_anchor_error_m": float(np.mean(rows["anchor_error_m"])),
        "min_root_height_m": float(np.min(rows["root_height_m"])),
        "root_displacement_xy_m": (qpos[-1, :2] - qpos[0, :2]).tolist(),
        "all_finite": bool(np.isfinite(qpos).all() and np.isfinite(qvel).all()),
        "raw_recording": str(OUT / "policy_episode_raw.npz"),
    }
    (OUT / "policy_episode_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PMT_EPISODE_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
