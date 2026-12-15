"""Finite, frozen Caporal policy rollout in the author's G1 mjlab task."""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/unitree_rl_mjlab_peru_g1_mainline_20261026_v1"
SOURCE = next((ROOT / "external/motion_sources/rl_policies/unitree_rl_mjlab_peru/source").glob("unitree_rl_mjlab_peru-*"))
sys.path.insert(0, str(SOURCE))
os.chdir(SOURCE)

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
import mjlab.tasks  # noqa: E402,F401
import src.tasks  # noqa: E402,F401
from src.assets.robots import G1_ACTION_SCALE, get_g1_robot_cfg  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def take(tensor):
    return tensor[0].detach().cpu().numpy().copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--plan", default="trial_plan.json")
    parser.add_argument("--output-root", default=str(OUT / "official_rollouts"))
    parser.add_argument("--checkpoint", required=True, choices=("46000", "63000"))
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    assert args.steps > 0
    plan = json.loads((OUT / args.plan).read_text())
    case = next(c for c in plan["trials"] if c["name"] == args.case)
    reference = ROOT / case["reference_path"]
    ckpt = SOURCE / "best_checkpoints/g1_caporal" / f"model_{args.checkpoint}.pt"
    assert digest(reference) == case["reference_sha256"]
    assert digest(ckpt) == plan["policy_checkpoints"][ckpt.name]
    robot_config = "source_local_g1_29_command_init_v2"
    trial_key = hashlib.sha256((plan["source_commit"] + digest(reference) + digest(ckpt) + str(args.steps) + robot_config).encode()).hexdigest()[:16]
    target = Path(args.output_root).resolve() / f"{args.case}_{args.checkpoint}_{trial_key}"
    target.mkdir(parents=True, exist_ok=True)
    summary_file = target / "summary.json"
    if summary_file.exists():
        print(f"RESUME {summary_file}")
        return

    torch.manual_seed(0)
    np.random.seed(0)
    task_id = "Unitree-G1-Tracking-No-State-Estimation"
    cfg = load_env_cfg(task_id, play=True)
    cfg.seed = 0
    cfg.scene.num_envs = 1
    # The fork bundles its own G1 XML/actuators; the registered task otherwise
    # resolves the installed mjlab asset zoo robot, which differs from its motion.
    cfg.scene.entities = {"robot": get_g1_robot_cfg()}
    cfg.actions["joint_pos"].scale = G1_ACTION_SCALE
    cfg.commands["motion"].motion_file = str(reference)
    cfg.commands["motion"].sampling_mode = "start"
    agent_cfg = load_rl_cfg(task_id)
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    # mjlab 1.2.0 reset resamples the reference but leaves relative body
    # targets zero until its first step; termination checks run before that
    # update. Prime the unchanged frame-zero command after reset.
    command = env.command_manager.get_term("motion")
    command.time_steps[:] = -1
    command._update_command()
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device="cpu")
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")
    obs = wrapped.get_observations()
    robot = env.scene["robot"]
    records = {k: [] for k in ("qpos", "qvel", "root_pose", "root_vel", "joint_pos", "joint_vel", "action", "reward", "done")}
    termination_terms = []
    initial_errors = {
        "anchor_pos_m": float(torch.linalg.norm(command.anchor_pos_w - command.robot_anchor_pos_w).item()),
        "joint_pos_rad": float(torch.linalg.norm(command.joint_pos - robot.data.joint_pos).item()),
    }

    def capture(action, reward, done):
        records["qpos"].append(take(env.sim.data.qpos))
        records["qvel"].append(take(env.sim.data.qvel))
        records["root_pose"].append(take(robot.data.root_link_pose_w))
        records["root_vel"].append(take(robot.data.root_link_vel_w))
        records["joint_pos"].append(take(robot.data.joint_pos))
        records["joint_vel"].append(take(robot.data.joint_vel))
        records["action"].append(np.asarray(action, dtype=np.float32))
        records["reward"].append(float(reward))
        records["done"].append(int(done))

    capture(np.zeros(29), 0.0, 0)
    terminated = False
    with torch.no_grad():
        for _ in range(args.steps):
            action = policy(obs)
            assert tuple(action.shape) == (1, 29)
            assert bool(torch.isfinite(action).all())
            obs, reward, done, _ = wrapped.step(action)
            termination_terms.append({name: int(env.termination_manager.get_term(name)[0]) for name in cfg.terminations})
            capture(take(action), float(reward[0]), int(done[0]))
            if bool(done[0]):
                terminated = True
                break

    arrays = {k: np.asarray(v) for k, v in records.items()}
    assert arrays["qpos"].shape[1] == 36
    assert arrays["joint_pos"].shape[1] == 29
    assert all(np.isfinite(v).all() for v in arrays.values())
    np.savez_compressed(target / "raw.npz", **arrays)
    summary = {
        "trial_key": trial_key,
        "source_commit": plan["source_commit"],
        "case": args.case,
        "reference_sha256": digest(reference),
        "checkpoint": ckpt.name,
        "robot_config": robot_config,
        "checkpoint_sha256": digest(ckpt),
        "steps_requested": args.steps,
        "steps_completed": len(arrays["reward"]) - 1,
        "terminated": terminated,
        "termination_terms": termination_terms[-1] if termination_terms else {},
        "initial_errors": initial_errors,
        "min_root_height_m": float(arrays["root_pose"][:, 2].min()),
        "mean_reward": float(arrays["reward"][1:].mean()),
        "max_joint_abs_rad": float(np.abs(arrays["joint_pos"]).max()),
        "final_root_xy_m": arrays["root_pose"][-1, :2].tolist(),
        "raw_path": str((target / "raw.npz").relative_to(ROOT)),
        "environment": {"python": sys.version, "torch": torch.__version__, "device": "cpu", "mjlab": "1.2.0"},
    }
    summary_file.write_text(json.dumps(summary, indent=2) + "\n")
    print("RESULT", json.dumps(summary, ensure_ascii=False))
    wrapped.close()


if __name__ == "__main__":
    main()
