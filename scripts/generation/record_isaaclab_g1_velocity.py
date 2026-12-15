"""Record a frozen official Isaac Lab G1 velocity policy in its native environment.

This is an offline source recorder. It does not register a CHOREO asset or run a
CHOREO Tracker; the saved native joint names must be checked before conversion.
"""

import argparse
import json
from pathlib import Path
import sys

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--steps", type=int, default=150)
parser.add_argument("--vx", type=float, default=0.5)
parser.add_argument("--vy", type=float, default=0.0)
parser.add_argument("--yaw-rate", type=float, default=0.0)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


TASK = "Isaac-Velocity-Flat-G1-Play-v0"


@hydra_task_config(TASK, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    if args.steps < 2 or args.steps > 1000:
        raise ValueError("steps must be 2..1000")
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args.seed
    agent_cfg.seed = args.seed
    env_cfg.sim.device = args.device or "cuda:0"
    gym_env = gym.make(TASK, cfg=env_cfg)
    env = RslRlVecEnvWrapper(gym_env, clip_actions=agent_cfg.clip_actions)
    robot = env.unwrapped.scene["robot"]
    names = list(robot.joint_names)
    try:
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(str(args.checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        policy_nn = runner.alg.policy
        poses = []
        velocities = []
        commands = []
        dones_seen = []
        target = torch.tensor([args.vx, args.vy, args.yaw_rate], device=env.unwrapped.device)

        def capture():
            data = robot.data
            poses.append(torch.cat((data.root_pos_w[0], data.root_quat_w[0], data.joint_pos[0]), dim=0).clone())
            velocities.append(torch.cat((data.root_lin_vel_w[0], data.root_ang_vel_w[0], data.joint_vel[0]), dim=0).clone())

        with torch.inference_mode():
            capture()
            for _ in range(args.steps):
                command = env.unwrapped.command_manager.get_command("base_velocity")
                command[0, :3] = target
                commands.append(command[0, :3].clone())
                obs = env.get_observations()
                actions = policy(obs)
                _, _, dones, _ = env.step(actions)
                dones_seen.append(int(dones[0].item()))
                capture()
                policy_nn.reset(dones)
                if bool(dones[0].item()):
                    break

        qpos = torch.stack(poses).cpu().numpy().astype(np.float32)
        qvel = torch.stack(velocities).cpu().numpy().astype(np.float32)
        cmd = torch.stack(commands).cpu().numpy().astype(np.float32)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            raise FileExistsError(args.output)
        np.savez_compressed(
            args.output,
            raw_qpos_wxyz=qpos,
            raw_qvel=qvel,
            command=cmd,
            joint_names=np.asarray(names),
            fps=np.float32(1.0 / env.unwrapped.step_dt),
        )
        report = {
            "task": TASK,
            "source": "official Isaac Lab v2.3.2 frozen RSL-RL G1 flat policy",
            "checkpoint": str(args.checkpoint),
            "seed": args.seed,
            "requested_steps": args.steps,
            "recorded_steps": len(commands),
            "first_done_step": next((i + 1 for i, v in enumerate(dones_seen) if v), None),
            "fps": float(1.0 / env.unwrapped.step_dt),
            "joint_count": len(names),
            "joint_names": names,
            "qpos_shape": list(qpos.shape),
            "qvel_shape": list(qvel.shape),
            "command": [args.vx, args.vy, args.yaw_rate],
            "root_height_min_m": float(qpos[:, 2].min()),
            "root_height_max_m": float(qpos[:, 2].max()),
            "root_displacement_xy_m": (qpos[-1, :2] - qpos[0, :2]).tolist(),
            "test_time_gradient_updates": 0,
        }
        report_path = args.output.with_suffix(".json")
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
