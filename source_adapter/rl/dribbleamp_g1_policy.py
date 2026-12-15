"""Record a frozen DribbleAMP G1 episode through its official MimicKit/Newton code."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "external/motion_sources/rl_policies/dribbleamp/source_git"
MIMIC = SOURCE / "MimicKit"
sys.path.insert(0, str(MIMIC / "mimickit"))
os.chdir(MIMIC)

import envs.env_builder as env_builder  # noqa: E402
import learning.agent_builder as agent_builder  # noqa: E402
from learning.base_agent import AgentMode  # noqa: E402
import util.mp_util as mp_util  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array(value):
    return value.detach().cpu().numpy().copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=(1, 2), default=2)
    parser.add_argument("--name", required=True)
    parser.add_argument("--target-x", type=float, required=True)
    parser.add_argument("--target-y", type=float, required=True)
    parser.add_argument("--target-speed", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    direction = np.asarray([args.target_x, args.target_y], dtype=float)
    if not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-6:
        raise ValueError("target direction must be nonzero")
    direction /= np.linalg.norm(direction)
    if not 0 < args.target_speed <= 4 or not 1 <= args.duration <= 20:
        raise ValueError("target speed/duration outside official environment range")
    policy = SOURCE / f"models/g1_stage{args.stage}.pt"
    env_file = MIMIC / f"data/envs/amp_soccer_g1_env_phase{args.stage}.yaml"
    agent_file = MIMIC / f"data/agents/amp_task_g1_agent_phase{args.stage}.yaml"
    engine_file = MIMIC / "data/engines/newton_engine.yaml"
    expected = {
        1: "f0902d4d3f3ea454dc9b0d218a96b9c54650f0b7d6d06049aa178b5439219147",
        2: "74e329a5bb6541cac88b813596922e9e828b8f709e2fb421ac93de7fa89bb00e",
    }
    if sha256(policy) != expected[args.stage]:
        raise ValueError("official G1 checkpoint hash mismatch")
    out = args.output if args.output.is_absolute() else ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(env_file.read_text())
    config["episode_length"] = float(args.duration)
    overlay = out.with_suffix(".env.yaml")
    overlay.write_text(yaml.safe_dump(config, sort_keys=False))
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    mp_util.init(0, 1, "cpu", 6500)
    env = env_builder.build_env(str(overlay), str(engine_file), 1, "cpu", visualize=False, record_video=False)
    original_reset = env._reset_tar

    def fixed_target(env_ids):
        original_reset(env_ids)
        env._tar_ball_dir[env_ids] = torch.tensor(direction, device=env._device, dtype=torch.float)
        env._tar_ball_speed[env_ids] = float(args.target_speed)
        env._tar_change_times[env_ids] = float("inf")

    env._reset_tar = fixed_target
    agent = agent_builder.build_agent(str(agent_file), env, "cpu")
    agent.load(str(policy))
    agent.eval()
    agent.set_mode(AgentMode.TEST)
    robot_id = env._get_char_id()
    fields = {k: [] for k in ("qpos", "qvel", "ball_pos", "ball_vel", "target_velocity", "action", "reward", "done")}

    with torch.no_grad():
        obs, info = env.reset()
        for _ in range(int(round(args.duration * 30))):
            action, _ = agent._decide_action(obs, info)
            obs, reward, done, info = env.step(action)
            engine = env._engine
            root = array(engine.get_root_pos(robot_id))[0]
            quat = array(engine.get_root_rot(robot_id))[0]
            joints = array(engine.get_dof_pos(robot_id))[0]
            velocity = np.concatenate((array(engine.get_root_vel(robot_id))[0],
                                       array(engine.get_root_ang_vel(robot_id))[0],
                                       array(engine.get_dof_vel(robot_id))[0]))
            ball_pos, ball_vel = env._get_proj_states()
            fields["qpos"].append(np.concatenate((root, quat, joints)))
            fields["qvel"].append(velocity)
            fields["ball_pos"].append(array(ball_pos)[0, 0])
            fields["ball_vel"].append(array(ball_vel)[0, 0])
            fields["target_velocity"].append(direction * args.target_speed)
            fields["action"].append(array(action)[0])
            fields["reward"].append(float(array(reward)[0]))
            fields["done"].append(int(array(done)[0]))
            if fields["done"][-1] != 0:
                break

    values = {name: np.asarray(rows) for name, rows in fields.items()}
    qpos, ball, ball_vel = values["qpos"], values["ball_pos"], values["ball_vel"]
    assert qpos.shape[1] == 36 and values["qvel"].shape[1] == 35 and values["action"].shape[1] == 29
    report = {
        "name": args.name, "stage": args.stage, "status": "complete" if len(qpos) == round(args.duration * 30) else "terminated",
        "control_steps": len(qpos), "fps": 30.0, "seed": args.seed, "target_direction": direction.tolist(),
        "target_speed_mps": args.target_speed, "robot_displacement_xy_m": (qpos[-1, :2] - qpos[0, :2]).tolist(),
        "ball_displacement_xy_m": (ball[-1, :2] - ball[0, :2]).tolist(),
        "ball_final_speed_mps": float(np.linalg.norm(ball_vel[-1, :2])),
        "ball_mean_speed_mps": float(np.linalg.norm(ball_vel[:, :2], axis=1).mean()),
        "robot_min_height_m": float(qpos[:, 2].min()), "mean_reward": float(values["reward"].mean()),
        "done_last": int(values["done"][-1]), "policy_sha256": sha256(policy),
        "env_config_sha256": sha256(env_file), "engine_config_sha256": sha256(engine_file),
        "source_commit": "f25a4bcf0362c60730faf07b0604b5213aa40dd1", "test_time_gradient_updates": 0,
        "environment_overlay": str(overlay), "fixed_target_injection": True,
    }
    np.savez_compressed(out, **values, report=json.dumps(report))
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
