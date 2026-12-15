"""Frozen TFG G1 PPO locomotion rollout in the existing 29-DOF MuJoCo scene."""
from __future__ import annotations

import hashlib
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

from source_adapter.rl.rl_policy_rollout import RLRolloutRecording


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _projected_gravity(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    vector = np.asarray([x, y, z])
    gravity = np.asarray([0.0, 0.0, -1.0])
    return gravity * (2.0 * w * w - 1.0) - np.cross(vector, gravity) * (2.0 * w) + vector * (2.0 * np.dot(vector, gravity))


def rollout(config, request: dict, *, repo_root: Path):
    if config.dof != 29 or config.joint_order != "g1_29" or not np.isclose(config.control_dt, 0.02):
        raise ValueError("TFG policy requires native G1-29 at 50 Hz")
    conditions = request.get("input_conditions") or {}
    command = np.asarray([conditions.get(key, 0.0) for key in
                          ("linear_velocity_x", "linear_velocity_y", "yaw_rate")], dtype=np.float32)
    duration = float(request.get("requested_duration_s") or config.duration_seconds)
    if not np.all(np.isfinite(command)) or not np.allclose(command, [0.2, 0.0, 0.0]) or not np.isclose(duration, 4.0):
        raise ValueError("validated TFG profile requires 4 s and vx=0.2, vy=wz=0")

    root = Path(repo_root)
    policy_path = root / config.policy_path
    scene_path = root / config.model_path
    rollout_cfg = config.raw["rollout"]
    deploy_path = root / rollout_cfg["unitree_deploy_path"]
    source_path = root / rollout_cfg["source_archive_path"]
    for path, expected in ((policy_path, config.raw["policy"]["sha256"]),
                           (scene_path, rollout_cfg["model_sha256"]),
                           (deploy_path, rollout_cfg["unitree_deploy_sha256"]),
                           (source_path, rollout_cfg["source_archive_sha256"])):
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"missing or changed frozen policy resource: {path}")
    deploy = yaml.safe_load(deploy_path.read_text(encoding="utf-8"))
    joint_ids = np.asarray(deploy["joint_ids_map"], dtype=int)
    if sorted(joint_ids.tolist()) != list(range(29)):
        raise ValueError("Unitree joint map is not a 29-joint permutation")
    default = np.asarray(deploy["default_joint_pos"], dtype=np.float32)
    kp = np.asarray(deploy["stiffness"], dtype=np.float32)
    kd = np.asarray(deploy["damping"], dtype=np.float32)
    if any(values.shape != (29,) for values in (default, kp, kd)):
        raise ValueError("Unitree deployment vectors must contain 29 joints")

    weights = torch.load(policy_path, map_location="cpu", weights_only=True)["model_state_dict"]
    policy = torch.nn.Sequential(torch.nn.Linear(480, 512), torch.nn.ELU(),
                                 torch.nn.Linear(512, 256), torch.nn.ELU(),
                                 torch.nn.Linear(256, 128), torch.nn.ELU(),
                                 torch.nn.Linear(128, 29))
    policy.load_state_dict({key.removeprefix("actor."): value for key, value in weights.items()
                            if key.startswith("actor.")})
    policy.eval()
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    if (model.nq, model.nv, model.nu) != (36, 35, 29) or not np.isclose(model.opt.timestep, 0.002):
        raise ValueError("G1 scene physics or dimensions changed")
    data = mujoco.MjData(model)
    data.qpos[:3] = (0.0, 0.0, 0.8)
    data.qpos[3] = 1.0
    data.qpos[7 + joint_ids] = default
    mujoco.mj_forward(model, data)
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    foot_geoms = [{geom for geom in range(model.ngeom)
                   if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or "").startswith(side + "_foot")}
                  for side in ("left", "right")]
    history: list[np.ndarray] = []
    last_action = np.zeros(29, dtype=np.float32)
    qpos_rows, qvel_rows, contact_rows = [], [], []
    max_action = 0.0
    with torch.inference_mode():
        for step in range(200):
            body_velocity = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, pelvis, body_velocity, 1)
            active_command = command if step >= 25 else np.zeros(3, dtype=np.float32)
            frame = np.concatenate((body_velocity[:3] * 0.2, _projected_gravity(data.qpos[3:7]),
                                    active_command, data.qpos[7 + joint_ids] - default,
                                    data.qvel[6 + joint_ids] * 0.05, last_action)).astype(np.float32)
            if not history:
                history = [frame.copy() for _ in range(5)]
            else:
                history = history[1:] + [frame.copy()]
            # Isaac Lab/Unitree deployment concatenates five old-to-new frames per observation term.
            obs = np.concatenate([np.concatenate([item[start:end] for item in history])
                                  for start, end in ((0, 3), (3, 6), (6, 9), (9, 38), (38, 67), (67, 96))]).astype(np.float32)
            action = policy(torch.from_numpy(obs)).numpy()
            if not np.isfinite(action).all():
                raise RuntimeError(f"nonfinite PPO action at step {step}")
            max_action = max(max_action, float(np.max(np.abs(action))))
            last_action = np.clip(action, -10.0, 10.0)
            target_policy = default + 0.25 * last_action
            target_scene = np.empty(29)
            target_scene[joint_ids] = target_policy
            for _ in range(10):
                torque = kp * (target_scene - data.qpos[7:]) - kd * data.qvel[6:]
                data.ctrl[:] = np.clip(torque, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
                mujoco.mj_step(model, data)
            if not np.isfinite(data.qpos).all() or data.qpos[2] < float(config.termination["min_root_height"]):
                raise RuntimeError(f"TFG policy physical fall/nonfinite state at step {step}")
            w, x, y, z = data.qpos[3:7]
            qpos_rows.append(np.concatenate((data.qpos[:3], (x, y, z, w), data.qpos[7:])).astype(np.float32))
            qvel_rows.append(data.qvel.copy().astype(np.float32))
            contact_rows.append([float(any(floor in (data.contact[i].geom1, data.contact[i].geom2)
                                           and bool({data.contact[i].geom1, data.contact[i].geom2} & geoms)
                                           for i in range(data.ncon))) for geoms in foot_geoms])
    qpos = np.asarray(qpos_rows)
    recording = RLRolloutRecording(qpos=qpos, qvel=np.asarray(qvel_rows), fps=50.0,
                                   contacts=np.asarray(contact_rows, dtype=np.float32))
    report = {"frames": len(qpos), "command": command.tolist(), "stand_seconds": 0.5,
              "forward_displacement_m": float(qpos[-1, 0] - qpos[0, 0]),
              "min_root_height_m": float(qpos[:, 2].min()), "max_raw_action_abs": max_action,
              "left_foot_contact_ratio": float(recording.contacts[:, 0].mean()),
              "right_foot_contact_ratio": float(recording.contacts[:, 1].mean()),
              "scene_note": "Existing Holosoma G1-29 scene; author trained in Isaac Lab"}
    return recording, report
