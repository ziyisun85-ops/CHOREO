"""Frozen Sunny G1 29-DOF command policy rollout in a pinned MuJoCo scene."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np

from source_adapter.rl.rl_policy_rollout import RLRolloutRecording


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _upstream_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gravity_body(quat):
    w, x, y, z = quat
    v = np.asarray([x, y, z], np.float32)
    g = np.asarray([0.0, 0.0, -1.0], np.float32)
    return g * (2.0 * w * w - 1.0) - np.cross(v, g) * (2.0 * w) + v * (np.dot(v, g) * 2.0)


def rollout(config, request: dict, *, repo_root: Path):
    import mujoco
    import onnxruntime as ort

    if config.dof != 29 or config.joint_order != "g1_29":
        raise ValueError("Sunny policy requires a native G1 29-DOF source config")
    # Validate the request before touching frozen resources.
    conditions = dict(request.get("input_conditions") or {})
    command = np.asarray([conditions.get(k, 0.0) for k in
                          ("linear_velocity_x", "linear_velocity_y", "yaw_rate")], np.float32)
    # shortcut: only the verified 0.2 m/s, 4 s episode is admitted; expand after per-command physical audits.
    if not np.isfinite(command).all() or not np.isclose(command[0], 0.2) or np.any(command[1:] != 0):
        raise ValueError("validated Sunny profile requires vx=0.2 m/s, vy=wz=0")
    duration = float(request.get("requested_duration_s") or config.duration_seconds)
    if not np.isclose(duration, 4.0):
        raise ValueError("validated Sunny profile requires 4.0 s total duration")
    root = Path(repo_root)
    policy_path = root / config.policy_path
    scene_path = root / config.model_path
    rollout_cfg = config.raw["rollout"]
    scan_path = root / rollout_cfg["scan_mean_path"]
    for path, expected in (
        (policy_path, config.raw["policy"]["sha256"]),
        (scene_path, rollout_cfg["model_sha256"]),
        (scan_path, rollout_cfg["scan_mean_sha256"]),
    ):
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"missing or changed frozen policy resource: {path}")
    upstream = root / rollout_cfg["upstream_root"] / "deploy"
    joints = _upstream_module(upstream / "joint_remap.py", "sunny_joint_remap")
    gains = _upstream_module(upstream / "joint_config.py", "sunny_joint_config")
    stand_seconds = float(rollout_cfg["stand_seconds"])
    stand_steps = int(round(stand_seconds / config.control_dt))
    command_steps = int(round(duration / config.control_dt)) - stand_steps
    if abs(config.control_dt - 0.02) > 1e-10 or abs(config.fps - 50.0) > 1e-10:
        raise ValueError("Sunny official policy requires 50 Hz control")

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    if (model.nq, model.nv, model.nu) != (36, 35, 29) or abs(model.opt.timestep - 0.002) > 1e-10:
        raise ValueError("G1 scene dimensions or physics timestep differ from checked model")
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i).removesuffix("_joint")
             for i in range(1, model.njnt)]
    if names != [joints.SIM_ORDER_NAMES[i] for i in joints.SIM_FOR_SDK]:
        raise ValueError("G1 scene joint order differs from official SDK mapping")
    session = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
    if [(i.name, i.shape) for i in session.get_inputs()] != [("obs", ["batch", 242])]:
        raise ValueError("Sunny ONNX input contract changed")
    if [(o.name, o.shape) for o in session.get_outputs()] != [("action", ["batch", 29])]:
        raise ValueError("Sunny ONNX output contract changed")
    scan = np.load(scan_path).astype(np.float32)
    if scan.shape != (143,):
        raise ValueError("Sunny flat-ground scan mean must contain 143 values")

    data = mujoco.MjData(model)
    data.qpos[:3] = (0.0, 0.0, 0.8)
    data.qpos[7:] = joints.DEFAULT_SDK
    mujoco.mj_forward(model, data)
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    foot_geoms = [{i for i in range(model.ngeom)
                   if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith(side + "_foot")}
                  for side in ("left", "right")]
    kp, kd = np.asarray(gains.KP), np.asarray(gains.KD)
    last_action = np.zeros(29, np.float32)
    target = joints.DEFAULT_SDK.copy()
    qpos_rows, qvel_rows, contact_rows = [], [], []
    max_action = 0.0
    for step in range(stand_steps + command_steps):
        velocity = np.zeros(6, np.float64)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, root_id, velocity, 1)
        cmd = command if step >= stand_steps else np.zeros(3, np.float32)
        obs = np.concatenate((velocity[3:], velocity[:3], _gravity_body(data.qpos[3:7]),
                              cmd, joints.joint_pos_rel_sim(data.qpos[7:]),
                              joints.joint_vel_sim(data.qvel[6:]), last_action, scan)).astype(np.float32)
        if obs.shape != (242,) or not np.isfinite(obs).all():
            raise ValueError(f"invalid Sunny observation at step {step}")
        action = session.run(None, {"obs": obs[None]})[0][0].astype(np.float32)
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError(f"invalid Sunny policy action at step {step}")
        max_action = max(max_action, float(np.max(np.abs(action))))
        last_action = np.clip(action, -6.0, 6.0)
        target = joints.action_to_target_sdk(last_action)
        for _ in range(10):
            torque = kp * (target - data.qpos[7:]) - kd * data.qvel[6:]
            data.ctrl[:] = np.clip(torque, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or data.qpos[2] < float(config.termination["min_root_height"]):
            raise RuntimeError(f"Sunny policy physical fall/nonfinite state at step {step}")
        w, x, y, z = data.qpos[3:7]
        qpos_rows.append(np.concatenate((data.qpos[:3], (x, y, z, w), data.qpos[7:])).astype(np.float32))
        qvel_rows.append(data.qvel.copy().astype(np.float32))
        contacts = [False, False]
        for i in range(data.ncon):
            pair = {int(data.contact[i].geom1), int(data.contact[i].geom2)}
            for j in range(2):
                contacts[j] |= floor in pair and bool(pair & foot_geoms[j])
        contact_rows.append(contacts)
    qpos, qvel = np.asarray(qpos_rows), np.asarray(qvel_rows)
    limited = model.jnt_limited[1:30].astype(bool)
    limits = model.jnt_range[1:30][limited]
    if np.any(qpos[:, 7:][:, limited] < limits[:, 0] - 1e-4) or np.any(qpos[:, 7:][:, limited] > limits[:, 1] + 1e-4):
        raise RuntimeError("Sunny policy rollout exceeded G1 scene joint limits")
    recording = RLRolloutRecording(qpos=qpos, qvel=qvel, fps=50.0,
                                   contacts=np.asarray(contact_rows, np.float32))
    result = {"frames": len(qpos), "command": command.tolist(), "stand_seconds": stand_steps * 0.02,
              "forward_duration_s": command_steps * 0.02,
              "forward_displacement_m": float(qpos[-1, 0] - qpos[0, 0]),
              "min_root_height_m": float(qpos[:, 2].min()), "max_raw_action_abs": max_action,
              "left_foot_contact_ratio": float(recording.contacts[:, 0].mean()),
              "right_foot_contact_ratio": float(recording.contacts[:, 1].mean()),
              "scene_note": "Existing Holosoma G1 29-DOF scene, not author's Isaac Lab training scene"}
    return recording, result
