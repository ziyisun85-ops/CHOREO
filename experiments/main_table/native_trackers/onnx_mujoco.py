"""Headless ONNX/MuJoCo ports of pinned PM01 and Origin deployment contracts.

PM01: native_sdk rl_dance_example/wbt_obs_registry.cc and main.cc.
Origin: inference/obs_manager.cpp, inference_node.cpp and robot.yaml.
No ROS, CAN, gamepad, serial port or real robot transport is instantiated.
"""
from __future__ import annotations

from pathlib import Path
import mujoco
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation
import yaml

from .common import Trace, dump


def rotation(wxyz):
    return Rotation.from_quat(np.asarray(wxyz)[[1, 2, 3, 0]]).as_matrix()


def yaw_rotation(matrix):
    return Rotation.from_euler("z", np.arctan2(matrix[1, 0], matrix[0, 0])).as_matrix()


def pm01_observation(q, dq, angular_velocity, body_rotation, ref_q, ref_dq,
                     ref_rotation, default, last_action, limits, ref_yaw, body_yaw):
    # SDK applies row-major flattening of the first two rotation columns.
    orientation = (body_yaw.T @ body_rotation).T @ (ref_yaw.T @ ref_rotation)
    return np.concatenate([ref_q, ref_dq, orientation[:, :2].reshape(-1), angular_velocity,
                           np.clip(q, limits[:, 0], limits[:, 1]) - default, dq, last_action])


def origin_observation(q, dq, angular_velocity, body_rotation, ref_q, ref_dq, default, last_action, cfg):
    gravity = body_rotation.T @ np.array([0., 0., -1.])
    obs = np.concatenate([ref_q, ref_dq, angular_velocity * cfg["obs_scales_ang_vel"],
                          gravity * cfg["obs_scales_gravity_b"],
                          (q - default) * cfg["obs_scales_dof_pos"],
                          dq * cfg["obs_scales_dof_vel"], last_action])
    return np.clip(obs, -cfg["clip_observations"], cfg["clip_observations"]), gravity


def run(request: dict, output: Path):
    is_pm01 = request["tracker_id"] == "engineai_pm01"
    model = mujoco.MjModel.from_xml_path(str(Path(request["model"]).resolve()))
    data = mujoco.MjData(model)
    cfg = yaml.safe_load(Path(request["deploy_config"]).read_text())
    with np.load(request["reference"], allow_pickle=False) as source:
        motion = {k: source[k].copy() for k in source.files}
    if is_pm01:
        names = cfg["joint_names"]
        if motion["joint_names"].tolist() != names:
            raise ValueError("PM01 reference joint names differ from deployment")
        default = np.asarray(cfg["default_joint_pos"])
        kp, kd = np.asarray(cfg["joint_stiffness"]), np.asarray(cfg["joint_damping"])
        scale = np.asarray(cfg["action_scale"])
        expected_layout = ["command", "motion_anchor_ori_b", "base_ang_vel", "joint_pos", "joint_vel", "actions"]
        if cfg["observation_names"] != expected_layout or cfg["observation_history_lengths"] != [1] * 6:
            raise ValueError("unsupported PM01 observation/history contract")
        # XML and SDK task_motion native rate: 500Hz PD, 50Hz policy.
        if not np.isclose(model.opt.timestep, .002):
            raise ValueError("PM01 native physics clock mismatch")
        dt, decimation, obs_dim = .02, 10, 129
    else:
        cfg = cfg["inference_node"]["ros__parameters"]
        robot_cfg = yaml.safe_load((Path(request["source"]) / "modules/roboparty_deploy/src/inference/robots/rpo/robot.yaml").read_text())["robot"]
        order = np.asarray(cfg["usd2urdf"])
        all_names = [model.joint(i).name for i in range(1, model.njnt)]
        names = [all_names[i] for i in order]
        default = np.asarray(cfg["joint_default_angle"])[order]
        kp, kd = np.asarray(robot_cfg["kp"])[order], np.asarray(robot_cfg["kd"])[order]
        scale = np.broadcast_to(cfg["action_scale"], (23,))[order]
        dt = cfg["dt"] * cfg["decimation"]
        # Use the official flat-scene 1ms physics step; policy/PD at their native clocks.
        decimation, obs_dim = int(round(dt / model.opt.timestep)), 121
        if cfg["act_alpha"] != 1 or cfg["frame_stacks"][1] != 1:
            raise ValueError("unsupported Origin action/history contract")
    joints = np.asarray([model.joint(name).id for name in names])
    qa, va = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    acts = []
    for joint in joints:
        matches = np.flatnonzero(model.actuator_trnid[:, 0] == joint)
        if len(matches) != 1:
            raise ValueError("model must have one native torque actuator per policy joint")
        acts.append(int(matches[0]))
    acts = np.asarray(acts)
    if model.nu != len(joints) or not np.allclose(model.actuator_gear[acts, 0], 1):
        raise ValueError("unsupported actuator layout")
    n = len(motion["joint_pos"])
    if not np.isclose(float(motion["fps"][0]), 1 / dt):
        raise ValueError("reference clock differs from policy; no implicit speed changes allowed")
    if motion["joint_pos"].shape != (n, len(names)) or motion["joint_vel"].shape != (n, len(names)):
        raise ValueError("invalid native reference joint shape")
    refs = np.tile(model.qpos0, (n, 1))
    refs[:, :3] = motion["body_pos_w"][:, 0]
    refs[:, 3:7] = motion["body_quat_w"][:, 0]
    refs[:, qa] = motion["joint_pos"]
    if not np.isfinite(refs).all() or not np.allclose(np.linalg.norm(refs[:, 3:7], axis=1), 1, atol=1e-5):
        raise ValueError("invalid native root state")
    data.qpos[:] = refs[0]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(request["policy"], sess_options=options, providers=["CPUExecutionProvider"])
    if len(session.get_inputs()) != 1 or session.get_inputs()[0].shape[-1] != obs_dim:
        raise ValueError("ONNX observation signature mismatch")
    trace = Trace(model, output, joints)
    trace.begin(data)
    last = np.zeros(len(names))
    body_yaw = yaw_rotation(rotation(data.qpos[3:7]))
    ref_yaw = yaw_rotation(rotation(refs[0, 3:7]))
    native_termination = None
    dump(output / "adapter_contract.json", {"implementation": "Python port of pinned official C++ deployment math",
         "physics": "official flat MuJoCo scene and torque PD", "joint_names": names,
         "joint_ids": joints.tolist(), "actuator_ids": acts.tolist(),
         "default": default.tolist(), "kp": kp.tolist(), "kd": kd.tolist(),
         "physics_dt": model.opt.timestep, "policy_dt": dt, "decimation": decimation,
         "reference_scope": "exact released policy/reference pair only",
         "initialization": "first native reference qpos, zero velocity",
         "reference_body_index": 0, "world_path_preserved": True,
         "robot_transport": "none", "config": cfg})
    try:
        for i, ref in enumerate(refs):
            q, dq = data.qpos[qa], data.qvel[va]
            body_rotation = rotation(data.qpos[3:7])
            if is_pm01:
                obs = pm01_observation(q, dq, data.sensor("imu_angular_velocity").data.copy(),
                     body_rotation, motion["joint_pos"][i], motion["joint_vel"][i],
                     rotation(ref[3:7]), default, last, model.jnt_range[joints], ref_yaw, body_yaw)
            else:
                obs, gravity = origin_observation(q, dq, data.qvel[3:6], body_rotation,
                     motion["joint_pos"][i], motion["joint_vel"][i], default, last, cfg)
                # Same stop conditions as obs_manager.cpp. No recovery or reset.
                limits = np.asarray(cfg["joint_limits"]).reshape(-1, 2)[order]
                if gravity[2] > cfg["gravity_z_upper"] or np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
                    native_termination = "official gravity/joint safety stop"
                    break
            if obs.shape != (obs_dim,) or not np.isfinite(obs).all():
                raise ValueError("invalid ONNX observation")
            action = session.run(None, {session.get_inputs()[0].name: obs[None].astype(np.float32)})[0].reshape(-1)
            if action.shape != (len(names),) or not np.isfinite(action).all():
                raise ValueError("invalid ONNX action")
            if not is_pm01:
                action = np.clip(action, -cfg["clip_actions"], cfg["clip_actions"])
            target = default + scale * action
            if is_pm01 and cfg.get("resident_control", False):
                target = motion["joint_pos"][i] + scale * action
            last = action.copy()
            for _ in range(decimation):
                data.ctrl[acts] = kp * (target - data.qpos[qa]) - kd * data.qvel[va]
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            trace.record(data, ref_qpos=ref, action=action, observation=obs, target=target, ref_index=i)
            if not np.isfinite(data.qpos).all():
                raise ValueError("nonfinite MuJoCo state")
    finally:
        trace.save(expected_steps=n, policy_dt=dt, native_termination=native_termination)
