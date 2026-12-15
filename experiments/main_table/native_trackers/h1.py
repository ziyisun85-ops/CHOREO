"""H1 frozen policies with official RoboJuDo observations and MuJoCo feedback.

Only GUI startup/pacing is removed. Reference interpolation uses PHC's linear
positions and sigma=2 finite-difference velocities at the original clock.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import joblib
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp
import torch
import yaml

from .common import Trace, dump


def extended_points(data, model, extensions):
    points = []
    for item in extensions:
        body = model.body(item["parent_name"]).id
        points.append(data.xpos[body] + data.xmat[body].reshape(3, 3) @ np.array(item["pos"]))
    return np.asarray(points)


def reference_motion(path, model, extensions):
    payload = joblib.load(path)
    if len(payload) != 1:
        raise ValueError("H1 endpoint requires exactly one motion per request")
    motion = next(iter(payload.values()))
    dof = np.asarray(motion["dof"], dtype=float)
    root = np.asarray(motion["root_trans_offset"], dtype=float)
    quat = np.asarray(motion["root_rot"], dtype=float)  # PHC xyzw
    fps = float(motion["fps"])
    if dof.shape[1:] != (19,) or root.shape != (len(dof), 3) or quat.shape != (len(dof), 4) or fps <= 0:
        raise ValueError("invalid H1 reference dimensions or clock")
    qpos = np.concatenate([root, quat[:, [3, 0, 1, 2]], dof], axis=1)
    if not np.isfinite(qpos).all() or not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-5):
        raise ValueError("nonfinite reference or invalid quaternion")
    if "pose_aa" in motion:
        if not np.allclose(Rotation.from_rotvec(np.asarray(motion["pose_aa"])[:, 0]).as_matrix(),
                           Rotation.from_quat(quat).as_matrix(), atol=1e-5):
            raise ValueError("PHC pose and root quaternion conventions disagree")
        if not np.allclose(dof, np.asarray(motion["pose_aa"])[:, 1:20].sum(-1), atol=1e-5):
            raise ValueError("PHC pose and H1 joint order disagree")
    data = mujoco.MjData(model)
    points = []
    for row in qpos:
        data.qpos[:] = row
        mujoco.mj_forward(model, data)
        points.append(extended_points(data, model, extensions))
    points = np.asarray(points)
    velocity = gaussian_filter1d(np.gradient(points, axis=0) * fps, 2, axis=0, mode="nearest")
    source_time = np.arange(len(qpos)) / fps
    # Full temporal extent, with one control interval covering the final sample.
    times = np.arange(int(np.ceil(source_time[-1] / .02)) + 1) * .02
    interp_time = np.minimum(times, source_time[-1])

    def interp(value):
        flat = value.reshape(len(value), -1)
        return np.stack([np.interp(interp_time, source_time, col) for col in flat.T], axis=1).reshape(len(times), *value.shape[1:])

    refs = interp(qpos)
    refs[:, 3:7] = Slerp(source_time, Rotation.from_quat(quat))(interp_time).as_quat()[:, [3, 0, 1, 2]]
    return refs, interp(points), interp(velocity), times


def load_hact(request, policy):
    source = Path(request["source"]) / "H-ACT/human2humanoid"
    cfg = yaml.safe_load((source / "legged_gym/legged_gym/cfg/cfg_h1/train/ppo_base.yaml").read_text())["policy"]
    file = source / "rsl_rl/rsl_rl/modules/actor_critic.py"
    spec = importlib.util.spec_from_file_location("choreo_hact_actor_critic", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.ActorCritic(1665, 1742, 19, **cfg)
    checkpoint = torch.load(request["policy"], map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    # ActorCritic.forward is intentionally unimplemented upstream. Deployment
    # uses this exact actor, equivalent to its act_inference(obs) method.
    policy.model = model.actor


def run(request: dict, output: Path):
    root = Path(request.get("native_source", request["source"]))
    sys.path.insert(0, str(root))
    from robojudo.config.h1.policy.h1_h2h_policy_cfg import H1H2HPolicyCfg
    from robojudo.config.h1.env.h1_mujuco_env_cfg import H1MujocoEnvCfg
    from robojudo.environment import Environment
    from robojudo.environment.mujoco_env import MujocoEnv
    from robojudo.policy.h2h_student_policy import H2HStudentPolicy

    class HeadlessEnv(MujocoEnv):
        def __init__(self, cfg):
            Environment.__init__(self, cfg, "cpu")
            self.sim_dt, self.sim_decimation = cfg.sim_dt, cfg.sim_decimation
            self.model = mujoco.MjModel.from_xml_path(cfg.xml)
            self.model.opt.timestep = cfg.sim_dt
            self.data = mujoco.MjData(self.model)

        def step(self, pd_target, hand_pose=None):
            # Official MujocoEnv.step control loop, with viewer calls removed.
            for _ in range(self.sim_decimation):
                torque = (pd_target - self.dof_pos) * self.stiffness - self.dof_vel * self.damping
                self.data.ctrl[:] = np.clip(torque, -self.torque_limits, self.torque_limits)
                mujoco.mj_step(self.model, self.data)
                self.update(simple=True)
            self.update(simple=False)

        def shutdown(self):
            pass

    cfg = H1MujocoEnvCfg()  # official initial-heading sensor frame
    if Path(cfg.xml).resolve() != Path(request["model"]).resolve():
        raise ValueError("official H1 model differs from request")
    policy_cfg = H1H2HPolicyCfg(disable_autoload=request["tracker_id"] == "hact_h1")
    policy = H2HStudentPolicy(policy_cfg, "cpu")
    if request["tracker_id"] == "hact_h1":
        load_hact(request, policy)
    elif Path(policy_cfg.policy_file).resolve() != Path(request["policy"]).resolve():
        raise ValueError("official JIT path differs from manifest")
    policy.model.eval()
    for parameter in policy.model.parameters():
        parameter.requires_grad_(False)
    env = HeadlessEnv(cfg)
    env.update_dof_cfg(policy_cfg.action_dof)
    joints = [env.model.joint(name).id for name in policy_cfg.obs_dof.joint_names]
    if not np.array_equal(env.model.jnt_qposadr[joints], np.arange(7, 26)):
        raise ValueError("H1 model joint order differs from policy")
    phc_cfg = yaml.safe_load((root / "third_party/phc/phc/data/cfg/robot/unitree_h1.yaml").read_text())
    extensions = phc_cfg["extend_config"]
    refs, points, velocities, times = reference_motion(Path(request["reference"]), env.model, extensions)
    env.data.qpos[:] = refs[0]
    # Native deployment initializes at rest; no artificial settling/reset phase.
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    # Native deployment aligns sensor/FK coordinates to its initial heading.
    # Apply that same rigid transform to reference observations, while physics
    # qpos, saved reference qpos and the original world path remain unchanged.
    env.set_born_place(refs[0, [4, 5, 6, 3]].copy(), refs[0, :3].copy())
    observed_points = env.base_align.align_pos(points.reshape(-1, 3)).reshape(points.shape)
    observed_velocities = env.base_align.align_xyz(velocities.reshape(-1, 3)).reshape(velocities.shape)
    env.update()
    trace = Trace(env.model, output, joints)
    trace.begin(env.data)
    errors = []
    dump(output / "adapter_contract.json", {"observation": "official H2HStudentPolicy.get_observation",
         "physics": "official MujocoEnv.step without GUI; official update/FK unchanged",
         "reference_interpolation": "PHC linear keypoints, sigma=2 velocity, root quaternion SLERP",
         "reference_rate": "original clock, 1x; interactive speed slider bypassed",
         "initialization": "first native reference qpos, zero velocity", "state_dim": env.model.nq,
         "world_path_preserved": True, "observation_alignment": "official born-place yaw/xy alignment, also applied to reference observations",
         "joint_names": policy_cfg.obs_dof.joint_names,
         "policy_config": policy_cfg.model_dump(), "environment_config": cfg.model_dump()})
    try:
        for i, ref in enumerate(refs):
            robot_points = extended_points(env.kinematics.data, env.kinematics.model, extensions)
            ctrl = {"MotionH2HCtrl": {"ref_body_pos_subset": observed_points[i],
                    "ref_body_vel_subset": observed_velocities[i], "robot_body_pos_subset": robot_points}}
            obs, _ = policy.get_observation(env.get_data(), ctrl)
            if obs.shape != (1665,) or not np.isfinite(obs).all():
                raise ValueError("invalid H1 policy observation")
            target = policy.get_action(obs) + policy.default_pos
            if not np.isfinite(target).all():
                raise ValueError("nonfinite H1 policy action")
            env.step(target)
            trace.record(env.data, ref_qpos=ref, action=policy.last_action, observation=obs, target=target, ref_index=i)
            errors.append(float(np.mean(np.linalg.norm(extended_points(env.data, env.model, extensions) - points[i], axis=1))))
            if not np.isfinite(env.data.qpos).all():
                raise ValueError("nonfinite MuJoCo state")
    finally:
        trace.save(expected_steps=len(refs), policy_dt=policy.dt)
        dump(output / "keypoint_metrics.json", {"left_hand_right_hand_head_mean_error_m": float(np.mean(errors)) if errors else None,
                                               "errors_m": errors})
