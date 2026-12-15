"""Data bridge to the frozen, official MimicLite CPU deployment policy."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from execution_runtime.tracker.external import G1_29_JOINT_NAMES


def _finite_array(values, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"MimicLite {label} must be finite with shape {shape}, got {array.shape}")
    return array.copy()


def _validate_state(qpos, qvel) -> tuple[np.ndarray, np.ndarray]:
    position = _finite_array(qpos, (36,), "qpos")
    velocity = _finite_array(qvel, (35,), "qvel")
    if not np.isclose(np.linalg.norm(position[3:7]), 1.0, atol=1e-4):
        raise ValueError("MimicLite root quaternion must be normalized wxyz")
    return position, velocity


class MimicLitePolicy:
    """Reuse official observations and ONNX state handling without IO or a simulator loop.

    Actual state qvel uses MuJoCo's local root angular velocity. Reference qvel
    comes from CHOREO's reference_to_g1_29, whose root angular velocity is world.
    """

    def __init__(self, upstream: Path, config_path: Path, checkpoint: Path, model_path: Path):
        import mujoco

        upstream = Path(upstream).resolve()
        sys.path.insert(0, str(upstream))
        os.environ["SIM2REAL_ORT_NUM_THREADS"] = str(
            min(4, max(1, int(os.environ.get("SIM2REAL_ORT_NUM_THREADS", "4"))))
        )
        from sim2real.config.robots.g1 import G1_CFG
        from sim2real.rl_policy.inference.onnx_module import ONNXModule
        from sim2real.rl_policy.observations import Observation, normalize_observation_array
        from sim2real.sim_env.utils.mjcf import load_sim_model
        from sim2real.utils.strings import resolve_matching_names_values

        self._mujoco = mujoco
        self._normalize_observation = normalize_observation_array
        with Path(config_path).open(encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        if not isinstance(self.config, dict):
            raise ValueError("MimicLite official policy configuration must be a mapping")
        self.joint_names = list(G1_CFG.joint_names)
        if self.joint_names != G1_29_JOINT_NAMES:
            raise ValueError("MimicLite official G1 joint order differs from canonical G1 29")
        self.policy_joint_names = list(self.config["policy_joint_names"])
        self.joint_names_simulation = list(self.config["joint_names_simulation"])
        for label, names in (
            ("policy_joint_names", self.policy_joint_names),
            ("joint_names_simulation", self.joint_names_simulation),
        ):
            if len(names) != 29 or set(names) != set(self.joint_names):
                raise ValueError(f"MimicLite {label} must contain each named G1 joint exactly once")
        self.controlled_joint_indices = np.asarray(
            [self.joint_names.index(name) for name in self.policy_joint_names], dtype=int
        )

        def configured_values(key: str, names: list[str], *, default: float = 0.0) -> np.ndarray:
            value = self.config[key]
            output = np.full(len(names), default, dtype=np.float32)
            if isinstance(value, dict):
                ids, _, resolved = resolve_matching_names_values(
                    value, names, preserve_order=True, strict=False
                )
                output[ids] = resolved
            elif np.isscalar(value):
                output[:] = float(value)
            else:
                output = _finite_array(value, (len(names),), key)
            if not np.all(np.isfinite(output)):
                raise ValueError(f"MimicLite {key} contains nonfinite values")
            return output

        self.default_joint_pos = configured_values("default_joint_pos", self.joint_names)
        self.action_scale = configured_values("action_scale", self.policy_joint_names, default=1.0)
        if np.any(self.action_scale <= 0.0):
            raise ValueError("MimicLite action scales must be positive")
        self.kp = configured_values("joint_kp", self.joint_names)
        self.kd = configured_values("joint_kd", self.joint_names)
        if np.any(self.kp <= 0.0) or np.any(self.kd < 0.0):
            raise ValueError("MimicLite official PD gains must be positive kp and nonnegative kd")
        self.torque_limit = np.asarray(
            [G1_CFG.joint_effort_limit[name] for name in self.joint_names], dtype=np.float32
        )
        self.robot_cfg = replace(G1_CFG, mjcf_path=str(Path(model_path).resolve()))
        self.model = load_sim_model(self.robot_cfg)
        self.model.opt.timestep = 0.005
        if (self.model.nq, self.model.nv, self.model.nu) != (36, 35, 29):
            raise ValueError("MimicLite requires the official free-root G1 29-DoF model")
        self.joint_ids = np.asarray([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self.joint_names
        ])
        self.actuator_ids = np.asarray([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in self.joint_names
        ])
        if np.any(self.joint_ids < 1) or np.any(self.actuator_ids < 0):
            raise ValueError("MimicLite official named joint/actuator mapping is incomplete")
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids].copy()
        self.qvel_ids = self.model.jnt_dofadr[self.joint_ids].copy()
        if not (
            np.array_equal(self.joint_ids, np.arange(1, 30))
            and np.array_equal(self.qpos_ids, np.arange(7, 36))
            and np.array_equal(self.qvel_ids, np.arange(6, 35))
            and np.array_equal(self.actuator_ids, np.arange(29))
            and self.model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
            and np.all(self.model.jnt_type[self.joint_ids] == mujoco.mjtJoint.mjJNT_HINGE)
        ):
            raise ValueError("MimicLite MJCF state/actuator order differs from native G1 29")
        if np.any(self.model.actuator_trnid[self.actuator_ids, 0] != self.joint_ids):
            raise ValueError("MimicLite actuators do not control their named G1 joints")
        self.body_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            for i in range(1, self.model.nbody)
        ]
        if any(name is None for name in self.body_names):
            raise ValueError("MimicLite reference bodies must have explicit names")
        self.body_ids = np.arange(1, self.model.nbody, dtype=int)
        body_names_simulation = list(self.config["body_names_simulation"])
        if len(set(body_names_simulation)) != len(body_names_simulation) or any(
            name not in self.body_names for name in body_names_simulation
        ):
            raise ValueError("MimicLite simulation body names do not match the official MJCF")
        motion_config = dict(self.config["motion"])
        self.future_steps = np.asarray(motion_config["future_steps"], dtype=int)
        if self.future_steps.ndim != 1 or not len(self.future_steps) or 0 not in self.future_steps:
            raise ValueError("MimicLite motion.future_steps must be a nonempty list containing 0")
        self.env = SimpleNamespace(
            state_processor=SimpleNamespace(joint_names=self.joint_names),
            num_actions=29,
            joint_names_simulation=self.joint_names_simulation,
            policy_joint_names=self.policy_joint_names,
            body_names_simulation=body_names_simulation,
            motion_config=motion_config,
            motion_future_steps=self.future_steps,
            motion_joint_names=self.joint_names,
            motion_body_names=self.body_names,
            motion_t=np.asarray([0], dtype=int),
            motion_data=None,
        )
        self.observations = {}
        for group_name, group_config in self.config["observation"].items():
            funcs = {}
            for name, options in group_config.items():
                options = dict(options)
                target = options.pop("_target_", name)
                if not str(target).startswith(("mimic_lite.", "hdmi.")) and "." in str(target):
                    raise ValueError(f"Unexpected non-MimicLite observation {target}")
                funcs[name] = Observation.resolve(target)(env=self.env, **options)
            self.observations[group_name] = funcs
        self.runtime = ONNXModule(str(Path(checkpoint).resolve()), providers="cpu")
        session = self.runtime.ort_session
        self.input_metadata = [
            {"name": item.name, "shape": list(item.shape), "type": item.type}
            for item in session.get_inputs()
        ]
        self.output_metadata = [
            {"name": item.name, "shape": list(item.shape), "type": item.type}
            for item in session.get_outputs()
        ]
        if len(self.runtime.in_keys) != len(self.input_metadata) or len(
            self.runtime.out_keys
        ) != len(self.output_metadata):
            raise ValueError("MimicLite ONNX sidecar binding count differs from model signature")
        self._input_zeros = {}
        for item, key, shape in zip(
            session.get_inputs(), self.runtime.in_keys, self.runtime.input_shapes
        ):
            dtype = {
                "tensor(float)": np.float32,
                "tensor(bool)": np.bool_,
                "tensor(int64)": np.int64,
                "tensor(int32)": np.int32,
            }.get(item.type)
            if dtype is None:
                raise ValueError(f"MimicLite unsupported ONNX input type {item.type}")
            self._input_zeros[key] = np.zeros(shape, dtype=dtype)
        unknown_inputs = [
            key for key in self.runtime.in_keys
            if key not in self.observations and key != "is_init"
            and ("next", key) not in self.runtime.out_keys
        ]
        if unknown_inputs:
            raise ValueError(f"MimicLite ONNX inputs lack observation/recurrent bindings: {unknown_inputs}")
        if "action" not in self.runtime.out_keys:
            raise ValueError("MimicLite ONNX is missing its action output")
        smoke = self.runtime({key: value.copy() for key, value in self._input_zeros.items()})
        _finite_array(smoke["action"], (29,), "ONNX smoke action")
        self._reference = None
        self._initialized = False
        self.report = {
            "initialized": True,
            "contract_verified": True,
            "providers": session.get_providers(),
            "input_metadata": self.input_metadata,
            "output_metadata": self.output_metadata,
            "input_keys": [list(key) if isinstance(key, tuple) else key for key in self.runtime.in_keys],
            "output_keys": [list(key) if isinstance(key, tuple) else key for key in self.runtime.out_keys],
            "actual_dimensions": {
                "observation_dimension": sum(int(np.prod(shape)) for key, shape in zip(
                    self.runtime.in_keys, self.runtime.input_shapes
                ) if key in self.observations),
                "reference_joint_dimension": 29,
                "policy_output_dimension": 29,
                "controlled_joint_dimension": 29,
                "actuator_dimension": 29,
                "joint_names": self.joint_names,
            },
            "motion_future_steps": self.future_steps.tolist(),
            "observation_configuration": self.config["observation"],
            "joint_names_simulation": self.joint_names_simulation,
            "policy_joint_names": self.policy_joint_names,
            "body_names_simulation": body_names_simulation,
            "qpos_addresses": self.qpos_ids.tolist(),
            "qvel_addresses": self.qvel_ids.tolist(),
            "actuator_ids": self.actuator_ids.tolist(),
            "default_joint_pos": self.default_joint_pos.tolist(),
            "action_scale": self.action_scale.tolist(),
            "joint_kp": self.kp.tolist(),
            "joint_kd": self.kd.tolist(),
            "torque_limit": self.torque_limit.tolist(),
            "control_frequency_hz": 50.0,
            "simulation_frequency_hz": 200.0,
            "ort_threads": int(os.environ["SIM2REAL_ORT_NUM_THREADS"]),
            "elastic_band_enabled": False,
            "recurrent_reset": "zero_at_segment_reset",
            "recurrent_input_keys": [key for key in self.runtime.in_keys
                                     if ("next", key) in self.runtime.out_keys],
            "observation_history_padding": "repeat_earliest_real_state",
        }

    def set_reference(self, qpos, qvel, fps: float = 50.0) -> None:
        positions = np.asarray(qpos, dtype=np.float32)
        velocities = np.asarray(qvel, dtype=np.float32)
        if positions.ndim != 2 or len(positions) < 2 or positions.shape[1:] != (36,):
            raise ValueError("MimicLite reference qpos must have shape (frames >= 2, 36)")
        velocities = _finite_array(velocities, (len(positions), 35), "reference qvel")
        if not np.isclose(fps, 50.0):
            raise ValueError("MimicLite reference must be resampled to the official 50 Hz")
        if not np.all(np.isfinite(positions)) or not np.allclose(
            np.linalg.norm(positions[:, 3:7], axis=1), 1.0, atol=1e-4
        ):
            raise ValueError("MimicLite reference must contain finite normalized wxyz root poses")
        mj = self._mujoco
        data = mj.MjData(self.model)
        body_pos, body_quat, body_lin_vel, body_ang_vel = [], [], [], []
        for position, velocity in zip(positions, velocities):
            data.qpos[:7] = position[:7]
            data.qpos[self.qpos_ids] = position[7:]
            data.qvel[:3] = velocity[:3]
            data.qvel[3:6] = Rotation.from_quat(position[[4, 5, 6, 3]]).inv().apply(velocity[3:6])
            data.qvel[self.qvel_ids] = velocity[6:]
            mj.mj_forward(self.model, data)
            body_pos.append(data.xpos[self.body_ids].copy())
            body_quat.append(data.xquat[self.body_ids].copy())
            spatial_velocity = np.empty((len(self.body_ids), 6), dtype=np.float64)
            for i, body_id in enumerate(self.body_ids):
                mj.mj_objectVelocity(self.model, data, mj.mjtObj.mjOBJ_BODY,
                                     int(body_id), spatial_velocity[i], 0)
            body_ang_vel.append(spatial_velocity[:, :3])
            body_lin_vel.append(spatial_velocity[:, 3:])
        self._reference = {
            "joint_pos": positions[:, 7:].copy(),
            "joint_vel": velocities[:, 6:].copy(),
            "body_pos_w": np.asarray(body_pos, dtype=np.float32),
            "body_quat_w": np.asarray(body_quat, dtype=np.float32),
            "body_lin_vel_w": np.asarray(body_lin_vel, dtype=np.float32),
            "body_ang_vel_w": np.asarray(body_ang_vel, dtype=np.float32),
        }
        self._initialized = False

    def _set_state(self, qpos, qvel) -> None:
        position, velocity = _validate_state(qpos, qvel)
        state = self.env.state_processor
        state.root_pos_w = position[:3]
        state.root_quat_w = position[3:7]
        state.joint_pos = position[7:]
        state.root_lin_vel_w = velocity[:3]
        state.root_ang_vel_b = velocity[3:6]
        state.joint_vel = velocity[6:]

    def _set_motion(self, index: int) -> None:
        if self._reference is None:
            raise ValueError("MimicLite reference must be set before reset or inference")
        if index < 0 or index >= len(self._reference["joint_pos"]):
            raise ValueError(f"MimicLite reference index is out of range: {index}")
        future = np.clip(index + self.future_steps, 0, len(self._reference["joint_pos"]) - 1)
        self.env.motion_t[:] = index
        self.env.motion_data = SimpleNamespace(**{
            name: value[future][None, ...] for name, value in self._reference.items()
        })

    def reset(self, qpos, qvel, *, previous_target=None, history_steps: int = 0) -> None:
        if history_steps < 0 or (history_steps and previous_target is None):
            raise ValueError("MimicLite warm-start history requires a previous target")
        self._set_state(qpos, qvel)
        self._set_motion(0)
        self.state_dict = {key: value.copy() for key, value in self._input_zeros.items()}
        self.state_dict["action"] = np.zeros(29, dtype=np.float32)
        for funcs in self.observations.values():
            for func in funcs.values():
                func.reset()
        if previous_target is not None:
            self.seed_action(previous_target, history_steps)
        self._initialized = True

    def seed_action(self, target, history_steps: int) -> int:
        if history_steps < 0:
            raise ValueError("MimicLite action history steps must be nonnegative")
        self.feedback_target(target)
        action_observations = [
            func for funcs in self.observations.values() for func in funcs.values()
            if type(func).__name__ == "prev_actions"
        ]
        applied = min(int(history_steps), max((func.steps for func in action_observations), default=0))
        for _ in range(applied):
            for func in action_observations:
                func.update(self.state_dict)
        return applied

    def feedback_target(self, target) -> None:
        values = _finite_array(target, (29,), "feedback target")
        self.state_dict["action"] = (
            (values[self.controlled_joint_indices]
             - self.default_joint_pos[self.controlled_joint_indices]) / self.action_scale
        ).astype(np.float32)

    def prepare_observations(self, index: int, qpos, qvel) -> dict[str, np.ndarray]:
        if not self._initialized:
            raise ValueError("MimicLite must be reset with the real state before inference")
        self._set_state(qpos, qvel)
        self._set_motion(index)
        observations = {}
        for name, funcs in self.observations.items():
            values = []
            for func in funcs.values():
                func.update(self.state_dict)
                value = self._normalize_observation(func.compute())
                if value.ndim != 1 or not np.all(np.isfinite(value)):
                    raise ValueError(f"MimicLite observation {name}/{type(func).__name__} is invalid")
                values.append(value)
            observations[name] = np.concatenate(values, axis=-1)
        return observations

    def step(self, index: int, qpos, qvel) -> tuple[np.ndarray, np.ndarray]:
        observations = self.prepare_observations(index, qpos, qvel)
        self.state_dict.update(observations)
        self.state_dict["is_init"] = np.zeros(1, dtype=bool)
        outputs = self.runtime(self.state_dict)
        if any(not np.all(np.isfinite(value)) for value in outputs.values()):
            raise ValueError("MimicLite policy returned a nonfinite output")
        raw_action = _finite_array(outputs["action"], (29,), "policy action")
        for key, value in outputs.items():
            if isinstance(key, tuple) and len(key) == 2 and key[0] == "next":
                if not np.all(np.isfinite(value)):
                    raise ValueError(f"MimicLite recurrent output {key} is nonfinite")
                self.state_dict[key[1]] = value
        self.state_dict["action"] = raw_action.copy()
        target = self.default_joint_pos.copy()
        target[self.controlled_joint_indices] += raw_action * self.action_scale
        self.report["observation_group_dimensions"] = {
            name: len(value) for name, value in observations.items()
        }
        return _finite_array(target, (29,), "policy target"), raw_action
