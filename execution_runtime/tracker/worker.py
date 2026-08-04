from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import types

import numpy as np
from scipy.spatial.transform import Rotation

from execution_runtime.metrics import joint_limit_diagnostics


SONIC_ISAAC_TO_MJ = np.array(
    [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28]
)
SONIC_MJ_TO_ISAAC = np.array(
    [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
)
SONIC_DEFAULT = np.array(
    [-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
     0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0],
    dtype=np.float32,
)
HACT_IN_MJ = np.r_[0:13, 15:19, 22:26]
HACT_DEFAULT = np.array(
    [-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0] + [0] * 8,
    dtype=np.float32,
)


def _resolve(root: Path, value: str) -> Path:
    path = Path(os.path.expandvars(value))
    return path if path.is_absolute() else root / path


def _joint_error_indices() -> np.ndarray:
    return np.r_[0:19, 22:26]


def _quat_tilt_deg(wxyz: np.ndarray) -> np.ndarray:
    quat = np.asarray(wxyz, dtype=np.float64)
    quat /= np.clip(np.linalg.norm(quat, axis=1, keepdims=True), 1e-9, None)
    up_z = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    return np.degrees(np.arccos(np.clip(up_z, -1.0, 1.0)))


def _projected_gravity(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat / max(float(np.linalg.norm(quat)), 1e-9)
    return -np.array(
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
        dtype=np.float32,
    )


def _quat_6d_relative(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    relative = Rotation.from_quat(current[[1, 2, 3, 0]]).inv() * Rotation.from_quat(
        target[[1, 2, 3, 0]]
    )
    return relative.as_matrix().astype(np.float32)[:, :2].reshape(-1)


def _future(values: np.ndarray, index: int, count: int, step: int) -> np.ndarray:
    return values[np.minimum(index + np.arange(count) * step, len(values) - 1)]


def _heading_local(quat: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    w, x, y, z = quat / max(float(np.linalg.norm(quat)), 1e-9)
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    c, s = np.cos(yaw), np.sin(yaw)
    out = vectors.copy()
    out[..., 0] = c*vectors[..., 0] + s*vectors[..., 1]
    out[..., 1] = -s*vectors[..., 0] + c*vectors[..., 1]
    return out


def _hact_keypoints(data, body_ids: list[int]) -> np.ndarray:
    offsets = np.array(
        [[0.0415, 0.003, 0], [0.0415, -0.003, 0], [0.0039635, 0, 0.4]]
    )
    return np.stack([
        data.xpos[body_id] + data.xmat[body_id].reshape(3, 3) @ offset
        for body_id, offset in zip(body_ids, offsets)
    ]).astype(np.float32)


def _sonic_gains() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    natural = 10 * 2 * np.pi
    stiffness = {
        "5020": 0.003609725*natural**2,
        "7520_14": 0.010177520*natural**2,
        "7520_22": 0.025101925*natural**2,
        "4010": 0.00425*natural**2,
    }
    damping = {
        "5020": 4*0.003609725*natural,
        "7520_14": 4*0.010177520*natural,
        "7520_22": 4*0.025101925*natural,
        "4010": 4*0.00425*natural,
    }
    effort = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}
    motors = (
        ["7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020"] * 2
        + ["7520_14", "5020", "5020"] + ["5020"]*5 + ["4010"]*2
        + ["5020"]*5 + ["4010"]*2
    )
    scale = np.array([0.25*effort[name]/stiffness[name] for name in motors])
    kp = np.array([stiffness[name] for name in motors])
    kd = np.array([damping[name] for name in motors])
    for index in (4, 5, 10, 11, 13, 14):
        kp[index] *= 2
        kd[index] *= 2
    return scale, kp, kd


def _tracking_metrics(
    actual_qpos: np.ndarray,
    actual_qvel: np.ndarray,
    reference_qpos: np.ndarray,
    model,
    foot_positions: np.ndarray | None,
    control_dt: float,
    joint_ids: np.ndarray | None = None,
) -> dict:
    expected = len(reference_qpos)
    steps = min(len(actual_qpos), expected)
    if steps == 0:
        return {
            "completed": False,
            "num_frames": 0,
            "fell": False,
            "early_terminated": True,
            "failure_reason": "no_playback_frames",
            "metrics": {},
        }
    actual_qpos = np.asarray(actual_qpos[:steps], dtype=np.float32)
    actual_qvel = np.asarray(actual_qvel[:steps], dtype=np.float32)
    reference_qpos = np.asarray(reference_qpos[:steps], dtype=np.float32)
    common = _joint_error_indices()
    joint_error = np.abs(actual_qpos[:, 7:][:, common] - reference_qpos[:, 7:][:, common])
    root_height_error = np.abs(actual_qpos[:, 2] - reference_qpos[:, 2])
    root_position_error = np.linalg.norm(actual_qpos[:, :3] - reference_qpos[:, :3], axis=1)
    rotation_error = (
        Rotation.from_quat(actual_qpos[:, [4, 5, 6, 3]])
        * Rotation.from_quat(reference_qpos[:, [4, 5, 6, 3]]).inv()
    ).magnitude()
    fell = bool(np.any(actual_qpos[:, 2] < 0.20) or np.any(_quat_tilt_deg(actual_qpos[:, 3:7]) > 120.0))
    finite = bool(np.all(np.isfinite(actual_qpos)) and np.all(np.isfinite(actual_qvel)))

    joint_ids = np.arange(1, 30) if joint_ids is None else np.asarray(joint_ids)
    limits = np.asarray(model.jnt_range[joint_ids], dtype=np.float32)
    joints = actual_qpos[:, 7:36]
    limit_report = joint_limit_diagnostics(
        joints,
        limits,
        [str(model.joint(int(index)).name or f"joint_{index}") for index in joint_ids],
    )
    violation_frames = int(limit_report["violation_frames"])

    foot_slip = 0.0
    foot_slip_mean_mps = 0.0
    if foot_positions is not None and len(foot_positions) >= steps:
        feet = np.asarray(foot_positions[:steps], dtype=np.float32)
        floor = np.min(feet[..., 2], axis=0, keepdims=True)
        contact = feet[..., 2] <= floor + 0.03
        delta = np.linalg.norm(np.diff(feet[..., :2], axis=0), axis=2)
        both_contact = contact[1:] & contact[:-1]
        values = delta[both_contact]
        if values.size:
            foot_slip = float(np.sum(values))
            foot_slip_mean_mps = float(np.mean(values) / control_dt)

    early = steps < expected
    completed = bool(not early and not fell and finite)
    failure = None
    if not finite:
        failure = "non_finite_policy_playback"
    elif fell:
        failure = "fall_detected"
    elif early:
        failure = f"early_termination:{steps}/{expected}"
    return {
        "completed": completed,
        "num_frames": int(steps),
        "fell": fell,
        "early_terminated": early,
        "failure_reason": failure,
        "joint_limit_violation_frames": violation_frames,
        "diagnostics": {"joint_limit_diagnostics": limit_report},
        "metrics": {
            "maje": float(np.mean(joint_error)),
            "root_height_error": float(np.mean(root_height_error)),
            "root_pos_error": float(np.mean(root_position_error)),
            "root_rot_error": float(np.mean(rotation_error)),
            "velocity_error": 0.0,
            "accel_error": 0.0,
            "success_margin": float(np.min(actual_qpos[:, 2]) - 0.20),
            "phase_lag_frame": 0,
            "num_steps": int(steps),
            "max_abs_roll": float(
                np.max(
                    np.abs(
                        Rotation.from_quat(actual_qpos[:, [4, 5, 6, 3]]).as_euler("xyz")[:, 0]
                    )
                )
            ),
            "max_abs_pitch": float(
                np.max(
                    np.abs(
                        Rotation.from_quat(actual_qpos[:, [4, 5, 6, 3]]).as_euler("xyz")[:, 1]
                    )
                )
            ),
            "mean_qvel_norm": float(np.mean(np.linalg.norm(actual_qvel[:, 6:], axis=1))),
            "max_qvel_norm": float(np.max(np.linalg.norm(actual_qvel[:, 6:], axis=1))),
            "mean_root_velocity_norm": float(np.mean(np.linalg.norm(actual_qvel[:, :3], axis=1))),
            "max_root_velocity_norm": float(np.max(np.linalg.norm(actual_qvel[:, :3], axis=1))),
            "foot_sliding": foot_slip,
            "foot_sliding_mean_mps": foot_slip_mean_mps,
            "joint_limit_violation_frames": violation_frames,
            "joint_limit_violation_frame_ratio": violation_frames / float(steps),
        },
    }


class Worker:
    def __init__(self, repo_root: Path, profile_path: Path) -> None:
        from execution_runtime.tracker.adapter import load_tracker_spec

        self.repo_root = repo_root
        self.spec = load_tracker_spec(str(profile_path))
        self.session = None
        self.decoder_session = None
        self.model = None
        self.actor = None
        self.holomotion_runner = None

    def initialize(self) -> dict:
        import mujoco

        checkpoint = _resolve(self.repo_root, self.spec.checkpoint)
        model_path = _resolve(self.repo_root, self.spec.robot_model)
        upstream = _resolve(self.repo_root, self.spec.upstream_root)
        if not upstream.exists():
            raise FileNotFoundError(f"upstream root not found: {upstream}")
        if self.spec.upstream_revision:
            revision = subprocess.check_output(
                ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
            ).strip()
            if revision != self.spec.upstream_revision:
                raise ValueError(
                    f"upstream revision mismatch: profile={self.spec.upstream_revision}, actual={revision}"
                )
        if self.spec.adapter_type == "hact":
            return self._initialize_hact(mujoco, checkpoint, model_path)
        if self.spec.adapter_type == "holomotion":
            return self._initialize_holomotion(mujoco, checkpoint, model_path, upstream)
        import onnxruntime as ort
        if self.spec.adapter_type == "sonic":
            return self._initialize_sonic(ort, mujoco, checkpoint, model_path)
        self.session = ort.InferenceSession(str(checkpoint), providers=["CPUExecutionProvider"])
        input_meta = self.session.get_inputs()[0]
        output_meta = self.session.get_outputs()[0]
        observation_dim = int(input_meta.shape[-1])
        action_dim = int(output_meta.shape[-1])
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        joint_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, index)
            for index in range(1, self.model.njnt)
        ]
        actuator_joint_names = [
            mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                int(self.model.actuator_trnid[index, 0]),
            )
            for index in range(self.model.nu)
        ]
        actual = {
            "observation_dimension": observation_dim,
            "reference_joint_dimension": int(self.model.nq - 7),
            "policy_output_dimension": action_dim,
            "controlled_joint_dimension": int(self.model.nv - 6),
            "actuator_dimension": int(self.model.nu),
            "joint_names": joint_names,
            "actuator_joint_names": actuator_joint_names,
        }
        expected = {
            "observation_dimension": self.spec.observation_dimension,
            "reference_joint_dimension": self.spec.reference_joint_dimension,
            "policy_output_dimension": self.spec.policy_output_dimension,
            "controlled_joint_dimension": self.spec.controlled_joint_dimension,
            "actuator_dimension": self.spec.actuator_dimension,
        }
        mismatches = [
            f"{key}: profile={expected[key]} actual={value}"
            for key, value in actual.items()
            if key in expected and expected[key] is not None and int(expected[key]) != value
        ]
        if input_meta.name != self.spec.input_name:
            mismatches.append(f"input_name: profile={self.spec.input_name} actual={input_meta.name}")
        if self.spec.output_name and output_meta.name != self.spec.output_name:
            mismatches.append(f"output_name: profile={self.spec.output_name} actual={output_meta.name}")
        if self.spec.native_joint_names and joint_names != self.spec.native_joint_names:
            mismatches.append("joint_order: profile native_joint_names differ from MuJoCo model")
        if self.spec.native_joint_names and actuator_joint_names != self.spec.native_joint_names:
            mismatches.append("actuator_order: profile native_joint_names differ from MuJoCo actuators")
        if mismatches:
            raise ValueError("checkpoint contract mismatch: " + "; ".join(mismatches))
        probe = self.session.run(None, {input_meta.name: np.zeros((1, observation_dim), np.float32)})[0]
        if probe.shape != (1, action_dim) or not np.all(np.isfinite(probe)):
            raise ValueError(f"real checkpoint smoke inference failed: output={probe.shape}")
        return {
            "initialized": True,
            "contract_verified": True,
            "tracker_id": self.spec.name,
            "checkpoint": str(checkpoint),
            "input_name": input_meta.name,
            "output_name": output_meta.name,
            "actual_dimensions": actual,
            "expected_dimensions": expected,
            "providers": self.session.get_providers(),
        }

    def _initialize_hact(self, mujoco, checkpoint: Path, model_path: Path) -> dict:
        import torch
        from execution_runtime.tracker.external import G1_29_JOINT_NAMES

        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
        self.actor = torch.nn.Sequential(
            torch.nn.Linear(1821, 512), torch.nn.ELU(),
            torch.nn.Linear(512, 256), torch.nn.ELU(),
            torch.nn.Linear(256, 128), torch.nn.ELU(),
            torch.nn.Linear(128, 21),
        )
        self.actor.load_state_dict({
            key.removeprefix("actor."): value
            for key, value in state.items()
            if key.startswith("actor.")
        })
        self.actor.eval()
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.model.opt.timestep = 0.001
        joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in G1_29_JOINT_NAMES
        ]
        actuator_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in G1_29_JOINT_NAMES
        ]
        if min(joint_ids) < 0 or min(actuator_ids) < 0:
            raise ValueError("H-ACT G1 joint or actuator mapping failed")
        actual = {
            "observation_dimension": 1821,
            "reference_joint_dimension": 29,
            "policy_output_dimension": 21,
            "controlled_joint_dimension": 29,
            "actuator_dimension": 29,
            "joint_names": G1_29_JOINT_NAMES,
        }
        expected = {
            "observation_dimension": self.spec.observation_dimension,
            "reference_joint_dimension": self.spec.reference_joint_dimension,
            "policy_output_dimension": self.spec.policy_output_dimension,
            "controlled_joint_dimension": self.spec.controlled_joint_dimension,
            "actuator_dimension": self.spec.actuator_dimension,
        }
        mismatches = [
            f"{name}: profile={expected[name]} actual={actual[name]}"
            for name in expected
            if expected[name] is not None and int(expected[name]) != int(actual[name])
        ]
        if self.spec.native_joint_names != G1_29_JOINT_NAMES:
            mismatches.append("joint_order: profile native_joint_names differ from H-ACT")
        with torch.inference_mode():
            probe = self.actor(torch.zeros((1, 1821), dtype=torch.float32)).numpy()
        if probe.shape != (1, 21) or not np.all(np.isfinite(probe)):
            mismatches.append(f"checkpoint smoke output: {probe.shape}")
        if mismatches:
            raise ValueError("H-ACT profile mismatch: " + "; ".join(mismatches))
        return {
            "initialized": True,
            "contract_verified": True,
            "tracker_id": self.spec.name,
            "checkpoint": str(checkpoint),
            "input_name": "obs",
            "output_name": "action",
            "actual_dimensions": actual,
            "expected_dimensions": expected,
            "providers": ["PyTorchExecutionProvider:CPU"],
        }

    def _initialize_holomotion(
        self, mujoco, checkpoint: Path, model_path: Path, upstream: Path
    ) -> dict:
        from execution_runtime.tracker.external import G1_29_JOINT_NAMES

        sys.path.insert(0, str(upstream / "src"))
        from omg.tracking.holomotion.runner import HoloMotionRolloutRunner

        substeps = int(round(
            float(self.spec.simulation_frequency_hz) / float(self.spec.control_frequency_hz)
        ))
        self.holomotion_runner = HoloMotionRolloutRunner(
            holomotion_onnx=checkpoint,
            target_fps=float(self.spec.control_frequency_hz),
            robot_xml=model_path,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            control_substeps=substeps,
            video=False,
        )
        self.model = self.holomotion_runner.model
        input_meta = self.holomotion_runner.session.get_inputs()[0]
        output_meta = self.holomotion_runner.session.get_outputs()[0]
        actual = {
            "observation_dimension": int(input_meta.shape[-1]),
            "reference_joint_dimension": 29,
            "policy_output_dimension": int(output_meta.shape[-1]),
            "controlled_joint_dimension": 29,
            "actuator_dimension": 29,
            "joint_names": G1_29_JOINT_NAMES,
        }
        expected = {
            "observation_dimension": self.spec.observation_dimension,
            "reference_joint_dimension": self.spec.reference_joint_dimension,
            "policy_output_dimension": self.spec.policy_output_dimension,
            "controlled_joint_dimension": self.spec.controlled_joint_dimension,
            "actuator_dimension": self.spec.actuator_dimension,
        }
        mismatches = [
            f"{name}: profile={expected[name]} actual={actual[name]}"
            for name in expected
            if expected[name] is not None and int(expected[name]) != int(actual[name])
        ]
        if self.spec.native_joint_names != G1_29_JOINT_NAMES:
            mismatches.append("joint_order: profile native_joint_names differ from HoloMotion")
        joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in G1_29_JOINT_NAMES
        ]
        if min(joint_ids) < 0:
            mismatches.append("HoloMotion G1 joint mapping failed")
        if mismatches:
            raise ValueError("HoloMotion profile mismatch: " + "; ".join(mismatches))
        return {
            "initialized": True,
            "contract_verified": True,
            "tracker_id": self.spec.name,
            "checkpoint": str(checkpoint),
            "input_name": input_meta.name,
            "output_name": output_meta.name,
            "actual_dimensions": actual,
            "expected_dimensions": expected,
            "providers": self.holomotion_runner.session.get_providers(),
        }

    def _initialize_sonic(self, ort, mujoco, checkpoint: Path, model_path: Path) -> dict:
        decoder = _resolve(self.repo_root, self.spec.secondary_checkpoint)
        self.session = ort.InferenceSession(str(checkpoint), providers=["CPUExecutionProvider"])
        self.decoder_session = ort.InferenceSession(str(decoder), providers=["CPUExecutionProvider"])
        encoder_input, encoder_output = self.session.get_inputs()[0], self.session.get_outputs()[0]
        decoder_input, decoder_output = (
            self.decoder_session.get_inputs()[0],
            self.decoder_session.get_outputs()[0],
        )
        signatures = (
            (encoder_input.name, encoder_input.shape, "obs_dict", [1, 1762]),
            (encoder_output.name, encoder_output.shape, "encoded_tokens", [1, 64]),
            (decoder_input.name, decoder_input.shape, "obs_dict", [1, 994]),
            (decoder_output.name, decoder_output.shape, "action", [1, 29]),
        )
        mismatches = [
            f"{actual_name}/{actual_shape} != {expected_name}/{expected_shape}"
            for actual_name, actual_shape, expected_name, expected_shape in signatures
            if actual_name != expected_name or list(actual_shape) != expected_shape
        ]
        if mismatches:
            raise ValueError("SONIC checkpoint contract mismatch: " + "; ".join(mismatches))
        token = self.session.run(
            ["encoded_tokens"], {"obs_dict": np.zeros((1, 1762), np.float32)}
        )[0]
        action = self.decoder_session.run(
            ["action"], {"obs_dict": np.zeros((1, 994), np.float32)}
        )[0]
        if token.shape != (1, 64) or action.shape != (1, 29):
            raise ValueError("SONIC smoke inference returned unexpected shapes")
        if not np.all(np.isfinite(token)) or not np.all(np.isfinite(action)):
            raise ValueError("SONIC smoke inference returned non-finite values")

        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        from execution_runtime.tracker.external import G1_29_JOINT_NAMES

        joints = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in G1_29_JOINT_NAMES
        ]
        actuators = [
            mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name.removesuffix("_joint"),
            )
            for name in G1_29_JOINT_NAMES
        ]
        if min(joints) < 0 or min(actuators) < 0:
            raise ValueError("SONIC G1 joint or actuator mapping failed")
        actual = {
            "observation_dimension": 1762,
            "decoder_observation_dimension": 994,
            "encoder_output_dimension": 64,
            "reference_joint_dimension": 29,
            "policy_output_dimension": 29,
            "controlled_joint_dimension": 29,
            "actuator_dimension": 29,
            "joint_names": G1_29_JOINT_NAMES,
        }
        expected = {
            "observation_dimension": self.spec.observation_dimension,
            "reference_joint_dimension": self.spec.reference_joint_dimension,
            "policy_output_dimension": self.spec.policy_output_dimension,
            "controlled_joint_dimension": self.spec.controlled_joint_dimension,
            "actuator_dimension": self.spec.actuator_dimension,
        }
        mismatches = [
            f"{name}: profile={expected[name]} actual={actual[name]}"
            for name in expected
            if expected[name] is not None and int(expected[name]) != int(actual[name])
        ]
        if self.spec.native_joint_names != G1_29_JOINT_NAMES:
            mismatches.append("joint_order: profile native_joint_names differ from SONIC")
        if mismatches:
            raise ValueError("SONIC profile mismatch: " + "; ".join(mismatches))
        return {
            "initialized": True,
            "contract_verified": True,
            "tracker_id": self.spec.name,
            "checkpoint": str(checkpoint),
            "secondary_checkpoint": str(decoder),
            "input_name": "obs_dict",
            "output_name": "action",
            "actual_dimensions": actual,
            "expected_dimensions": expected,
            "providers": self.session.get_providers(),
        }

    @staticmethod
    def _load_reference(path: str):
        with np.load(path) as data:
            return data["qpos"].copy(), data["qvel"].copy(), float(data["fps"])

    @staticmethod
    def _load_state(path: str):
        with np.load(path) as data:
            return {key: data[key].copy() for key in data.files}

    @staticmethod
    def _save_state(path: str, qpos: np.ndarray, qvel: np.ndarray) -> None:
        np.savez(
            path,
            root_pos=qpos[:3],
            root_quat=qpos[3:7],
            dof_pos=qpos[7:36],
            root_lin_vel=qvel[:3],
            root_ang_vel=qvel[3:6],
            dof_vel=qvel[6:35],
        )

    def track(self, command: dict) -> dict:
        qpos, qvel, fps = self._load_reference(command["reference_path"])
        state = self._load_state(command["state_path"])
        trajectory = None
        if self.spec.adapter_type == "opentrack":
            report, final_qpos, final_qvel, trajectory = self._track_opentrack(qpos, qvel, state, fps)
        elif self.spec.adapter_type == "twist2":
            report, final_qpos, final_qvel, trajectory = self._track_twist2(qpos, qvel, state, fps)
        elif self.spec.adapter_type == "sonic":
            report, final_qpos, final_qvel, trajectory = self._track_sonic(qpos, qvel, state, fps)
        elif self.spec.adapter_type == "hact":
            report, final_qpos, final_qvel, trajectory = self._track_hact(qpos, qvel, state, fps)
        elif self.spec.adapter_type == "holomotion":
            report, final_qpos, final_qvel, trajectory = self._track_holomotion(qpos, qvel, state, fps)
        else:
            raise ValueError(f"unsupported external adapter_type: {self.spec.adapter_type}")
        traj_path = command.get("trajectory_output_path")
        if traj_path and trajectory is not None and len(trajectory) > 0:
            np.savez(traj_path, qpos=np.asarray(trajectory, dtype=np.float32))
        report.update(
            {
                "tracker_id": self.spec.name,
                "checkpoint": str(_resolve(self.repo_root, self.spec.checkpoint)),
                "observation_dimension": self.spec.observation_dimension,
                "reference_dimension": self.spec.reference_joint_dimension,
                "action_dimension": self.spec.policy_output_dimension,
                "actuator_dimension": self.spec.actuator_dimension,
            }
        )
        self._save_state(command["output_state_path"], final_qpos, final_qvel)
        return report

    def _track_sonic(self, qpos, qvel, state, fps):
        import mujoco
        from execution_runtime.tracker.external import G1_29_JOINT_NAMES

        if self.session is None or self.decoder_session is None or self.model is None:
            raise RuntimeError("SONIC worker is not initialized")
        model = self.model
        data = mujoco.MjData(model)
        joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in G1_29_JOINT_NAMES
        ]
        qpos_ids = np.array([model.jnt_qposadr[index] for index in joint_ids])
        qvel_ids = np.array([model.jnt_dofadr[index] for index in joint_ids])
        actuator_ids = np.array([
            mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_ACTUATOR, name.removesuffix("_joint")
            )
            for name in G1_29_JOINT_NAMES
        ])
        foot_ids = np.array([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("left_ankle_roll_link", "right_ankle_roll_link")
        ])
        ref_mj = qpos[:, 7:36].astype(np.float32)
        ref_isaac = ref_mj[:, SONIC_MJ_TO_ISAAC]
        ref_dq_isaac = np.gradient(ref_isaac, 1.0 / fps, axis=0).astype(np.float32)
        ref_quat = qpos[:, 3:7].astype(np.float32)
        ref_quat /= np.clip(np.linalg.norm(ref_quat, axis=1, keepdims=True), 1e-8, None)

        mujoco.mj_resetData(model, data)
        data.qpos[:3] = state["root_pos"]
        data.qpos[3:7] = state["root_quat"]
        data.qpos[qpos_ids] = state["dof_pos"]
        data.qvel[:3] = state["root_lin_vel"]
        data.qvel[3:6] = state["root_ang_vel"]
        data.qvel[qvel_ids] = state["dof_vel"]
        mujoco.mj_forward(model, data)

        first_q = (ref_mj[0] - SONIC_DEFAULT)[SONIC_MJ_TO_ISAAC]
        history = [{
            "ang": np.zeros(3, np.float32),
            "q": first_q,
            "dq": np.zeros(29, np.float32),
            "action": np.zeros(29, np.float32),
            "gravity": _projected_gravity(ref_quat[0]),
        } for _ in range(10)]
        lower_isaac = [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18]
        wrist_isaac = [23, 25, 27, 24, 26, 28]
        scale, kp, kd = _sonic_gains()
        substeps = int(round(float(self.spec.simulation_frequency_hz) / float(self.spec.control_frequency_hz)))
        if substeps != 10:
            raise ValueError(f"SONIC requires 10 simulation substeps, got {substeps}")
        actual_qpos, actual_qvel, feet = [], [], []

        for index in range(len(qpos)):
            current_mj = data.qpos[qpos_ids].astype(np.float32)
            current_dq = data.qvel[qvel_ids].astype(np.float32)
            current_quat = data.qpos[3:7].astype(np.float32)
            history.append({
                "ang": data.qvel[3:6].astype(np.float32),
                "q": (current_mj - SONIC_DEFAULT)[SONIC_MJ_TO_ISAAC],
                "dq": current_dq[SONIC_MJ_TO_ISAAC],
                "action": history[-1]["action"],
                "gravity": _projected_gravity(current_quat),
            })
            history = history[-10:]
            orientations = np.concatenate([
                _quat_6d_relative(current_quat, target)
                for target in _future(ref_quat, index, 10, 5)
            ])
            encoder_obs = np.concatenate([
                np.zeros(4, np.float32),
                _future(ref_isaac, index, 10, 5).reshape(-1),
                _future(ref_dq_isaac, index, 10, 5).reshape(-1),
                qpos[index:index+1, 2],
                _future(qpos[:, 2:3], index, 10, 5).reshape(-1),
                orientations[:6],
                orientations,
                _future(ref_isaac[:, lower_isaac], index, 10, 5).reshape(-1),
                _future(ref_dq_isaac[:, lower_isaac], index, 10, 5).reshape(-1),
                np.zeros(9 + 12 + 720, np.float32),
                np.concatenate([
                    _quat_6d_relative(current_quat, target)
                    for target in _future(ref_quat, index, 10, 1)
                ]),
                _future(ref_isaac[:, wrist_isaac], index, 10, 1).reshape(-1),
            ]).astype(np.float32)
            if encoder_obs.shape != (1762,):
                raise ValueError(f"SONIC encoder observation shape {encoder_obs.shape}")
            token = self.session.run(
                ["encoded_tokens"], {"obs_dict": encoder_obs[None]}
            )[0].reshape(-1)
            decoder_obs = np.concatenate([
                token,
                np.concatenate([item["ang"] for item in history]),
                np.concatenate([item["q"] for item in history]),
                np.concatenate([item["dq"] for item in history]),
                np.concatenate([item["action"] for item in history]),
                np.concatenate([item["gravity"] for item in history]),
            ]).astype(np.float32)
            if decoder_obs.shape != (994,):
                raise ValueError(f"SONIC decoder observation shape {decoder_obs.shape}")
            action = self.decoder_session.run(
                ["action"], {"obs_dict": decoder_obs[None]}
            )[0].reshape(-1)
            if action.shape != (29,) or not np.all(np.isfinite(action)):
                raise ValueError("SONIC produced an invalid action")
            history[-1]["action"] = action.astype(np.float32)
            target = SONIC_DEFAULT + action[SONIC_ISAAC_TO_MJ] * scale
            for _ in range(substeps):
                torque = (target - data.qpos[qpos_ids])*kp - data.qvel[qvel_ids]*kd
                data.ctrl[:] = 0.0
                data.ctrl[actuator_ids] = torque
                mujoco.mj_step(model, data)
            actual_qpos.append(np.r_[data.qpos[:7], data.qpos[qpos_ids]])
            actual_qvel.append(np.r_[data.qvel[:6], data.qvel[qvel_ids]])
            feet.append(data.xpos[foot_ids].copy())
            if data.qpos[2] < 0.20 or _quat_tilt_deg(data.qpos[3:7][None])[0] > 120.0:
                break

        actual_qpos = np.asarray(actual_qpos, dtype=np.float32)
        actual_qvel = np.asarray(actual_qvel, dtype=np.float32)
        report = _tracking_metrics(
            actual_qpos,
            actual_qvel,
            qpos,
            model,
            np.asarray(feet, dtype=np.float32),
            1.0 / float(self.spec.control_frequency_hz),
            np.asarray(joint_ids),
        )
        final_qpos = actual_qpos[-1] if len(actual_qpos) else np.r_[
            state["root_pos"], state["root_quat"], state["dof_pos"]
        ]
        final_qvel = actual_qvel[-1] if len(actual_qvel) else np.r_[
            state["root_lin_vel"], state["root_ang_vel"], state["dof_vel"]
        ]
        return report, final_qpos, final_qvel, actual_qpos

    def _track_hact(self, qpos, qvel, state, fps):
        import mujoco
        import torch
        from execution_runtime.tracker.external import G1_29_JOINT_NAMES

        if self.actor is None or self.model is None:
            raise RuntimeError("H-ACT worker is not initialized")
        model = self.model
        data, ref_data = mujoco.MjData(model), mujoco.MjData(model)
        joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in G1_29_JOINT_NAMES
        ]
        qpos_ids = np.array([model.jnt_qposadr[index] for index in joint_ids])
        qvel_ids = np.array([model.jnt_dofadr[index] for index in joint_ids])
        actuator_ids = np.array([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in G1_29_JOINT_NAMES
        ])
        keypoint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link")
        ]
        foot_ids = np.array([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("left_ankle_roll_link", "right_ankle_roll_link")
        ])
        reference_points = []
        for frame in qpos:
            mujoco.mj_resetData(model, ref_data)
            ref_data.qpos[:7] = frame[:7]
            ref_data.qpos[qpos_ids] = frame[7:36]
            mujoco.mj_forward(model, ref_data)
            reference_points.append(_hact_keypoints(ref_data, keypoint_ids))
        reference_points = np.asarray(reference_points, dtype=np.float32)
        reference_velocity = np.gradient(
            reference_points, 1.0 / float(fps), axis=0
        ).astype(np.float32)

        mujoco.mj_resetData(model, data)
        data.qpos[:3] = state["root_pos"]
        data.qpos[3:7] = state["root_quat"]
        data.qpos[qpos_ids] = state["dof_pos"]
        data.qvel[:3] = state["root_lin_vel"]
        data.qvel[3:6] = state["root_ang_vel"]
        data.qvel[qvel_ids] = state["dof_vel"]
        mujoco.mj_forward(model, data)
        history = np.zeros((25, 69), dtype=np.float32)
        last_action = np.zeros(21, dtype=np.float32)
        kp = np.array(
            [100, 100, 100, 150, 40, 40] * 2
            + [200, 200, 200] + [40, 40, 40, 40, 20, 20, 20] * 2
        )
        kd = np.array([5, 5, 5, 5, 2, 2] * 2 + [6, 6, 6] + [2] * 14)
        torque_limits = np.array(
            [200, 200, 200, 300, 40, 40] * 2
            + [200, 200, 200] + [40, 40, 18, 18, 10, 10, 10] * 2
        )
        substeps = int(round(
            float(self.spec.simulation_frequency_hz) / float(self.spec.control_frequency_hz)
        ))
        if substeps != 20:
            raise ValueError(f"H-ACT requires 20 simulation substeps, got {substeps}")
        actual_qpos, actual_qvel, feet = [], [], []
        with torch.inference_mode():
            for index in range(len(qpos)):
                dof_pos = data.qpos[qpos_ids][HACT_IN_MJ].astype(np.float32)
                dof_vel = data.qvel[qvel_ids][HACT_IN_MJ].astype(np.float32)
                quat = data.qpos[3:7].astype(np.float32)
                current_points = _hact_keypoints(data, keypoint_ids)
                task = np.concatenate([
                    _heading_local(quat, reference_points[index] - current_points).reshape(-1),
                    _heading_local(quat, reference_points[index] - data.qpos[:3]).reshape(-1),
                    _heading_local(quat, reference_velocity[index]).reshape(-1),
                ])
                observation = np.concatenate([
                    dof_pos, dof_vel, data.qvel[3:6], _projected_gravity(quat),
                    task, last_action, history.reshape(-1),
                ]).astype(np.float32)
                if observation.shape != (1821,):
                    raise ValueError(f"H-ACT observation shape {observation.shape}")
                raw = self.actor(torch.from_numpy(observation).unsqueeze(0)).numpy().reshape(-1)
                if raw.shape != (21,) or not np.all(np.isfinite(raw)):
                    raise ValueError("H-ACT produced an invalid action")
                previous_action = last_action
                last_action = (0.2*last_action + 0.8*raw).astype(np.float32)
                target = np.zeros(29, dtype=np.float32)
                target[HACT_IN_MJ] = HACT_DEFAULT + np.clip(last_action, -10, 10)*0.25
                history = np.vstack([np.concatenate([
                    dof_pos, dof_vel, data.qvel[3:6].astype(np.float32),
                    _projected_gravity(quat), previous_action,
                ]), history[:-1]])
                for _ in range(substeps):
                    torque = (target - data.qpos[qpos_ids])*kp - data.qvel[qvel_ids]*kd
                    data.ctrl[actuator_ids] = np.clip(torque, -torque_limits, torque_limits)
                    mujoco.mj_step(model, data)
                actual_qpos.append(np.r_[data.qpos[:7], data.qpos[qpos_ids]])
                actual_qvel.append(np.r_[data.qvel[:6], data.qvel[qvel_ids]])
                feet.append(data.xpos[foot_ids].copy())
                if data.qpos[2] < 0.20 or _quat_tilt_deg(data.qpos[3:7][None])[0] > 120.0:
                    break
        actual_qpos = np.asarray(actual_qpos, dtype=np.float32)
        actual_qvel = np.asarray(actual_qvel, dtype=np.float32)
        report = _tracking_metrics(
            actual_qpos, actual_qvel, qpos, model, np.asarray(feet, dtype=np.float32),
            1.0 / float(self.spec.control_frequency_hz), np.asarray(joint_ids),
        )
        final_qpos = actual_qpos[-1] if len(actual_qpos) else np.r_[
            state["root_pos"], state["root_quat"], state["dof_pos"]
        ]
        final_qvel = actual_qvel[-1] if len(actual_qvel) else np.r_[
            state["root_lin_vel"], state["root_ang_vel"], state["dof_vel"]
        ]
        return report, final_qpos, final_qvel, actual_qpos

    def _track_holomotion(self, qpos, qvel, state, fps):
        import mujoco
        from execution_runtime.tracker.external import G1_29_JOINT_NAMES

        runner = self.holomotion_runner
        if runner is None:
            raise RuntimeError("HoloMotion worker is not initialized")
        joint_ids = [
            mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in G1_29_JOINT_NAMES
        ]
        qvel_ids = np.array([runner.model.jnt_dofadr[index] for index in joint_ids])
        foot_ids = np.array([
            mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("left_ankle_roll_link", "right_ankle_roll_link")
        ])
        initial_qpos = np.r_[state["root_pos"], state["root_quat"], state["dof_pos"]]
        runner.clear_rollout_buffers(reset_initialized=True)
        runner.reset(initial_qpos)
        runner.data.qvel[:3] = state["root_lin_vel"]
        runner.data.qvel[3:6] = state["root_ang_vel"]
        runner.data.qvel[qvel_ids] = state["dof_vel"]
        mujoco.mj_forward(runner.model, runner.data)
        actual_qvel, feet = [], []

        def capture(*_):
            actual_qvel.append(np.r_[runner.data.qvel[:6], runner.data.qvel[qvel_ids]])
            feet.append(runner.data.xpos[foot_ids].copy())

        runner.run_reference_chunk(
            qpos,
            reference_fps=float(fps),
            qpos_ref_resampled=qpos,
            frame_callback=capture,
        )
        actual_qpos = np.asarray(runner.executed_qpos_36, dtype=np.float32)
        actual_qvel = np.asarray(actual_qvel, dtype=np.float32)
        report = _tracking_metrics(
            actual_qpos, actual_qvel, qpos, runner.model,
            np.asarray(feet, dtype=np.float32),
            1.0 / float(self.spec.control_frequency_hz), np.asarray(joint_ids),
        )
        return report, actual_qpos[-1], actual_qvel[-1], actual_qpos

    def _track_opentrack(self, qpos, qvel, state, fps):
        import mujoco
        from ml_collections import ConfigDict

        upstream = _resolve(self.repo_root, self.spec.upstream_root)
        os.environ["GLI_PATH"] = str(upstream)
        sys.path.insert(0, str(upstream))
        from track_mj.envs.g1_tracking.play.play_g1_env_tracking_general import (
            PlayG1TrackingGeneralEnv,
            State as OpenTrackState,
        )
        from track_mj.envs.g1_tracking.train.g1_env_tracking_general import (
            g1_tracking_general_task_config,
        )
        from track_mj.utils.dataset.traj_class import (
            Trajectory,
            TrajectoryData,
            TrajectoryInfo,
            TrajectoryModel,
        )

        model = mujoco.MjModel.from_xml_path(str(_resolve(self.repo_root, self.spec.robot_model)))
        samples = {
            "xpos": [], "xquat": [], "cvel": [], "subtree_com": [],
            "site_xpos": [], "site_xmat": [],
        }
        data = mujoco.MjData(model)
        for frame_qpos, frame_qvel in zip(qpos, qvel):
            data.qpos[:] = frame_qpos
            data.qvel[:] = frame_qvel
            mujoco.mj_forward(model, data)
            for key in samples:
                samples[key].append(np.asarray(getattr(data, key)).copy())
        joint_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
            for index in range(model.njnt)
        ]
        body_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index)
            for index in range(model.nbody)
        ]
        site_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, index)
            for index in range(model.nsite)
        ]
        trajectory = Trajectory(
            info=TrajectoryInfo(
                joint_names=joint_names,
                model=TrajectoryModel(
                    njnt=model.njnt,
                    jnt_type=np.array(model.jnt_type),
                    nbody=model.nbody,
                    body_rootid=np.array(model.body_rootid),
                    body_weldid=np.array(model.body_weldid),
                    body_mocapid=np.array(model.body_mocapid),
                    body_pos=np.array(model.body_pos),
                    body_quat=np.array(model.body_quat),
                    body_ipos=np.array(model.body_ipos),
                    body_iquat=np.array(model.body_iquat),
                    nsite=model.nsite,
                    site_bodyid=np.array(model.site_bodyid),
                    site_pos=np.array(model.site_pos),
                    site_quat=np.array(model.site_quat),
                ),
                frequency=fps,
                body_names=body_names,
                site_names=site_names,
            ),
            data=TrajectoryData(
                qpos=qpos,
                qvel=qvel,
                split_points=np.array([0, len(qpos)]),
                **{key: np.asarray(value) for key, value in samples.items()},
            ),
        )

        class HumaSkillOpenTrackEnv(PlayG1TrackingGeneralEnv):
            def prepare_trajectory(self, dataset_dict, recalculate_vel_in_reference_motion):
                self.ref_traj_names = [["humaskill", "skill"]]
                self.th = self.load_trajectory(trajectory, warn=False)
                return trajectory

        config_raw = json.loads(
            _resolve(self.repo_root, "assets/trackers/OpenTrack/checkpoints/config.json").read_text(
                encoding="utf-8"
            )
        )
        config = g1_tracking_general_task_config().env_config
        config.update(ConfigDict(config_raw["env_config"]))
        config.reference_traj_config.name = {"humaskill": ["skill"]}
        env = HumaSkillOpenTrackEnv(
            config=config,
            dt=1.0 / float(self.spec.control_frequency_hz),
            sim_dt=1.0 / float(self.spec.simulation_frequency_hz),
            use_viewer=False,
            use_renderer=False,
        )
        policy = self.session
        sim_state = env.reset()
        env.mj_data.qpos[:] = np.r_[state["root_pos"], state["root_quat"], state["dof_pos"]]
        env.mj_data.qvel[:] = np.r_[
            state["root_lin_vel"], state["root_ang_vel"], state["dof_vel"]
        ]
        mujoco.mj_forward(env.mj_model, env.mj_data)
        traj_data = env.th.get_current_traj_data(sim_state.info["traj_info"])
        obs, _ = env.get_obs(traj_data, sim_state.info)
        sim_state = OpenTrackState(sim_state.info, obs)

        actual_qpos, actual_qvel, feet = [], [], []
        foot_ids = np.asarray(env._feet_site_id)
        for _ in range(max(1, len(qpos) - 1)):
            action = policy.run(
                [self.spec.output_name],
                {self.spec.input_name: sim_state.obs["state"].reshape(1, -1).astype(np.float32)},
            )[0][0]
            sim_state = env.step(sim_state, action)
            actual_qpos.append(env.mj_data.qpos.copy())
            actual_qvel.append(env.mj_data.qvel.copy())
            feet.append(env.mj_data.site_xpos[foot_ids].copy())
        env.close()
        actual_qpos = np.asarray(actual_qpos)
        actual_qvel = np.asarray(actual_qvel)
        reference = qpos[1 : 1 + len(actual_qpos)]
        report = _tracking_metrics(
            actual_qpos, actual_qvel, reference, env.mj_model, np.asarray(feet),
            1.0 / float(self.spec.control_frequency_hz),
        )
        return report, actual_qpos[-1], actual_qvel[-1], actual_qpos

    def _track_twist2(self, qpos, qvel, state, fps):
        import mujoco
        upstream = _resolve(self.repo_root, self.spec.upstream_root)
        deploy = upstream / "deploy_real"
        sys.path.insert(0, str(deploy))
        if "redis" not in sys.modules and importlib.util.find_spec("redis") is None:
            redis_module = types.ModuleType("redis")
            redis_module.__spec__ = importlib.util.spec_from_loader("redis", loader=None)
            redis_module.Redis = None
            sys.modules["redis"] = redis_module
        module_path = deploy / "server_low_level_g1_sim.py"
        module_spec = importlib.util.spec_from_file_location("twist2_official_sim", module_path)
        module = importlib.util.module_from_spec(module_spec)
        assert module_spec and module_spec.loader
        module_spec.loader.exec_module(module)

        root_xyzw = qpos[:, [4, 5, 6, 3]]
        root_rotation = Rotation.from_quat(root_xyzw)
        local_vel = root_rotation.inv().apply(qvel[:, :3])
        local_ang_vel = root_rotation.inv().apply(qvel[:, 3:6])
        rpy = root_rotation.as_euler("xyz")
        mimic = np.concatenate(
            [
                local_vel[:, :2], qpos[:, 2:3], rpy[:, :2],
                local_ang_vel[:, 2:3], qpos[:, 7:36],
            ],
            axis=1,
        ).astype(np.float32)

        class NullViewer:
            def __init__(self):
                self.cam = types.SimpleNamespace(lookat=np.zeros(3), distance=2.0)
                self.opt = types.SimpleNamespace(flags={})

            def sync(self):
                pass

            def close(self):
                pass

        class ReferencePipeline:
            def __init__(self, owner):
                self.owner = owner
                self.operations = []

            def set(self, *args):
                self.operations.append(("set", args))
                return self

            def get(self, key):
                self.operations.append(("get", key))
                return self

            def execute(self):
                gets = [value for kind, value in self.operations if kind == "get"]
                self.operations = []
                if not gets:
                    return []
                index = min(self.owner.policy_step // 2, len(self.owner.reference) - 1)
                self.owner.capture()
                self.owner.policy_step += 1
                values = {
                    "action_body_unitree_g1_with_hands": self.owner.reference[index].tolist(),
                    "action_hand_left_unitree_g1_with_hands": [0.0] * 7,
                    "action_hand_right_unitree_g1_with_hands": [0.0] * 7,
                    "action_neck_unitree_g1_with_hands": [0.0] * 2,
                }
                return [json.dumps(values[key]) for key in gets]

        class ReferenceRedis:
            instance = None

            def __init__(self, *args, **kwargs):
                ReferenceRedis.instance = self
                self.reference = mimic
                self.policy_step = 0
                self.controller = None
                self.qpos = []
                self.qvel = []
                self.feet = []
                self._pipeline = ReferencePipeline(self)

            def pipeline(self):
                return self._pipeline

            def capture(self):
                if self.controller is None:
                    return
                data = self.controller.data
                self.qpos.append(data.qpos.copy())
                self.qvel.append(data.qvel.copy())
                body_ids = [
                    self.controller.model.body(name).id
                    for name in ("left_ankle_roll_link", "right_ankle_roll_link")
                ]
                self.feet.append(data.xpos[body_ids].copy())

        module.redis.Redis = ReferenceRedis
        module.mjv.launch_passive = lambda *args, **kwargs: NullViewer()
        controller = module.RealTimePolicyController(
            xml_file=str(_resolve(self.repo_root, self.spec.robot_model)),
            policy_path=str(_resolve(self.repo_root, self.spec.checkpoint)),
            device="cpu",
            record_video=False,
            record_proprio=False,
            measure_fps=False,
            limit_fps=False,
            policy_frequency=int(self.spec.control_frequency_hz),
        )
        redis_instance = ReferenceRedis.instance
        redis_instance.controller = controller
        initial_qpos = np.r_[state["root_pos"], state["root_quat"], state["dof_pos"]]
        initial_qvel = np.r_[state["root_lin_vel"], state["root_ang_vel"], state["dof_vel"]]

        def reset_with_state(this, _):
            this.data.qpos[:] = initial_qpos
            this.data.qvel[:] = initial_qvel
            mujoco.mj_forward(this.model, this.data)

        controller.reset = types.MethodType(reset_with_state, controller)
        controller.mujoco_default_dof_pos = initial_qpos
        controller.sim_duration = len(qpos) / float(fps)
        controller.run()

        actual_qpos = np.asarray(redis_instance.qpos)
        actual_qvel = np.asarray(redis_instance.qvel)
        reference_indices = np.minimum(np.arange(len(actual_qpos)) // 2, len(qpos) - 1)
        reference = qpos[reference_indices]
        report = _tracking_metrics(
            actual_qpos,
            actual_qvel,
            reference,
            controller.model,
            np.asarray(redis_instance.feet),
            1.0 / float(self.spec.control_frequency_hz),
        )
        expected = len(qpos) * 2
        if len(actual_qpos) < expected:
            report["completed"] = False
            report["early_terminated"] = True
            report["failure_reason"] = f"early_termination:{len(actual_qpos)}/{expected}"
        return report, controller.data.qpos.copy(), controller.data.qvel.copy(), actual_qpos


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--profile", required=True)
    args = parser.parse_args()
    protocol_stdout = sys.stdout
    worker = Worker(Path(args.repo_root).resolve(), Path(args.profile).resolve())
    with redirect_stdout(sys.stderr):
        for line in sys.stdin:
            try:
                command = json.loads(line)
                name = command.get("command")
                if name == "initialize":
                    response = {"ok": True, "report": worker.initialize()}
                elif name == "track":
                    response = {"ok": True, "report": worker.track(command)}
                elif name == "shutdown":
                    response = {"ok": True}
                    protocol_stdout.write(json.dumps(response) + "\n")
                    protocol_stdout.flush()
                    return
                else:
                    raise ValueError(f"unknown command: {name}")
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            protocol_stdout.write(json.dumps(response) + "\n")
            protocol_stdout.flush()


if __name__ == "__main__":
    main()
