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


def _handoff_alpha(index: int, steps: int, schedule: str) -> float:
    if steps <= 0 or index >= steps:
        return 1.0
    progress = min(1.0, max(0.0, float(index + 1) / float(steps)))
    if schedule == "linear":
        return progress
    if schedule == "smoothstep":
        return progress * progress * (3.0 - 2.0 * progress)
    raise ValueError(f"unsupported handoff ramp schedule: {schedule}")


def _handoff_settings(handoff) -> tuple[np.ndarray | None, int, str]:
    configured = dict(handoff or {})
    steps = max(0, int(configured.get("ramp_steps", 0) or 0))
    schedule = str(configured.get("ramp_schedule") or "smoothstep")
    previous = configured.get("previous_target")
    if previous is not None:
        previous = np.asarray(previous, dtype=np.float32)
        if previous.shape != (29,) or not np.all(np.isfinite(previous)):
            raise ValueError("handoff previous_target must be finite 29-DoF")
    elif steps:
        raise ValueError("handoff ramp requires previous_target")
    if schedule not in {"linear", "smoothstep"}:
        raise ValueError(f"unsupported handoff ramp schedule: {schedule}")
    return previous, steps, schedule


def _blend_handoff_target(
    target: np.ndarray,
    previous: np.ndarray | None,
    index: int,
    steps: int,
    schedule: str,
) -> tuple[np.ndarray, float | None]:
    current = np.asarray(target, dtype=np.float32)
    if previous is None or index >= steps:
        return current, None
    alpha = _handoff_alpha(index, steps, schedule)
    return ((1.0 - alpha) * previous + alpha * current).astype(np.float32), alpha


def _project_joint_target(
    target: np.ndarray,
    model,
    joint_ids: np.ndarray | list[int],
    safety_margin_rad: float,
) -> tuple[np.ndarray, dict]:
    """Keep native policy targets inside the real MuJoCo joint envelope.

    This is a command projection, not a metric relaxation: physical positions
    remain checked against the unmodified model limits after rollout.  The
    margin absorbs finite-step PD overshoot for references authored near a
    mechanical bound.
    """
    values = np.asarray(target, dtype=np.float32)
    ids = np.asarray(joint_ids, dtype=np.int64)
    margin = max(0.0, float(safety_margin_rad))
    if values.ndim != 1 or len(values) != len(ids):
        raise ValueError(
            f"joint target/model mismatch: target={values.shape}, joint_ids={ids.shape}"
        )
    limits = np.asarray(model.jnt_range[ids], dtype=np.float32)
    if limits.shape != (len(values), 2):
        raise ValueError(f"invalid MuJoCo joint limits: {limits.shape}")
    half_range = (limits[:, 1] - limits[:, 0]) * 0.5
    effective_margin = np.minimum(margin, np.maximum(half_range - 1e-6, 0.0))
    lower = limits[:, 0] + effective_margin
    upper = limits[:, 1] - effective_margin
    projected = np.clip(values, lower, upper).astype(np.float32)
    corrections = np.abs(projected - values)
    return projected, {
        "enabled": bool(margin > 0.0),
        "configured_margin_rad": margin,
        "effective_margin_min_rad": float(np.min(effective_margin)),
        "effective_margin_max_rad": float(np.max(effective_margin)),
        "clipped_joint_count": int(np.count_nonzero(corrections > 0.0)),
        "max_correction_rad": float(np.max(corrections, initial=0.0)),
    }


def _target_projection_summary(events: list[dict]) -> dict:
    if not events:
        return {
            "enabled": False,
            "control_steps": 0,
            "clipped_control_steps": 0,
            "clipped_joint_count": 0,
            "max_correction_rad": 0.0,
        }
    return {
        "enabled": bool(events[0].get("enabled", False)),
        "configured_margin_rad": events[0].get("configured_margin_rad"),
        "control_steps": len(events),
        "clipped_control_steps": sum(
            int(event.get("clipped_joint_count", 0) > 0) for event in events
        ),
        "clipped_joint_count": sum(
            int(event.get("clipped_joint_count", 0)) for event in events
        ),
        "max_correction_rad": max(
            (float(event.get("max_correction_rad", 0.0)) for event in events),
            default=0.0,
        ),
    }


def _warm_start_settings(warm_start) -> tuple[np.ndarray | None, int]:
    configured = dict(warm_start or {})
    if not bool(configured.get("enabled", False)):
        return None, 0
    if configured.get("mode") != "canonical_action_seed":
        raise ValueError("unsupported warm-start mode")
    target = np.asarray(configured.get("previous_target"), dtype=np.float32)
    if target.shape != (29,) or not np.all(np.isfinite(target)):
        raise ValueError("warm-start previous_target must be finite 29-DoF")
    return target, max(0, int(configured.get("history_steps", 0) or 0))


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
    def _evaluation_fall(self, qpos):
        config = getattr(self, "_evaluation_fall_config", None)
        if config is None:
            return bool(qpos[2] < .20 or _quat_tilt_deg(qpos[3:7][None])[0] > 120.)
        bad = (qpos[2] < float(config["min_root_height"])
               or _quat_tilt_deg(qpos[3:7][None])[0] > float(config["max_body_tilt"]))
        self._evaluation_fall_streak = getattr(self, "_evaluation_fall_streak", 0)+1 if bad else 0
        return self._evaluation_fall_streak >= int(config["consecutive_frames"])

    def _tracking_metrics(self, *args, **kwargs):
        report = _tracking_metrics(*args, **kwargs)
        config = getattr(self, "_evaluation_fall_config", None)
        if config is not None:
            report["native_fall_before_evaluation_override"] = report["fell"]
            fell = getattr(self, "_evaluation_fall_streak", 0) >= config["consecutive_frames"]
            report["fell"] = bool(fell)
            if fell:
                report.update(completed=False, failure_reason="fall_detected")
            elif report["failure_reason"] == "fall_detected":
                report["completed"] = not report["early_terminated"]
                report["failure_reason"] = None if report["completed"] else "early_termination"
            report["evaluation_fall_config"] = config
        if getattr(self, "_record_trajectory", False):
            actual, velocity, reference = (np.asarray(x) for x in args[:3])
            count = min(len(actual), len(velocity), len(reference))
            self._aligned_trajectory = dict(
                evaluation_qpos=actual[:count], evaluation_qvel=velocity[:count],
                reference_qpos=reference[:count], control_dt=np.array(args[5]))
        return report

    def __init__(self, repo_root: Path, profile_path: Path) -> None:
        from execution_runtime.tracker.adapter import load_tracker_spec

        self.repo_root = repo_root
        self.spec = load_tracker_spec(str(profile_path))
        self.session = None
        self.decoder_session = None
        self.model = None
        self.actor = None
        self.holomotion_runner = None
        self.mimiclite_policy = None
        self._perturbation_schedule = None
        self._perturbation_event = None

    def _prepare_perturbation_schedule(self, schedule, frame_count: int, fps: float) -> None:
        """Resolve the orchestrator's last-second schedule to a control step.

        The tracker applies the impulse after the physics substeps of that
        control step, matching the in-process GMT runner.  Keeping the same
        rule in every tracker worker is what makes the CHOREO-routed
        robustness comparison apples-to-apples.
        """
        self._perturbation_schedule = None
        self._perturbation_event = None
        if not schedule or not bool(schedule.get("enabled", True)):
            return
        spec = dict(schedule)
        magnitude = float(spec.get("magnitude", 0.0))
        time_from_end = float(spec.get("time_from_end_s", 0.0))
        direction = np.asarray(spec.get("direction", [1.0, 0.0, 0.0]), dtype=np.float64)
        if (
            direction.shape != (3,)
            or not np.all(np.isfinite(direction))
            or np.linalg.norm(direction) < 1e-8
        ):
            raise ValueError("perturbation direction must be a finite non-zero xyz vector")
        if not np.isfinite(magnitude) or magnitude < 0.0:
            raise ValueError("perturbation magnitude must be finite and non-negative")
        if not np.isfinite(time_from_end) or time_from_end < 0.0:
            raise ValueError("perturbation time_from_end_s must be finite and non-negative")
        direction = direction / np.linalg.norm(direction)
        control_dt = 1.0 / float(self.spec.control_frequency_hz)
        duration = max(0.0, (frame_count - 1) / float(fps))
        num_control_steps = max(1, int(np.ceil(duration / control_dt)))
        scheduled_step = max(
            0, (num_control_steps - 1) - int(round(time_from_end / control_dt))
        )
        self._perturbation_schedule = {
            **spec,
            "time_from_end_s": time_from_end,
            "magnitude": magnitude,
            "direction": direction.tolist(),
            "scheduled_control_step": int(scheduled_step),
            "num_control_steps": int(num_control_steps),
            "selection_basis": spec.get(
                "selection_basis", "seeded_uniform_last_second_before_boundary"
            ),
        }

    def _maybe_perturb(self, control_index: int, data) -> None:
        """Apply the scheduled velocity impulse once, after a control step."""
        schedule = self._perturbation_schedule
        if schedule is None or self._perturbation_event is not None:
            return None
        if int(control_index) != int(schedule["scheduled_control_step"]):
            return None
        qvel = getattr(data, "qvel", None)
        if qvel is None or np.asarray(qvel).shape[0] < 3:
            raise RuntimeError("perturbation target has no root linear velocity")
        qvel = np.asarray(qvel)
        before = qvel[:3].copy()
        qvel[:3] = before + float(schedule["magnitude"]) * np.asarray(
            schedule["direction"], dtype=np.float64
        )
        self._perturbation_event = {
            "kind": "velocity",
            "magnitude": float(schedule["magnitude"]),
            "direction": list(schedule["direction"]),
            "control_step": int(control_index),
            "time_from_end_s": float(schedule["time_from_end_s"]),
            "scheduled_control_step": int(schedule["scheduled_control_step"]),
            "num_control_steps": int(schedule["num_control_steps"]),
            "root_lin_vel_before": before.astype(float).tolist(),
            "root_lin_vel_after": qvel[:3].astype(float).tolist(),
            "selection_basis": schedule["selection_basis"],
        }
        return self._perturbation_event

    def initial_state(self) -> dict:
        import mujoco
        from execution_runtime.tracker.external import G1_29_JOINT_NAMES

        model = self.model
        if (
            model is None
            or self.spec.robot != "g1"
            or model.njnt < 30
            or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE
            or model.jnt_qposadr[0] != 0
            or model.jnt_dofadr[0] != 0
        ):
            raise ValueError("initial state requires a free-root G1 29-DoF model")
        joint_ids = np.array([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in G1_29_JOINT_NAMES
        ])
        if np.any(joint_ids < 1) or np.any(
            model.jnt_type[joint_ids] != mujoco.mjtJoint.mjJNT_HINGE
        ):
            raise ValueError("initial state requires all named G1 29-DoF hinge joints")
        # Named joints exclude SONIC's extra hand joints; MjData only reads model qpos0.
        data = mujoco.MjData(model)
        return {
            "source": "mujoco_model_qpos0",
            "robot": "g1",
            "joint_names": G1_29_JOINT_NAMES,
            "root_quat_order": "wxyz",
            "root_position_convention": "world",
            "root_pos": data.qpos[:3].tolist(),
            "root_quat": data.qpos[3:7].tolist(),
            "dof_pos": data.qpos[model.jnt_qposadr[joint_ids]].tolist(),
            "root_lin_vel": data.qvel[:3].tolist(),
            "root_ang_vel": data.qvel[3:6].tolist(),
            "dof_vel": data.qvel[model.jnt_dofadr[joint_ids]].tolist(),
        }

    def initialize(self) -> dict:
        import mujoco

        budget = int(os.environ.get("CHOREO_TRACKER_INFERENCE_THREADS", "0"))
        if budget and self.spec.adapter_type != "hact":
            import onnxruntime as ort
            if not 1 <= budget <= 4:
                raise ValueError("Tracker inference thread budget must be between 1 and 4")
            original_session = ort.InferenceSession
            def bounded_session(*args, **kwargs):
                options = kwargs.get("sess_options") or ort.SessionOptions()
                options.intra_op_num_threads = budget
                options.inter_op_num_threads = 1
                kwargs["sess_options"] = options
                return original_session(*args, **kwargs)
            ort.InferenceSession = bounded_session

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
        if self.spec.adapter_type == "mimiclite":
            return self._initialize_mimiclite(checkpoint, model_path, upstream)
        import onnxruntime as ort
        if self.spec.adapter_type == "protomotions_gtp":
            return self._initialize_protomotions_gtp(ort, checkpoint, model_path)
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

    def _initialize_mimiclite(self, checkpoint: Path, model_path: Path, upstream: Path) -> dict:
        from execution_runtime.tracker.mimiclite import MimicLitePolicy
        from execution_runtime.tracker.external import G1_29_JOINT_NAMES

        self.mimiclite_policy = MimicLitePolicy(
            upstream=upstream,
            config_path=_resolve(self.repo_root, self.spec.secondary_checkpoint),
            checkpoint=checkpoint,
            model_path=model_path,
        )
        self.model = self.mimiclite_policy.model
        report = dict(self.mimiclite_policy.report)
        actual = report["actual_dimensions"]
        for field in (
            "observation_dimension", "reference_joint_dimension", "policy_output_dimension",
            "controlled_joint_dimension", "actuator_dimension",
        ):
            expected = getattr(self.spec, field)
            if expected is not None and int(actual[field]) != expected:
                raise ValueError(f"MimicLite {field}: profile={expected} actual={actual[field]}")
        if self.spec.native_joint_names != G1_29_JOINT_NAMES:
            raise ValueError("MimicLite profile must use named G1 29-DoF joint order")
        if not np.allclose(self.spec.stiffness, self.mimiclite_policy.kp) or not np.allclose(
            self.spec.damping, self.mimiclite_policy.kd
        ):
            raise ValueError("MimicLite profile PD gains differ from frozen native policy config")
        if self.spec.control_frequency_hz != 50.0 or self.spec.reference_frequency_hz != 50.0:
            raise ValueError("MimicLite G1 requires 50 Hz policy and reference")
        if self.spec.simulation_frequency_hz != 200.0:
            raise ValueError("MimicLite G1 requires the official 200 Hz simulation timing")
        if self.spec.input_name != ",".join(item["name"] for item in report["input_metadata"]):
            raise ValueError("MimicLite profile input names differ from the real ONNX signature")
        if self.spec.output_name != "action":
            raise ValueError("MimicLite profile must select the action ONNX output")
        # Verify real FK-derived observation groups without advancing physics.
        neutral = self.model.qpos0.copy()
        velocity = np.zeros(35, dtype=np.float32)
        self.mimiclite_policy.set_reference(
            np.repeat(neutral[None], 2, axis=0), np.repeat(velocity[None], 2, axis=0), fps=50.0,
        )
        self.mimiclite_policy.reset(neutral, velocity)
        self.mimiclite_policy.step(0, neutral, velocity)
        report = dict(self.mimiclite_policy.report)
        return {**report, "tracker_id": self.spec.name, "checkpoint": str(checkpoint)}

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
        import onnxruntime as ort
        from execution_runtime.tracker.external import G1_29_JOINT_NAMES

        sys.path.insert(0, str(upstream / "src"))
        from omg.tracking.holomotion import runner as official

        substeps = int(round(
            float(self.spec.simulation_frequency_hz) / float(self.spec.control_frequency_hz)
        ))
        original_loader = official.load_holomotion_metadata
        if self.spec.observation_dimension == 604:
            from execution_runtime.tracker.holomotion_observation import load_metadata
            official.load_holomotion_metadata = lambda session: load_metadata(session, checkpoint.parent / "config.yaml")
        try:
            self.holomotion_runner = official.HoloMotionRolloutRunner(
                holomotion_onnx=checkpoint,
                target_fps=float(self.spec.control_frequency_hz),
                robot_xml=model_path,
                providers=[provider for provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
                           if provider in ort.get_available_providers()],
                control_substeps=substeps,
                video=False,
            )
        finally:
            official.load_holomotion_metadata = original_loader
        if self.spec.observation_dimension == 604:
            import yaml
            config = yaml.safe_load((checkpoint.parent / "config.yaml").read_text())
            training_context = config["algo"]["config"]["num_steps_per_env"]
            cache = next(item for item in self.holomotion_runner.session.get_inputs() if item.name == "past_key_values")
            if any(type(value) is not int or value <= 0 for value in (training_context, cache.shape[3])):
                raise ValueError("HoloMotion requires positive native training and KV context lengths")
            self.holomotion_context_length = min(training_context, cache.shape[3])
        self.model = self.holomotion_runner.model
        input_meta = next(item for item in self.holomotion_runner.session.get_inputs() if item.name == "obs")
        output_meta = next(item for item in self.holomotion_runner.session.get_outputs() if item.name == "actions")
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

    def _initialize_protomotions_gtp(self, ort, checkpoint: Path, model_path: Path) -> dict:
        import hashlib
        import yaml
        from execution_runtime.tracker.external import G1_29_JOINT_NAMES

        bridge = self.repo_root / "external/motion_sources/rl_models/protomotions_gtp_bridge/repo"
        revision = subprocess.check_output(["git", "-C", str(bridge), "rev-parse", "HEAD"], text=True).strip()
        if revision != "562c660763a66cc218648a6e9c77c7e70be764c6":
            raise ValueError(f"ProtoMotions deployment bridge revision changed: {revision}")
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != "f9a455ff0b2822b3d3f68e55b02cd7e21c601a84cf3173237b7bfaf494492846":
            raise ValueError("ProtoMotions G1 MJCF SHA256 mismatch")
        if str(bridge) not in sys.path:
            sys.path.insert(0, str(bridge))
        from pipeline.deploy.mujoco_runner import load_mujoco_model

        metadata = yaml.safe_load(_resolve(self.repo_root, self.spec.secondary_checkpoint).read_text())
        if (metadata["joint_names"] != G1_29_JOINT_NAMES
                or self.spec.native_joint_names != G1_29_JOINT_NAMES
                or metadata["robot"]["num_dofs"] != 29):
            raise ValueError("ProtoMotions G1 joint order differs from CHOREO")
        control = metadata["control"]
        timing = metadata["timing"]
        if (not np.allclose(control["stiffness"], self.spec.stiffness, rtol=1e-6)
                or not np.allclose(control["damping"], self.spec.damping, rtol=1e-6)
                or not np.isclose(timing["control_dt"], 1 / self.spec.control_frequency_hz)
                or not np.isclose(timing["physics_dt"], 1 / self.spec.simulation_frequency_hz)):
            raise ValueError("ProtoMotions GTP timing or PD gains differ from official YAML")
        self.model, _ = load_mujoco_model(
            str(model_path), self.spec.stiffness, self.spec.damping,
            timing["physics_dt"], checkpoint.parent,
        )
        joint_names = [self.model.joint(i).name for i in range(1, self.model.njnt)]
        actuator_names = [self.model.joint(int(self.model.actuator_trnid[i, 0])).name for i in range(self.model.nu)]
        if (self.model.nq != 36 or self.model.nv != 35 or self.model.nu != 29
                or joint_names != G1_29_JOINT_NAMES or actuator_names != G1_29_JOINT_NAMES):
            raise ValueError("ProtoMotions G1 MuJoCo joint/actuator contract mismatch")
        self.session = ort.InferenceSession(
            str(checkpoint), providers=["CPUExecutionProvider"],
            sess_options=ort.SessionOptions(),
        )
        inputs = {item.name: item.shape for item in self.session.get_inputs()}
        outputs = {item.name: item.shape for item in self.session.get_outputs()}
        expected_inputs = {item["name"]: item["shape"] for item in metadata["policy_inputs"]}
        expected_outputs = {item["name"]: item["shape"] for item in metadata["policy_outputs"]}
        def normalized(shapes):
            return {name: [1 if axis == "batch_size" else axis for axis in shape]
                    for name, shape in shapes.items()}
        if normalized(inputs) != expected_inputs or normalized(outputs) != expected_outputs:
            raise ValueError(f"ProtoMotions ONNX interface mismatch: inputs={inputs}, outputs={outputs}")
        probe = self.session.run(["joint_pos_targets"], {
            name: np.zeros(shape, dtype=np.float32) for name, shape in normalized(inputs).items()
        })[0]
        if probe.shape != (1, 29) or not np.all(np.isfinite(probe)):
            raise ValueError("ProtoMotions ONNX smoke inference failed")
        self.gtp_metadata = metadata
        return {
            "initialized": True, "contract_verified": True, "tracker_id": self.spec.name,
            "checkpoint": str(checkpoint), "input_names": list(inputs),
            "output_names": list(outputs), "providers": self.session.get_providers(),
            "actual_dimensions": {
                "reference_joint_dimension": 29, "policy_output_dimension": 29,
                "controlled_joint_dimension": 29, "actuator_dimension": 29,
                "joint_names": joint_names, "actuator_joint_names": actuator_names,
            },
            "bridge_revision": revision,
        }

    def _track_protomotions_gtp(self, qpos, qvel, state, fps, *, handoff=None, warm_start=None):
        import mujoco
        from pipeline.proto_bridge import qpos_to_motion_data
        from pipeline.deploy.motion_utils import MotionPlayer
        from pipeline.deploy.mujoco_runner import read_robot_state, build_onnx_inputs
        from pipeline.deploy.state_utils import compute_yaw_offset_np, apply_heading_offset_np

        if self.session is None or self.model is None:
            raise RuntimeError("ProtoMotions GTP worker is not initialized")
        if not np.isclose(fps, 50.0):
            raise ValueError("ProtoMotions GTP reference must be 50 Hz")
        meta = self.gtp_metadata
        timing, motion, robot, control = (
            meta["timing"], meta["motion"], meta["robot"], meta["control"]
        )
        player = MotionPlayer(qpos_to_motion_data(
            qpos, fps, _resolve(self.repo_root, self.spec.robot_model),
            timing["control_dt"],
        ))
        if player.total_frames != len(qpos):
            raise ValueError("ProtoMotions GTP reference frame count changed")
        data = mujoco.MjData(self.model)
        data.qpos[:] = np.r_[state["root_pos"], state["root_quat"], state["dof_pos"]]
        data.qvel[:] = np.r_[state["root_lin_vel"], state["root_ang_vel"], state["dof_vel"]]
        mujoco.mj_forward(self.model, data)
        previous, ramp_steps, ramp_schedule = _handoff_settings(handoff)
        warm_target, warm_steps = _warm_start_settings(warm_start)
        prev_actions = warm_target.copy() if warm_target is not None and warm_steps > 0 else None
        prev_pd = prev_prev_pd = ema_targets = None
        heading_offset = None
        trajectory, velocity, feet, projections, ramp_alphas = [], [], [], [], []
        last_target = None
        runtime_failure = None
        left_foot = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        right_foot = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        if min(left_foot, right_foot) < 0:
            raise ValueError("ProtoMotions G1 foot bodies missing")
        for frame_idx in range(player.total_frames):
            try:
                current = read_robot_state(data, robot["anchor_body_index"], robot["root_body_index"])
                if heading_offset is None:
                    heading_offset = compute_yaw_offset_np(
                        current["body_rot"][robot["anchor_body_index"]],
                        player.get_state_at_frame(0)["body_rot"][robot["anchor_body_index"]],
                    )
                future = player.get_future_references(frame_idx, motion["future_step_indices"])
                future["body_rot"] = apply_heading_offset_np(heading_offset, future["body_rot"])
                inputs = build_onnx_inputs(
                    current, future, meta["_runtime"]["onnx_name_to_in_key"],
                    robot["anchor_body_index"], 29, prev_actions,
                )
                target = np.asarray(
                    self.session.run(["joint_pos_targets"], inputs)[0][0], dtype=np.float32
                )
                if target.shape != (29,) or not np.all(np.isfinite(target)):
                    raise ValueError("ProtoMotions GTP target must be finite 29-DoF")
                max_accel = control.get("pd_target_max_accel")
                if max_accel is not None and prev_pd is not None and prev_prev_pd is not None:
                    delta = target - prev_pd
                    target = prev_pd + (prev_pd - prev_prev_pd) + np.clip(
                        delta - (prev_pd - prev_prev_pd), -max_accel, max_accel,
                    )
                prev_prev_pd, prev_pd = prev_pd, target.copy()
                alpha = float(control.get("action_ema_alpha", 1.0))
                if alpha < 1.0:
                    ema_targets = target.copy() if ema_targets is None else alpha * target + (1 - alpha) * ema_targets
                    target = ema_targets.copy()
                target, ramp_alpha = _blend_handoff_target(
                    target, previous, frame_idx, ramp_steps, ramp_schedule,
                )
                if self.spec.target_joint_limit_margin_rad > 0:
                    target, projection = _project_joint_target(
                        target, self.model, np.arange(1, 30),
                        self.spec.target_joint_limit_margin_rad,
                    )
                    projections.append(projection)
                prev_actions = target.copy()
                data.ctrl[:] = target
                for _ in range(int(timing["decimation"])):
                    mujoco.mj_step(self.model, data)
                self._maybe_perturb(frame_idx, data)
                trajectory.append(data.qpos.copy())
                velocity.append(data.qvel.copy())
                feet.append(data.xpos[[left_foot, right_foot]].copy())
                last_target = target.copy()
                if ramp_alpha is not None:
                    ramp_alphas.append(float(ramp_alpha))
                if not np.all(np.isfinite(data.qpos)) or data.qpos[2] < 0.2:
                    break
            except Exception as exc:
                runtime_failure = f"{type(exc).__name__}: {exc}"
                break
        actual_qpos = np.asarray(trajectory, dtype=np.float32).reshape(-1, 36)
        actual_qvel = np.asarray(velocity, dtype=np.float32).reshape(-1, 35)
        report = self._tracking_metrics(
            actual_qpos, actual_qvel, qpos, self.model,
            np.asarray(feet, dtype=np.float32).reshape(-1, 2, 3),
            timing["control_dt"], np.arange(1, 30),
        )
        if runtime_failure:
            report.update(completed=False, early_terminated=True,
                          failure_reason=f"protomotions_gtp_runtime:{runtime_failure}")
        report.update({
            "handoff_ramp_steps": ramp_steps, "handoff_ramp_schedule": ramp_schedule,
            "handoff_ramp_alphas": ramp_alphas,
            "target_joint_limit_projection": _target_projection_summary(projections),
            "warm_start": {"committed": warm_target is not None and warm_steps > 0,
                           "history_steps": 1 if warm_target is not None and warm_steps > 0 else 0},
            "observation_history_padding": "official_last_action_zero_or_seed",
            "control_steps": len(trajectory), "physics_steps": len(trajectory) * int(timing["decimation"]),
        })
        return report, data.qpos.copy(), data.qvel.copy(), actual_qpos, last_target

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
        self._evaluation_fall_config = command.get("evaluation_fall_config")
        if self._evaluation_fall_config is not None:
            c = self._evaluation_fall_config
            if (self.spec.adapter_type not in {"sonic", "mimiclite"}
                or not np.isfinite(float(c["min_root_height"])) or float(c["min_root_height"]) <= 0
                or not np.isfinite(float(c["max_body_tilt"])) or not 0 < float(c["max_body_tilt"]) <= 180
                or not isinstance(c["consecutive_frames"], int) or c["consecutive_frames"] <= 0):
                raise ValueError("Invalid evaluation fall contract for this Tracker")
        self._evaluation_fall_streak = 0
        self._record_trajectory = bool(command.get("trajectory_output_path"))
        self._aligned_trajectory = None
        qpos, qvel, fps = self._load_reference(command["reference_path"])
        state = self._load_state(command["state_path"])
        self._prepare_perturbation_schedule(command.get("perturbation_schedule"), len(qpos), fps)
        trajectory = None
        canonical_action = None
        if self.spec.adapter_type == "protomotions_gtp":
            report, final_qpos, final_qvel, trajectory, canonical_action = self._track_protomotions_gtp(
                qpos, qvel, state, fps,
                handoff=command.get("handoff"), warm_start=command.get("warm_start"),
            )
        elif self.spec.adapter_type == "mimiclite":
            report, final_qpos, final_qvel, trajectory, canonical_action = self._track_mimiclite(
                qpos, qvel, state, fps,
                handoff=command.get("handoff"), warm_start=command.get("warm_start"),
            )
        elif self.spec.adapter_type == "humanoid_gpt":
            report, final_qpos, final_qvel, trajectory, canonical_action = self._track_humanoid_gpt(
                qpos, qvel, state, fps,
                handoff=command.get("handoff"), warm_start=command.get("warm_start"),
            )
        elif self.spec.adapter_type == "opentrack":
            report, final_qpos, final_qvel, trajectory, canonical_action = self._track_opentrack(
                qpos,
                qvel,
                state,
                fps,
                handoff=command.get("handoff"),
                warm_start=command.get("warm_start"),
            )
        elif self.spec.adapter_type == "twist2":
            report, final_qpos, final_qvel, trajectory, canonical_action = self._track_twist2(
                qpos,
                qvel,
                state,
                fps,
                handoff=command.get("handoff"),
                warm_start=command.get("warm_start"),
            )
        elif self.spec.adapter_type == "sonic":
            report, final_qpos, final_qvel, trajectory, canonical_action = self._track_sonic(
                qpos,
                qvel,
                state,
                fps,
                handoff=command.get("handoff"),
                warm_start=command.get("warm_start"),
            )
        elif self.spec.adapter_type == "hact":
            report, final_qpos, final_qvel, trajectory = self._track_hact(qpos, qvel, state, fps)
        elif self.spec.adapter_type == "holomotion":
            report, final_qpos, final_qvel, trajectory = self._track_holomotion(qpos, qvel, state, fps)
        else:
            raise ValueError(f"unsupported external adapter_type: {self.spec.adapter_type}")
        traj_path = command.get("trajectory_output_path")
        if traj_path and trajectory is not None and len(trajectory) > 0:
            np.savez(traj_path, qpos=np.asarray(trajectory, dtype=np.float32),
                     **(self._aligned_trajectory or {}))
        report.update(
            {
                "tracker_id": self.spec.name,
                "checkpoint": str(_resolve(self.repo_root, self.spec.checkpoint)),
                "observation_dimension": self.spec.observation_dimension,
                "reference_dimension": self.spec.reference_joint_dimension,
                "action_dimension": self.spec.policy_output_dimension,
                "actuator_dimension": self.spec.actuator_dimension,
                "observation_history_padding": report.get(
                    "observation_history_padding",
                    "adapter_native_reset_from_real_state",
                ),
            }
        )
        if canonical_action is not None:
            report["canonical_action"] = np.asarray(
                canonical_action, dtype=np.float32
            ).tolist()
        if self._perturbation_schedule is not None:
            report["perturbation_supported"] = True
            report["perturbation_schedule"] = dict(self._perturbation_schedule)
            report["perturbation_event"] = self._perturbation_event
        self._save_state(command["output_state_path"], final_qpos, final_qvel)
        return report

    def _track_humanoid_gpt(self, qpos, qvel, state, fps, *, handoff=None, warm_start=None):
        import mujoco
        from types import SimpleNamespace

        if self.session is None or self.model is None:
            raise RuntimeError("Humanoid-GPT worker is not initialized")
        if not np.isclose(fps, 50.0):
            raise ValueError("Humanoid-GPT reference must be resampled to 50 Hz")
        motius_root = self.repo_root / "external/motion_sources/generation_models/motius_hymotion/repo"
        motius_revision = subprocess.check_output(
            ["git", "-C", str(motius_root), "rev-parse", "HEAD"], text=True
        ).strip()
        if motius_revision != "8ace07573153067079358e6da34e4377bc951001":
            raise ValueError(f"Humanoid-GPT observation adapter revision changed: {motius_revision}")
        if str(motius_root) not in sys.path:
            sys.path.insert(0, str(motius_root))
        from motius.models.humanoid_gpt.bundle import (
            ACTION_SCALE, DAMPING, DEFAULT_JOINT_POSITION, STIFFNESS, HumanoidGPTBundle,
        )
        from motius.simulators.mujoco.g1_tracking import MujocoG1TrackingEnvironment
        from motius.simulators.reference import TrackingReference

        if not np.allclose(self.spec.stiffness, STIFFNESS, rtol=1e-5) or not np.allclose(
            self.spec.damping, DAMPING, rtol=1e-5
        ):
            raise ValueError("Humanoid-GPT profile PD gains differ from the frozen policy adapter")
        if not np.isclose(self.spec.simulation_frequency_hz, 250.0):
            raise ValueError("Humanoid-GPT requires 250 Hz MuJoCo physics")
        reference = TrackingReference("choreo_segment", fps, qpos, qvel)
        env = MujocoG1TrackingEnvironment(
            reference=reference,
            scene_path=_resolve(self.repo_root, self.spec.robot_model),
        )
        pipeline = SimpleNamespace(bundle=SimpleNamespace(METHOD_NAME="HumanoidGPT"))
        input_name = self.spec.input_name
        output_name = self.spec.output_name
        previous_target, ramp_steps, ramp_schedule = _handoff_settings(handoff)
        warm_target, requested_history = _warm_start_settings(warm_start)
        seeded_history = 0
        projections, ramp_alphas, actual_qvel, feet = [], [], [], []
        last_target = None
        runtime_failure = None
        try:
            env.reset()
            env.data.qpos[:] = np.r_[state["root_pos"], state["root_quat"], state["dof_pos"]]
            env.data.qvel[:] = np.r_[state["root_lin_vel"], state["root_ang_vel"], state["dof_vel"]]
            mujoco.mj_forward(env.model, env.data)
            env.qpos_history[0] = env.data.qpos.copy()
            env.last_motor_targets = env.data.qpos[7:].copy()
            if warm_target is not None and requested_history > 0:
                env.last_processed_action = (
                    (warm_target - DEFAULT_JOINT_POSITION) / (.25 * ACTION_SCALE)
                ).astype(np.float32)
                seeded_history = 1
            while not env.done:
                try:
                    components = env.policy_inputs(pipeline)["components"]
                    obs = np.concatenate([
                        components[name] for name, _ in HumanoidGPTBundle.OBSERVATION_LAYOUT
                    ], axis=-1).astype(np.float32)
                    if obs.shape != (1, 136) or not np.isfinite(obs).all():
                        raise ValueError("Humanoid-GPT observation must be finite [1, 136]")
                    action = self.session.run([output_name], {input_name: obs})[0]
                    if action.shape != (1, 29) or not np.isfinite(action).all():
                        raise ValueError("Humanoid-GPT action must be finite [1, 29]")
                    target = DEFAULT_JOINT_POSITION + action[0] * .25 * ACTION_SCALE
                    index = len(env.action_history)
                    target, alpha = _blend_handoff_target(
                        target, previous_target, index, ramp_steps, ramp_schedule,
                    )
                    target, projection = _project_joint_target(
                        target, env.model, env.joint_ids, self.spec.target_joint_limit_margin_rad,
                    )
                    env.step(pipeline, {"continuous_actions": action, "motor_targets": target})
                    self._maybe_perturb(index, env.data)
                except Exception as exc:
                    runtime_failure = f"{type(exc).__name__}: {exc}"
                    break
                projections.append(projection)
                if alpha is not None:
                    ramp_alphas.append(float(alpha))
                last_target = target.copy()
                actual_qvel.append(env.data.qvel.copy())
                feet.append(env.data.site_xpos[env.foot_site_ids].copy())
            result = env.result()
            trajectory = np.asarray(result.qpos[1:], dtype=np.float32).reshape(-1, 36)
            report = self._tracking_metrics(
                trajectory, np.asarray(actual_qvel, dtype=np.float32).reshape(-1, 35),
                qpos[1:], env.model, np.asarray(feet, dtype=np.float32),
                1.0 / fps, env.joint_ids,
            )
            if result.termination_reason or runtime_failure:
                report.update(
                    completed=False, early_terminated=True,
                    failure_reason=(
                        f"humanoid_gpt_runtime:{runtime_failure}" if runtime_failure
                        else f"humanoid_gpt_physical:{result.termination_reason}"
                    ),
                )
            report.update({
                "native_metrics": result.metrics,
                "adapter_revision": motius_revision,
                "handoff_ramp_steps": ramp_steps,
                "handoff_ramp_schedule": ramp_schedule,
                "handoff_ramp_alphas": ramp_alphas,
                "target_joint_limit_projection": _target_projection_summary(projections),
                "warm_start": {"committed": seeded_history > 0, "history_steps": seeded_history},
                "observation_history_padding": "official_last_action_reset_or_seed",
            })
            return report, env.data.qpos.copy(), env.data.qvel.copy(), trajectory, last_target
        finally:
            env.close()

    def _track_mimiclite(self, qpos, qvel, state, fps, *, handoff=None, warm_start=None):
        import mujoco

        policy = self.mimiclite_policy
        if policy is None or self.model is None:
            raise RuntimeError("MimicLite worker is not initialized")
        if not np.isclose(fps, 50.0):
            raise ValueError("MimicLite reference must be resampled to 50 Hz")
        model = self.model
        model.opt.timestep = 1.0 / float(self.spec.simulation_frequency_hz)
        data = mujoco.MjData(model)
        data.qpos[:] = np.r_[state["root_pos"], state["root_quat"], state["dof_pos"]]
        data.qvel[:] = np.r_[state["root_lin_vel"], state["root_ang_vel"], state["dof_vel"]]
        mujoco.mj_forward(model, data)
        policy.set_reference(qpos, qvel, fps=fps)
        policy.reset(data.qpos.copy(), data.qvel.copy())
        warm_target, requested_history = _warm_start_settings(warm_start)
        seeded_history = 0
        if warm_target is not None:
            seeded_history = policy.seed_action(warm_target, requested_history)
        previous_target, ramp_steps, ramp_schedule = _handoff_settings(handoff)
        joint_ids = np.arange(1, 30, dtype=np.int64)
        foot_ids = [model.body(name).id for name in (
            "left_ankle_roll_link", "right_ankle_roll_link",
        )]
        # The native module verifies contiguous named G1 joints and actuator order.
        substeps = int(round(self.spec.simulation_frequency_hz / self.spec.control_frequency_hz))
        if substeps != 4:
            raise ValueError("MimicLite requires four 200 Hz physics steps per 50 Hz action")
        actual_qpos, actual_qvel, feet = [], [], []
        projections, ramp_alphas = [], []
        last_target = None
        runtime_failure = None
        for index in range(len(qpos)):
            try:
                target, _ = policy.step(index, data.qpos.copy(), data.qvel.copy())
                target, alpha = _blend_handoff_target(
                    target, previous_target, index, ramp_steps, ramp_schedule,
                )
                target, projection = _project_joint_target(
                    target, model, joint_ids, self.spec.target_joint_limit_margin_rad,
                )
                policy.feedback_target(target)
            except Exception as exc:
                # Return partial state/trace so a runtime failure cannot erase playback.
                runtime_failure = f"{type(exc).__name__}: {exc}"
                break
            projections.append(projection)
            if alpha is not None:
                ramp_alphas.append(float(alpha))
            last_target = target.copy()
            for _ in range(substeps):
                torque = policy.kp * (target - data.qpos[7:]) - policy.kd * data.qvel[6:]
                data.ctrl[:] = np.clip(torque, -policy.torque_limit, policy.torque_limit)
                mujoco.mj_step(model, data)
            self._maybe_perturb(index, data)
            actual_qpos.append(data.qpos.copy())
            actual_qvel.append(data.qvel.copy())
            feet.append(data.xpos[foot_ids].copy())
            if self._evaluation_fall(data.qpos):
                break
        actual_qpos = np.asarray(actual_qpos, dtype=np.float32).reshape(-1, 36)
        actual_qvel = np.asarray(actual_qvel, dtype=np.float32).reshape(-1, 35)
        report = self._tracking_metrics(
            actual_qpos, actual_qvel, qpos, model, np.asarray(feet, dtype=np.float32),
            1.0 / float(self.spec.control_frequency_hz), joint_ids,
        )
        if runtime_failure is not None:
            report.update(completed=False, early_terminated=True,
                          failure_reason=f"mimiclite_runtime:{runtime_failure}")
        report.update({
            "observation_history_padding": "official_reset_from_real_state",
            "recurrent_state_reset": (
                "official_zero_reset_per_reference_segment"
                if policy.report.get("recurrent_input_keys") else "not_applicable_feed_forward"
            ),
            "elastic_band_enabled": False,
            "handoff_ramp_steps": ramp_steps,
            "handoff_ramp_schedule": ramp_schedule,
            "handoff_ramp_alphas": ramp_alphas,
            "target_joint_limit_projection": _target_projection_summary(projections),
            "warm_start": {
                "committed": warm_target is not None,
                "mode": "canonical_action_seed" if warm_target is not None else None,
                "history_steps": seeded_history,
                "history_steps_requested": requested_history,
            },
        })
        return report, data.qpos.copy(), data.qvel.copy(), actual_qpos, last_target

    def _track_sonic(self, qpos, qvel, state, fps, *, handoff=None, warm_start=None):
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

        initial_mj = data.qpos[qpos_ids].astype(np.float32)
        initial_dq = data.qvel[qvel_ids].astype(np.float32)
        initial_quat = data.qpos[3:7].astype(np.float32)
        history = [{
            "ang": data.qvel[3:6].astype(np.float32),
            "q": (initial_mj - SONIC_DEFAULT)[SONIC_MJ_TO_ISAAC],
            "dq": initial_dq[SONIC_MJ_TO_ISAAC],
            "action": np.zeros(29, np.float32),
            "gravity": _projected_gravity(initial_quat),
        } for _ in range(10)]
        lower_isaac = [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18]
        wrist_isaac = [23, 25, 27, 24, 26, 28]
        scale, kp, kd = _sonic_gains()
        warm_target, warm_history_steps = _warm_start_settings(warm_start)
        if warm_target is not None:
            warm_raw = (
                (warm_target - SONIC_DEFAULT) / scale
            )[SONIC_MJ_TO_ISAAC].astype(np.float32)
            for item in history[-min(len(history), warm_history_steps):]:
                item["action"] = warm_raw.copy()
        substeps = int(round(float(self.spec.simulation_frequency_hz) / float(self.spec.control_frequency_hz)))
        if substeps != 10:
            raise ValueError(f"SONIC requires 10 simulation substeps, got {substeps}")
        actual_qpos, actual_qvel, feet = [], [], []
        previous_target, ramp_steps, ramp_schedule = _handoff_settings(handoff)
        last_target = None
        ramp_alphas = []
        target_projection_events = []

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
            target, alpha = _blend_handoff_target(
                target, previous_target, index, ramp_steps, ramp_schedule
            )
            target, target_projection = _project_joint_target(
                target,
                model,
                joint_ids,
                self.spec.target_joint_limit_margin_rad,
            )
            target_projection_events.append(target_projection)
            if alpha is not None:
                ramp_alphas.append(float(alpha))
            last_target = target.astype(np.float32)
            for _ in range(substeps):
                torque = (target - data.qpos[qpos_ids])*kp - data.qvel[qvel_ids]*kd
                data.ctrl[:] = 0.0
                data.ctrl[actuator_ids] = torque
                mujoco.mj_step(model, data)
            self._maybe_perturb(index, data)
            actual_qpos.append(np.r_[data.qpos[:7], data.qpos[qpos_ids]])
            actual_qvel.append(np.r_[data.qvel[:6], data.qvel[qvel_ids]])
            feet.append(data.xpos[foot_ids].copy())
            if self._evaluation_fall(data.qpos):
                break

        actual_qpos = np.asarray(actual_qpos, dtype=np.float32)
        actual_qvel = np.asarray(actual_qvel, dtype=np.float32)
        report = self._tracking_metrics(
            actual_qpos,
            actual_qvel,
            qpos,
            model,
            np.asarray(feet, dtype=np.float32),
            1.0 / float(self.spec.control_frequency_hz),
            np.asarray(joint_ids),
        )
        report["observation_history_padding"] = "repeat_earliest_real_state"
        report["handoff_ramp_steps"] = ramp_steps
        report["handoff_ramp_schedule"] = ramp_schedule
        report["handoff_ramp_alphas"] = ramp_alphas
        report["target_joint_limit_projection"] = _target_projection_summary(
            target_projection_events
        )
        report["warm_start"] = {
            "committed": warm_target is not None,
            "mode": "canonical_action_seed" if warm_target is not None else None,
            "history_steps": warm_history_steps,
        }
        final_qpos = actual_qpos[-1] if len(actual_qpos) else np.r_[
            state["root_pos"], state["root_quat"], state["dof_pos"]
        ]
        final_qvel = actual_qvel[-1] if len(actual_qvel) else np.r_[
            state["root_lin_vel"], state["root_ang_vel"], state["dof_vel"]
        ]
        return report, final_qpos, final_qvel, actual_qpos, last_target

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
                self._maybe_perturb(index, data)
                actual_qpos.append(np.r_[data.qpos[:7], data.qpos[qpos_ids]])
                actual_qvel.append(np.r_[data.qvel[:6], data.qvel[qvel_ids]])
                feet.append(data.xpos[foot_ids].copy())
                if data.qpos[2] < 0.20 or _quat_tilt_deg(data.qpos[3:7][None])[0] > 120.0:
                    break
        actual_qpos = np.asarray(actual_qpos, dtype=np.float32)
        actual_qvel = np.asarray(actual_qvel, dtype=np.float32)
        report = self._tracking_metrics(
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
        frame_index = 0

        def capture(*_):
            nonlocal frame_index
            self._maybe_perturb(frame_index, runner.data)
            frame_index += 1
            actual_qvel.append(np.r_[runner.data.qvel[:6], runner.data.qvel[qvel_ids]])
            feet.append(runner.data.xpos[foot_ids].copy())

        from omg.tracking.holomotion import runner as official
        original_builder, original_run = official.build_holomotion_obs, runner.tracker.run
        if self.spec.observation_dimension == 604:
            from execution_runtime.tracker.holomotion_observation import build_observation
            official.build_holomotion_obs = build_observation
            def run_native(observation):
                # Native rotary positions wrap; the accumulated KV history stays intact.
                runner.tracker.step_idx %= self.holomotion_context_length
                return original_run(observation)
            runner.tracker.run = run_native
        try:
            runner.run_reference_chunk(
                qpos,
                reference_fps=float(fps),
                qpos_ref_resampled=qpos,
                frame_callback=capture,
            )
        finally:
            official.build_holomotion_obs, runner.tracker.run = original_builder, original_run
        actual_qpos = np.asarray(runner.executed_qpos_36, dtype=np.float32)
        actual_qvel = np.asarray(actual_qvel, dtype=np.float32)
        report = self._tracking_metrics(
            actual_qpos, actual_qvel, qpos, runner.model,
            np.asarray(feet, dtype=np.float32),
            1.0 / float(self.spec.control_frequency_hz), np.asarray(joint_ids),
        )
        return report, actual_qpos[-1], actual_qvel[-1], actual_qpos

    def _track_opentrack(self, qpos, qvel, state, fps, *, handoff=None, warm_start=None):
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
        warm_target, warm_history_steps = _warm_start_settings(warm_start)
        if warm_target is not None:
            action_joint_ids = np.asarray(env.action_joint_ids, dtype=np.int64)
            initial_reference, _ = env.th.get_current_traj_data_fast(
                sim_state.info["traj_info"]
            )
            sim_state.info["last_motor_targets"] = warm_target.copy()
            sim_state.info["last_act"] = (
                warm_target[action_joint_ids]
                - np.asarray(initial_reference[7:], dtype=np.float32)[action_joint_ids]
            ) / float(env._config.action_scale)

        actual_qpos, actual_qvel, feet = [], [], []
        foot_ids = np.asarray(env._feet_site_id)
        previous_target, ramp_steps, ramp_schedule = _handoff_settings(handoff)
        ramp_alphas = []
        last_target = None
        target_projection_events = []
        joint_ids = np.arange(1, env.mj_model.njnt, dtype=np.int64)
        for control_index in range(max(1, len(qpos) - 1)):
            action = policy.run(
                [self.spec.output_name],
                {self.spec.input_name: sim_state.obs["state"].reshape(1, -1).astype(np.float32)},
            )[0][0]
            reference_qpos, _ = env.th.get_current_traj_data_fast(
                sim_state.info["traj_info"]
            )
            native_target = np.asarray(env._default_qpos, dtype=np.float32).copy()
            action_joint_ids = np.asarray(env.action_joint_ids, dtype=np.int64)
            native_target[action_joint_ids] = (
                np.asarray(reference_qpos[7:], dtype=np.float32)[action_joint_ids]
                + np.asarray(action, dtype=np.float32) * float(env._config.action_scale)
            )
            native_target, alpha = _blend_handoff_target(
                native_target,
                previous_target,
                control_index,
                ramp_steps,
                ramp_schedule,
            )
            native_target, target_projection = _project_joint_target(
                native_target,
                env.mj_model,
                joint_ids,
                self.spec.target_joint_limit_margin_rad,
            )
            target_projection_events.append(target_projection)
            if alpha is not None:
                ramp_alphas.append(float(alpha))
            action = (
                native_target[action_joint_ids]
                - np.asarray(reference_qpos[7:], dtype=np.float32)[action_joint_ids]
            ) / float(env._config.action_scale)
            last_target = native_target
            sim_state = env.step(sim_state, action)
            self._maybe_perturb(control_index, env.mj_data)
            actual_qpos.append(env.mj_data.qpos.copy())
            actual_qvel.append(env.mj_data.qvel.copy())
            feet.append(env.mj_data.site_xpos[foot_ids].copy())
        env.close()
        actual_qpos = np.asarray(actual_qpos)
        actual_qvel = np.asarray(actual_qvel)
        reference = qpos[1 : 1 + len(actual_qpos)]
        report = self._tracking_metrics(
            actual_qpos, actual_qvel, reference, env.mj_model, np.asarray(feet),
            1.0 / float(self.spec.control_frequency_hz),
        )
        report["handoff_ramp_steps"] = ramp_steps
        report["handoff_ramp_schedule"] = ramp_schedule
        report["handoff_ramp_alphas"] = ramp_alphas
        report["target_joint_limit_projection"] = _target_projection_summary(
            target_projection_events
        )
        report["warm_start"] = {
            "committed": warm_target is not None,
            "mode": "canonical_action_seed" if warm_target is not None else None,
            "history_steps": warm_history_steps,
        }
        return report, actual_qpos[-1], actual_qvel[-1], actual_qpos, last_target

    def _track_twist2(self, qpos, qvel, state, fps, *, handoff=None, warm_start=None):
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
                self.perturb_hook = None
                self._pipeline = ReferencePipeline(self)

            def pipeline(self):
                return self._pipeline

            def capture(self):
                if self.controller is None:
                    return
                if self.perturb_hook is not None:
                    self.perturb_hook(len(self.qpos) // 2)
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
        warm_target, requested_history_steps = _warm_start_settings(warm_start)
        applied_history_steps = 0
        if warm_target is not None:
            default = np.asarray(controller.default_dof_pos, dtype=np.float32)
            scale = np.asarray(controller.action_scale, dtype=np.float32)
            controller.last_action = np.clip(
                (warm_target - default) / np.maximum(np.abs(scale), 1e-9),
                -10.0,
                10.0,
            ).astype(np.float32)
            # TWIST2 carries the previous action at the end of every
            # proprioceptive history entry.  Seed only that documented field;
            # fabricating old positions/velocities would create false state.
            history = controller.proprio_history_buf
            applied_history_steps = min(len(history), requested_history_steps)
            for index in range(len(history) - applied_history_steps, len(history)):
                seeded = np.asarray(history[index], dtype=np.float32).copy()
                seeded[-29:] = controller.last_action
                history[index] = seeded
        previous_target, ramp_steps, ramp_schedule = _handoff_settings(handoff)
        ramp_alphas = []
        policy_index = 0
        last_target = None
        target_projection_events = []
        joint_ids = np.arange(1, controller.model.njnt, dtype=np.int64)
        frozen_policy = controller.policy

        def policy_with_handoff(observation):
            nonlocal policy_index, last_target
            output = frozen_policy(observation)
            raw = output.detach().cpu().numpy().reshape(-1)
            clipped = np.clip(raw, -10.0, 10.0)
            native_target = (
                np.asarray(controller.default_dof_pos, dtype=np.float32)
                + clipped * np.asarray(controller.action_scale, dtype=np.float32)
            )
            native_target, alpha = _blend_handoff_target(
                native_target,
                previous_target,
                policy_index,
                ramp_steps,
                ramp_schedule,
            )
            native_target, target_projection = _project_joint_target(
                native_target,
                controller.model,
                joint_ids,
                self.spec.target_joint_limit_margin_rad,
            )
            target_projection_events.append(target_projection)
            if alpha is not None:
                ramp_alphas.append(float(alpha))
            policy_index += 1
            last_target = native_target
            if alpha is None:
                return output
            blended_action = (
                native_target
                - np.asarray(controller.default_dof_pos, dtype=np.float32)
            ) / np.asarray(controller.action_scale, dtype=np.float32)
            return module.torch.as_tensor(
                blended_action.reshape(output.shape),
                dtype=output.dtype,
                device=output.device,
            )

        controller.policy = policy_with_handoff
        redis_instance = ReferenceRedis.instance
        redis_instance.controller = controller
        redis_instance.perturb_hook = lambda index: self._maybe_perturb(index, controller.data)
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
        report = self._tracking_metrics(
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
        report["handoff_ramp_steps"] = ramp_steps
        report["handoff_ramp_schedule"] = ramp_schedule
        report["handoff_ramp_alphas"] = ramp_alphas
        report["target_joint_limit_projection"] = _target_projection_summary(
            target_projection_events
        )
        report["warm_start"] = {
            "committed": warm_target is not None,
            "mode": "canonical_action_seed" if warm_target is not None else None,
            "history_steps": applied_history_steps,
            "history_steps_requested": requested_history_steps,
        }
        return (
            report,
            controller.data.qpos.copy(),
            controller.data.qvel.copy(),
            actual_qpos,
            last_target,
        )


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
                    response = {
                        "ok": True,
                        "report": worker.initialize(),
                        "initial_state": worker.initial_state(),
                    }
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
