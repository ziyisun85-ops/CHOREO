from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch

from execution_runtime.metrics import (
    EvaluationBuffer,
    SegmentMetrics,
    compute_step_diagnostics,
    compute_first_second_stability,
    compute_segment_metrics,
    joint_limit_diagnostics,
)
from execution_runtime.robot_state import ReferenceFrames, RobotState


GMT_DEFAULT_DOF_POS = np.array(
    [
        -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
        -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.4, 0.0, 1.2,
        0.0, -0.4, 0.0, 1.2,
    ],
    dtype=np.float32,
)


@dataclass
class RunnerTrackResult:
    success: bool
    num_frames: int
    log_path: Optional[str] = None
    video_path: Optional[str] = None
    failed_reason: Optional[str] = None
    metrics: Optional[SegmentMetrics] = None
    diagnostics: Optional[dict] = None


@dataclass
class FallConfig:
    enabled: bool = True
    min_root_height: float = 0.20
    max_body_tilt: float = 120.0
    consecutive_frames: int = 1


@contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _quat_wxyz_to_euler(quat: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = quat
    euler = np.zeros(3, dtype=np.float32)
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    euler[0] = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0:
        euler[1] = math.copysign(math.pi / 2.0, sinp)
    else:
        euler[1] = math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    euler[2] = math.atan2(siny_cosp, cosy_cosp)
    return euler


def _safe_joint_bounds(limits: np.ndarray, margin: float) -> tuple[np.ndarray, np.ndarray]:
    bounds = np.asarray(limits, dtype=np.float32)
    applied = np.minimum(float(margin), 0.49 * (bounds[:, 1] - bounds[:, 0]))
    return bounds[:, 0] + applied, bounds[:, 1] - applied


def _project_hard_joint_limits(
    position: np.ndarray,
    velocity: np.ndarray,
    limits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    lower, upper = np.asarray(limits).T
    below = position < lower
    above = position > upper
    if not np.any(below | above):
        return position, velocity, False
    projected_position = np.clip(position, lower, upper)
    projected_velocity = velocity.copy()
    projected_velocity[below & (velocity < 0.0)] = 0.0
    projected_velocity[above & (velocity > 0.0)] = 0.0
    return projected_position, projected_velocity, True


def _quat_xyzw_to_euler_batch(quat: np.ndarray):
    x = quat[:, 0]
    y = quat[:, 1]
    z = quat[:, 2]
    w = quat[:, 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch_arg = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(pitch_arg)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll.astype(np.float32), pitch.astype(np.float32), yaw.astype(np.float32)


def _quat_rotate_inverse_xyzw(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_w = q[:, 3:4]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * np.sum(q_vec * v, axis=1, keepdims=True) * 2.0
    return (a - b + c).astype(np.float32)


def _quat_conjugate_xyzw(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., :3] *= -1.0
    return out


def _quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    x2, y2, z2, w2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)
    return np.stack([x, y, z, w], axis=-1).astype(np.float32)


def _quat_to_exp_map_xyzw(q: np.ndarray) -> np.ndarray:
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-9, None)
    sin_theta = np.sqrt(np.clip(1.0 - q[..., 3] * q[..., 3], 0.0, None))
    angle = 2.0 * np.arccos(np.clip(q[..., 3], -1.0, 1.0))
    angle = np.arctan2(np.sin(angle), np.cos(angle))
    axis = np.zeros_like(q[..., :3])
    mask = np.abs(sin_theta) > 1e-5
    axis[mask] = q[..., :3][mask] / sin_theta[mask, None]
    axis[~mask, 2] = 1.0
    angle = np.where(mask, angle, 0.0)
    return (axis * angle[..., None]).astype(np.float32)


def _slerp_xyzw(q0: np.ndarray, q1: np.ndarray, blend: np.ndarray) -> np.ndarray:
    q0 = q0 / np.clip(np.linalg.norm(q0, axis=-1, keepdims=True), 1e-9, None)
    q1 = q1 / np.clip(np.linalg.norm(q1, axis=-1, keepdims=True), 1e-9, None)
    cos_half_theta = np.sum(q0 * q1, axis=-1)
    neg_mask = cos_half_theta < 0.0
    q1 = np.where(neg_mask[:, None], -q1, q1)
    cos_half_theta = np.abs(cos_half_theta)
    cos_half_theta = np.clip(cos_half_theta, -1.0, 1.0)
    half_theta = np.arccos(cos_half_theta)
    sin_half_theta = np.sqrt(np.clip(1.0 - cos_half_theta * cos_half_theta, 0.0, None))
    blend = blend.astype(np.float32)

    ratio_a = np.empty_like(blend)
    ratio_b = np.empty_like(blend)
    linear_mask = sin_half_theta < 0.001
    ratio_a[linear_mask] = 1.0 - blend[linear_mask]
    ratio_b[linear_mask] = blend[linear_mask]
    ratio_a[~linear_mask] = (
        np.sin((1.0 - blend[~linear_mask]) * half_theta[~linear_mask])
        / sin_half_theta[~linear_mask]
    )
    ratio_b[~linear_mask] = (
        np.sin(blend[~linear_mask] * half_theta[~linear_mask])
        / sin_half_theta[~linear_mask]
    )
    out = ratio_a[:, None] * q0 + ratio_b[:, None] * q1
    out = out / np.clip(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9, None)
    return out.astype(np.float32)


def _smooth_same(x: np.ndarray, box_pts: int) -> np.ndarray:
    if x.shape[0] == 0:
        return x
    kernel = np.ones(box_pts, dtype=np.float32) / float(box_pts)
    pad = box_pts // 2
    padded = np.pad(x, ((pad, pad), (0, 0)), mode="constant")
    cols = [np.convolve(padded[:, i], kernel, mode="valid") for i in range(x.shape[1])]
    return np.stack(cols, axis=1).astype(np.float32)


def _estimate_body_tilt_degrees(root_quat_wxyz: np.ndarray) -> float:
    q = np.asarray(root_quat_wxyz, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-9)
    qw, qx, qy, qz = q
    up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
    up_z = float(np.clip(up_z, -1.0, 1.0))
    return math.degrees(math.acos(up_z))


def _env_flag(name: str) -> bool:
    value = os.environ.get(name, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _compile_video(
    frames: list,
    output_dir: Optional[str] = None,
    fps: float = 30.0,
) -> Optional[str]:
    """Compile recorded frames into an MP4 (execution.mp4).

    Primary: cv2.VideoWriter (no ffmpeg dependency).
    Fallback: PNG frame sequence in output_dir.
    Last resort: raw .npy dump.
    """
    if not frames:
        return None
    import tempfile

    out_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="huma_video_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "execution.mp4"

    # ── Primary: cv2.VideoWriter ──
    try:
        import cv2
        if frames:
            h, w = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(mp4_path), fourcc, float(fps), (w, h))
            if writer.isOpened():
                for frame in frames:
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                writer.release()
                if mp4_path.exists() and mp4_path.stat().st_size > 1000:
                    return str(mp4_path)
    except Exception:
        pass

    # ── Fallback: PNG frame sequence ──
    png_saved = 0
    for i, frame in enumerate(frames):
        try:
            import cv2
            cv2.imwrite(str(out_dir / f"frame_{i:06d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            png_saved += 1
        except ImportError:
            pass
    if png_saved > 0:
        preview = out_dir / "preview.png"
        if (out_dir / "frame_000000.png").exists():
            import shutil
            shutil.copy(str(out_dir / "frame_000000.png"), str(preview))
        return str(out_dir)

    # ── Last resort: npy dump ──
    np.save(str(out_dir / "frames.npy"), np.stack(frames))
    return str(out_dir / "frames.npy")


class _ReferenceSampler:
    def __init__(self, reference_frames: ReferenceFrames):
        self.fps = float(reference_frames.fps)
        self.root_pos = np.asarray(reference_frames.root_pos, dtype=np.float32)
        self.root_rot = np.asarray(reference_frames.root_rot, dtype=np.float32)
        self.dof_pos = np.asarray(reference_frames.dof_pos, dtype=np.float32)
        if self.root_pos.shape[0] < 2:
            raise ValueError("reference_frames must contain at least two frames")
        self.num_frames = int(self.root_pos.shape[0])
        self.length = (self.num_frames - 1) / self.fps
        self.root_vel, self.root_ang_vel, self.dof_vel = self._derive_velocities()

    def _derive_velocities(self):
        root_vel = np.zeros_like(self.root_pos)
        root_vel[:-1, :] = self.fps * (self.root_pos[1:, :] - self.root_pos[:-1, :])
        root_vel[-1, :] = root_vel[-2, :]
        root_vel = _smooth_same(root_vel, 19)

        root_ang_vel = np.zeros_like(self.root_pos)
        drot = _quat_mul_xyzw(self.root_rot[1:], _quat_conjugate_xyzw(self.root_rot[:-1]))
        root_ang_vel[:-1, :] = self.fps * _quat_to_exp_map_xyzw(drot)
        root_ang_vel[-1, :] = root_ang_vel[-2, :]
        root_ang_vel = _smooth_same(root_ang_vel, 19)

        dof_vel = np.zeros_like(self.dof_pos)
        dof_vel[:-1, :] = self.fps * (self.dof_pos[1:, :] - self.dof_pos[:-1, :])
        dof_vel[-1, :] = dof_vel[-2, :]
        dof_vel = _smooth_same(dof_vel, 19)
        return root_vel, root_ang_vel, dof_vel

    def sample(self, times: np.ndarray, *, wrap: bool = True):
        times = np.asarray(times, dtype=np.float32)
        if self.length <= 0.0:
            wrapped = np.zeros_like(times)
        elif not wrap:
            wrapped = np.clip(times, 0.0, self.length)
        else:
            wrapped = times - np.floor(times / self.length) * self.length
        phase = np.clip(wrapped / self.length, 0.0, 1.0)
        frame_idx0 = (phase * (self.num_frames - 1)).astype(np.int64)
        frame_idx1 = np.minimum(frame_idx0 + 1, self.num_frames - 1)
        blend = phase * (self.num_frames - 1) - frame_idx0.astype(np.float32)

        root_pos = (
            (1.0 - blend[:, None]) * self.root_pos[frame_idx0]
            + blend[:, None] * self.root_pos[frame_idx1]
        )
        root_rot = _slerp_xyzw(self.root_rot[frame_idx0], self.root_rot[frame_idx1], blend)
        dof_pos = (
            (1.0 - blend[:, None]) * self.dof_pos[frame_idx0]
            + blend[:, None] * self.dof_pos[frame_idx1]
        )
        sampled = (
            root_pos.astype(np.float32),
            root_rot.astype(np.float32),
            self.root_vel[frame_idx0].astype(np.float32),
            self.root_ang_vel[frame_idx0].astype(np.float32),
            dof_pos.astype(np.float32),
            self.dof_vel[frame_idx0].astype(np.float32),
        )
        if not wrap:
            held = (times <= 0.0) | (times >= self.length)
            if np.any(held):
                sampled[2][held] = 0.0
                sampled[3][held] = 0.0
                sampled[5][held] = 0.0
        return sampled


class GMTTrackingRunner:
    def __init__(
        self,
        gmt_root,
        robot,
        device="auto",
        fall_config=None,
        render=None,
        model_path=None,
        policy_path=None,
        tracker_spec_path=None,
    ):
        self.gmt_root = Path(gmt_root)
        self.robot = robot
        self.model_path = Path(model_path) if model_path is not None else None
        self.policy_path = Path(policy_path) if policy_path is not None else None
        self.device = device
        self.torch_device = None
        self.fall_config = self._coerce_fall_config(fall_config)
        self.render = _env_flag("HUMASKILL_RENDER") if render is None else bool(render)

        self.model = None
        self.data = None
        self.policy_jit = None
        self.split_viewer = None
        self.initialized = False
        self._foot_body_ids = None
        self._last_runtime_diagnostics = None
        self._last_foot_positions = {}
        self._last_foot_sample_time = None
        self._external_force = np.zeros(3, dtype=np.float64)
        self._external_force_body_id = 1
        self._external_force_steps_remaining = 0
        self._fall_streak = 0

        self.sim_duration = 60.0
        self.sim_dt = 0.001
        self.sim_decimation = 20
        self.control_dt = self.sim_dt * self.sim_decimation
        self.joint_limit_margin_rad = float(
            os.environ.get("HUMASKILL_GMT_JOINT_MARGIN_RAD", "0.05")
        )
        if self.joint_limit_margin_rad < 0.0:
            raise ValueError("HUMASKILL_GMT_JOINT_MARGIN_RAD must be non-negative")

        from execution_runtime.tracker.adapter import load_tracker_spec

        tracker_spec_path = tracker_spec_path or (
            Path(__file__).resolve().parents[2] / "configs" / "trackers" / "gmt_g1.yaml"
        )
        self.tracker_spec = load_tracker_spec(str(tracker_spec_path))
        if self.tracker_spec.reference_joint_dimension != self.tracker_spec.controlled_joint_dimension:
            raise ValueError(
                "GMTTrackingRunner requires reference_joint_dimension to equal "
                "controlled_joint_dimension; add an explicit joint mapping before using different values"
            )
        self.num_actions = self.tracker_spec.policy_output_dimension
        self.num_dofs = self.tracker_spec.controlled_joint_dimension
        self.default_dof_pos = GMT_DEFAULT_DOF_POS.copy()
        if self.default_dof_pos.shape != (self.num_dofs,):
            raise ValueError(
                f"GMT default pose has {self.default_dof_pos.size} joints, "
                f"tracker config controls {self.num_dofs}"
            )
        self.stiffness = np.asarray(self.tracker_spec.stiffness, dtype=np.float32)
        self.damping = np.asarray(self.tracker_spec.damping, dtype=np.float32)
        self.torque_limits = np.array(
            [
                88,
                139,
                88,
                139,
                50,
                50,
                88,
                139,
                88,
                139,
                50,
                50,
                88,
                50,
                50,
                25,
                25,
                25,
                25,
                25,
                25,
                25,
                25,
            ],
            dtype=np.float32,
        )

        self.action_scale = float(self.tracker_spec.action_scale)
        self.tar_obs_steps = np.array(
            [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
            dtype=np.int32,
        )
        self.n_proprio = 3 + 2 + 3 * self.num_actions
        self.history_len = 20
        self.dof_pos_scale = float(self.tracker_spec.normalization["dof_pos_scale"])
        self.dof_vel_scale = float(self.tracker_spec.normalization["dof_vel_scale"])
        self.ang_vel_scale = float(self.tracker_spec.normalization["ang_vel_scale"])
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.pd_target = self.default_dof_pos.copy()
        self.proprio_history_buf = deque(maxlen=self.history_len)
        self._hard_limit_projection_count = 0

    def _coerce_fall_config(self, fall_config):
        if fall_config is None:
            return FallConfig()
        if isinstance(fall_config, FallConfig):
            return fall_config
        return FallConfig(
            enabled=bool(fall_config.get("enabled", True)),
            min_root_height=float(fall_config.get("min_root_height", 0.20)),
            max_body_tilt=float(fall_config.get("max_body_tilt", 120.0)),
            consecutive_frames=max(1, int(fall_config.get("consecutive_frames", 1))),
        )

    def _resolve_device(self):
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA is not available")
        return self.device

    def _resolve_model_path(self) -> Path:
        if self.model_path is None:
            return self.gmt_root / "assets" / "robots" / self.robot / f"{self.robot}.xml"
        if self.model_path.is_absolute():
            return self.model_path
        return (Path.cwd() / self.model_path).resolve()

    def _resolve_policy_path(self) -> Path:
        if self.policy_path is None:
            return self.gmt_root / "assets" / "pretrained_checkpoints" / "pretrained.pt"
        if self.policy_path.is_absolute():
            return self.policy_path
        return (Path.cwd() / self.policy_path).resolve()

    def initialize(self):
        if self.initialized:
            return
        if self.robot != "g1":
            raise ValueError(f"Robot type {self.robot} not supported")
        if not self.gmt_root.exists():
            raise FileNotFoundError(f"GMT root not found: {self.gmt_root}")

        import mujoco

        self.torch_device = self._resolve_device()
        model_path = self._resolve_model_path()
        policy_path = self._resolve_policy_path()
        if not model_path.exists():
            raise FileNotFoundError(f"MuJoCo model not found: {model_path}")
        if not policy_path.exists():
            raise FileNotFoundError(f"Policy checkpoint not found: {policy_path}")

        with _working_directory(model_path.parent):
            self.model = mujoco.MjModel.from_xml_path(str(model_path))
        expected_actuators = self.tracker_spec.actuator_dimension
        if expected_actuators is not None and int(self.model.nu) != int(expected_actuators):
            raise ValueError(
                f"MuJoCo actuator dimension {self.model.nu} does not match "
                f"tracker config actuator dimension {expected_actuators}"
            )
        if int(self.model.nu) != int(self.num_dofs):
            raise ValueError(
                "GMT direct torque assignment requires actuator_dimension to equal "
                "controlled_joint_dimension; configure an actuator mapping before using different values"
            )
        self.model.opt.timestep = self.sim_dt
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_step(self.model, self.data)

        self.policy_jit = torch.jit.load(str(policy_path), map_location=self.torch_device)
        self.policy_jit.eval()
        if self.render:
            from execution_runtime.tracker.viewer import SplitScreenViewer

            self.split_viewer = SplitScreenViewer(self.model, self.data, num_dofs=self.num_dofs)
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.pd_target = self.default_dof_pos.copy()
        self.proprio_history_buf.clear()
        self._last_runtime_diagnostics = None
        self._last_foot_positions = {}
        self._last_foot_sample_time = None
        self._fall_streak = 0
        self._clear_external_force()
        for _ in range(self.history_len):
            self.proprio_history_buf.append(np.zeros(self.n_proprio, dtype=np.float32))
        self.initialized = True

    def get_robot_state(self) -> RobotState:
        self._require_initialized()
        qpos = self.data.qpos.astype(np.float32)
        qvel = self.data.qvel.astype(np.float32)
        return RobotState(
            root_pos=qpos[:3].copy(),
            root_quat=qpos[3:7].copy(),
            dof_pos=qpos[-self.num_dofs :].copy(),
            root_lin_vel=qvel[:3].copy(),
            root_ang_vel=qvel[3:6].copy(),
            dof_vel=qvel[-self.num_dofs :].copy(),
        )

    def reset_to_reference_frame(self, reference_frames: ReferenceFrames) -> None:
        self._require_initialized()
        if reference_frames.root_pos.shape[0] < 1:
            raise ValueError("reference_frames must contain at least one frame")

        import mujoco

        self._clear_external_force()
        root_rot_xyzw = np.asarray(reference_frames.root_rot[0], dtype=np.float32)
        root_quat_wxyz = np.array(
            [root_rot_xyzw[3], root_rot_xyzw[0], root_rot_xyzw[1], root_rot_xyzw[2]],
            dtype=np.float32,
        )
        self.data.qpos[:3] = np.asarray(reference_frames.root_pos[0], dtype=np.float32)
        self.data.qpos[3:7] = root_quat_wxyz
        self.data.qpos[-self.num_dofs :] = np.asarray(reference_frames.dof_pos[0], dtype=np.float32)
        self.data.qvel[:] = 0.0
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.pd_target = np.asarray(reference_frames.dof_pos[0], dtype=np.float32).copy()
        mujoco.mj_forward(self.model, self.data)
        self._last_runtime_diagnostics = None
        self._last_foot_positions = {}
        self._last_foot_sample_time = None
        self._fill_proprio_history_from_current_state()

    def reset_to_robot_state(self, state: RobotState) -> None:
        """Reset MuJoCo to a validated full robot state for paired experiments."""
        self._require_initialized()
        arrays = {
            "root_pos": (state.root_pos, (3,)),
            "root_quat": (state.root_quat, (4,)),
            "dof_pos": (state.dof_pos, (self.num_dofs,)),
            "root_lin_vel": (state.root_lin_vel, (3,)),
            "root_ang_vel": (state.root_ang_vel, (3,)),
            "dof_vel": (state.dof_vel, (self.num_dofs,)),
        }
        values = {}
        for name, (value, shape) in arrays.items():
            arr = np.asarray(value, dtype=np.float64)
            if arr.shape != shape or not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must be finite with shape {shape}, got {arr.shape}")
            values[name] = arr
        quat_norm = float(np.linalg.norm(values["root_quat"]))
        if quat_norm < 1e-8:
            raise ValueError("root_quat must have non-zero norm")
        self.data.qpos[:3] = values["root_pos"]
        self.data.qpos[3:7] = values["root_quat"] / quat_norm
        self.data.qpos[-self.num_dofs:] = values["dof_pos"]
        self.data.qvel[:3] = values["root_lin_vel"]
        self.data.qvel[3:6] = values["root_ang_vel"]
        self.data.qvel[-self.num_dofs:] = values["dof_vel"]
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.pd_target = values["dof_pos"].astype(np.float32).copy()
        self._clear_external_force()
        import mujoco
        mujoco.mj_forward(self.model, self.data)
        self._last_runtime_diagnostics = None
        self._last_foot_positions = {}
        self._last_foot_sample_time = None
        self._fall_streak = 0
        self._fill_proprio_history_from_current_state()

    def apply_perturbation(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Apply one validated boundary perturbation and return its realized values."""
        self._require_initialized()
        self._clear_external_force()
        kind = str(spec.get("kind") or "")
        magnitude = float(spec.get("magnitude", 0.0))
        if not np.isfinite(magnitude) or magnitude < 0.0:
            raise ValueError("perturbation magnitude must be finite and non-negative")
        realized = {"kind": kind, "magnitude": magnitude}
        if kind == "pose":
            axis = np.asarray(spec.get("axis") or [1.0, 0.0, 0.0], dtype=np.float64)
            if axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) < 1e-8:
                raise ValueError("pose perturbation axis must be a finite non-zero xyz vector")
            axis /= np.linalg.norm(axis)
            half = 0.5 * magnitude
            delta = np.r_[np.cos(half), axis * np.sin(half)]
            current = np.asarray(self.data.qpos[3:7], dtype=np.float64)
            w1, x1, y1, z1 = delta
            w2, x2, y2, z2 = current
            updated = np.array([
                w1*w2 - x1*x2 - y1*y2 - z1*z2,
                w1*x2 + x1*w2 + y1*z2 - z1*y2,
                w1*y2 - x1*z2 + y1*w2 + z1*x2,
                w1*z2 + x1*y2 - y1*x2 + z1*w2,
            ])
            self.data.qpos[3:7] = updated / np.linalg.norm(updated)
        elif kind == "velocity":
            direction = np.asarray(spec.get("direction") or [1.0, 0.0, 0.0], dtype=np.float64)
            if direction.shape != (3,) or not np.all(np.isfinite(direction)) or np.linalg.norm(direction) < 1e-8:
                raise ValueError("velocity perturbation direction must be a finite non-zero xyz vector")
            direction /= np.linalg.norm(direction)
            self.data.qvel[:3] += magnitude * direction
            realized["direction"] = direction.astype(float).tolist()
        elif kind == "push":
            direction = np.asarray(spec.get("direction") or [1.0, 0.0, 0.0], dtype=np.float64)
            if direction.shape != (3,) or not np.all(np.isfinite(direction)) or np.linalg.norm(direction) < 1e-8:
                raise ValueError("push direction must be a finite non-zero xyz vector")
            body_id = int(spec.get("body_id", 1))
            duration_s = float(spec.get("duration_s", 0.2))
            if body_id <= 0 or body_id >= int(self.model.nbody):
                raise ValueError(f"push body_id must be in [1, {int(self.model.nbody) - 1}]")
            if not np.isfinite(duration_s) or duration_s <= 0.0:
                raise ValueError("push duration_s must be positive and finite")
            self._external_force = magnitude * direction / np.linalg.norm(direction)
            self._external_force_body_id = body_id
            self._external_force_steps_remaining = max(1, int(round(duration_s / self.sim_dt)))
            realized.update({"duration_s": duration_s, "body_id": body_id})
        else:
            raise ValueError(f"unsupported perturbation kind: {kind}")
        import mujoco
        mujoco.mj_forward(self.model, self.data)
        realized["state"] = {
            "root_pos": self.data.qpos[:3].astype(float).tolist(),
            "root_quat": self.data.qpos[3:7].astype(float).tolist(),
            "root_lin_vel": self.data.qvel[:3].astype(float).tolist(),
        }
        return realized

    def _clear_external_force(self) -> None:
        if self.data is not None:
            self.data.xfrc_applied[:] = 0.0
        self._external_force = np.zeros(3, dtype=np.float64)
        self._external_force_steps_remaining = 0

    def _sample_reference_at_step(
        self, sampler: "_ReferenceSampler", control_step: int
    ):
        t = np.array([control_step * self.control_dt], dtype=np.float32)
        root_pos, root_rot, root_vel, _, dof_pos, _ = sampler.sample(t)
        return root_pos[0], root_rot[0], dof_pos[0], root_vel[0]

    def prewarm(
        self,
        reference_frames: ReferenceFrames,
        *,
        future_reference_frames: ReferenceFrames = None,
        steps: int = 3,
        future_reference_end_behavior: str = "hold",
    ) -> dict:
        """Run policy inference from the real reset state without stepping physics."""
        self._require_initialized()
        steps = max(0, int(steps))
        sampler = _ReferenceSampler(reference_frames)
        future_sampler = (
            _ReferenceSampler(future_reference_frames)
            if future_reference_frames is not None
            else None
        )
        proposed_target = self.pd_target.copy()
        for step in range(steps):
            obs = self._build_observation(
                sampler,
                min(step, max(0, int(math.ceil(sampler.length / self.control_dt)) - 1)),
                future_sampler=future_sampler,
                future_reference_end_behavior=future_reference_end_behavior,
            )
            obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.torch_device)
            with torch.no_grad():
                raw_action = self.policy_jit(obs_tensor).detach().cpu().numpy().squeeze()
            if np.asarray(raw_action).shape != (self.num_actions,):
                raise ValueError(
                    f"GMT prewarm output shape {np.asarray(raw_action).shape} does not "
                    f"match {self.num_actions}"
                )
            if not np.all(np.isfinite(raw_action)):
                raise ValueError("GMT prewarm produced NaN/Inf")
            self.last_action = np.clip(raw_action, -10.0, 10.0).astype(np.float32)
            proposed_target = (
                self.last_action * self.action_scale + self.default_dof_pos
            ).astype(np.float32)
        self.pd_target = proposed_target
        return {
            "steps": steps,
            "padding": "repeat_earliest_real_state",
            "physics_steps": 0,
        }

    def track(
        self,
        reference_frames: ReferenceFrames,
        future_reference_frames: ReferenceFrames = None,
        control_mode: str = "policy",
        action_ramp_steps: int = 0,
        handoff_previous_target: Optional[list] = None,
        handoff_ramp_steps: int = 0,
        handoff_ramp_schedule: str = "smoothstep",
        pd_target_slew_rate_rad_s: Optional[float] = None,
        future_preview_horizon_steps: Optional[int] = None,
        future_reference_end_behavior: str = "hold",
        segment_label: Optional[str] = None,
        capture_step_trace: bool = False,
        step_callback: Optional[Callable[..., None]] = None,
        video_output_dir: Optional[str] = None,
        perturbation_schedule: Optional[Dict[str, Any]] = None,
    ) -> RunnerTrackResult:
        self._require_initialized()
        if self.split_viewer is not None:
            self.split_viewer.set_label(segment_label)

        # ── video recording via MuJoCo offscreen ──
        _record = os.environ.get("HUMASKILL_RECORD", "").strip() == "1"
        _video_follow_yaw = os.environ.get("HUMASKILL_RECORD_VIEW", "").strip() == "robot_side"
        _video_frames = [] if _record else None
        _video_renderer = None
        _video_camera = None
        if _record:
            import mujoco
            _video_renderer = mujoco.Renderer(self.model, height=480, width=640)
            _video_camera = mujoco.MjvCamera()
            _video_camera.distance = 3.5
            _video_camera.elevation = -15
            _video_camera.azimuth = 90
            _video_camera.lookat[:] = self.data.qpos[:3]
            _video_renderer.update_scene(self.data, _video_camera)

        def _finish_video():
            try:
                return (
                    _compile_video(
                        _video_frames,
                        video_output_dir,
                        fps=1.0 / self.control_dt,
                    )
                    if _video_frames
                    else None
                )
            finally:
                if _video_renderer is not None:
                    _video_renderer.close()
        if control_mode not in {"policy", "pd_hold"}:
            raise ValueError(f"Unsupported control_mode: {control_mode}")
        future_reference_end_behavior = str(
            future_reference_end_behavior
        ).strip().lower()
        if future_reference_end_behavior not in {"hold", "wrap"}:
            raise ValueError(
                "future_reference_end_behavior must be 'hold' or 'wrap', got "
                f"{future_reference_end_behavior!r}"
            )
        sampler = _ReferenceSampler(reference_frames)
        future_sampler = (
            _ReferenceSampler(future_reference_frames)
            if future_reference_frames is not None
            else None
        )
        num_control_steps = max(1, int(math.ceil(sampler.length / self.control_dt)))
        schedule_step = None
        perturbation_event = None
        if perturbation_schedule is not None:
            schedule = dict(perturbation_schedule)
            time_from_end = float(schedule.get("time_from_end_s", 0.0))
            magnitude = float(schedule.get("magnitude", 0.0))
            direction = np.asarray(
                schedule.get("direction", [1.0, 0.0, 0.0]), dtype=np.float64
            )
            if not np.isfinite(time_from_end) or time_from_end < 0.0:
                raise ValueError(
                    "perturbation_schedule.time_from_end_s must be finite and non-negative"
                )
            if not np.isfinite(magnitude) or magnitude < 0.0:
                raise ValueError(
                    "perturbation_schedule.magnitude must be finite and non-negative"
                )
            if (
                direction.shape != (3,)
                or not np.all(np.isfinite(direction))
                or np.linalg.norm(direction) < 1e-8
            ):
                raise ValueError(
                    "perturbation_schedule.direction must be a finite non-zero xyz vector"
                )
            schedule_step = max(
                0,
                (num_control_steps - 1)
                - int(round(time_from_end / float(self.control_dt))),
            )
            perturbation_schedule = {
                **schedule,
                "time_from_end_s": time_from_end,
                "magnitude": magnitude,
                "direction": (
                    direction / np.linalg.norm(direction)
                ).tolist(),
                "scheduled_control_step": int(schedule_step),
                "num_control_steps": int(num_control_steps),
            }
        _buffer = EvaluationBuffer()
        self._hard_limit_projection_count = 0
        self._pd_target_slew_clipped_steps = 0
        self._pd_target_requested_max_step_rad = 0.0
        self._pd_target_applied_max_step_rad = 0.0
        handoff_ramp_alphas = []
        if handoff_previous_target is not None:
            handoff_previous_target = np.asarray(
                handoff_previous_target, dtype=np.float32
            )
            if handoff_previous_target.shape != (self.num_dofs,) or not np.all(
                np.isfinite(handoff_previous_target)
            ):
                raise ValueError("handoff_previous_target must be finite 23-DoF")
            self.pd_target = handoff_previous_target.copy()
        handoff_ramp_steps = max(0, int(handoff_ramp_steps))
        if handoff_ramp_schedule not in {"linear", "smoothstep"}:
            raise ValueError("handoff_ramp_schedule must be linear or smoothstep")
        if pd_target_slew_rate_rad_s is not None:
            pd_target_slew_rate_rad_s = float(pd_target_slew_rate_rad_s)
            if (
                not np.isfinite(pd_target_slew_rate_rad_s)
                or pd_target_slew_rate_rad_s <= 0.0
            ):
                raise ValueError(
                    "pd_target_slew_rate_rad_s must be positive and finite"
                )
        joint_limits = np.asarray(
            self.model.jnt_range[1 : 1 + self.num_dofs], dtype=np.float32
        )
        safe_joint_lower, safe_joint_upper = _safe_joint_bounds(
            joint_limits, self.joint_limit_margin_rad
        )
        joint_names = list(self.tracker_spec.native_joint_names)

        for control_step in range(num_control_steps):
            step_started = time.perf_counter()
            ref_rp, ref_rr, ref_dof, ref_vel = self._sample_reference_at_step(sampler, control_step)
            previous_action = self.last_action.copy()
            previous_pd_target = self.pd_target.copy()

            if control_mode == "pd_hold":
                self.last_action = np.zeros(self.num_actions, dtype=np.float32)
                self.pd_target = ref_dof.astype(np.float32).copy()
            else:
                obs = self._build_observation(
                    sampler,
                    control_step,
                    future_sampler=future_sampler,
                    future_preview_horizon_steps=future_preview_horizon_steps,
                    future_reference_end_behavior=future_reference_end_behavior,
                )
                obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.torch_device)
                with torch.no_grad():
                    raw_action = self.policy_jit(obs_tensor).detach().cpu().numpy().squeeze()
                if np.asarray(raw_action).shape != (self.num_actions,):
                    raise ValueError(
                        f"GMT policy output shape {np.asarray(raw_action).shape} does not match "
                        f"configured policy output dimension {self.num_actions}"
                    )
                raw_action = np.clip(raw_action, -10.0, 10.0)
                if action_ramp_steps > 0 and control_step < action_ramp_steps:
                    alpha = float(control_step + 1) / float(action_ramp_steps)
                    raw_action = (1.0 - alpha) * previous_action + alpha * raw_action
                self.last_action = raw_action.astype(np.float32).copy()
                scaled_actions = raw_action * self.action_scale
                proposed_pd_target = (
                    scaled_actions.astype(np.float32) + self.default_dof_pos
                )
                if (
                    handoff_previous_target is not None
                    and handoff_ramp_steps > 0
                    and control_step < handoff_ramp_steps
                ):
                    x = float(control_step + 1) / float(handoff_ramp_steps)
                    alpha = 3.0 * x * x - 2.0 * x * x * x if handoff_ramp_schedule == "smoothstep" else x
                    self.pd_target = (
                        (1.0 - alpha) * handoff_previous_target
                        + alpha * proposed_pd_target
                    )
                    handoff_ramp_alphas.append(float(alpha))
                else:
                    self.pd_target = proposed_pd_target
            requested_pd_target = np.clip(
                self.pd_target, safe_joint_lower, safe_joint_upper
            )
            requested_delta = requested_pd_target - previous_pd_target
            self._pd_target_requested_max_step_rad = max(
                self._pd_target_requested_max_step_rad,
                float(np.max(np.abs(requested_delta), initial=0.0)),
            )
            if control_mode == "policy" and pd_target_slew_rate_rad_s is not None:
                max_step = float(pd_target_slew_rate_rad_s) * self.control_dt
                applied_delta = np.clip(requested_delta, -max_step, max_step)
                if np.any(np.abs(applied_delta - requested_delta) > 1e-8):
                    self._pd_target_slew_clipped_steps += 1
                self.pd_target = previous_pd_target + applied_delta
            else:
                self.pd_target = requested_pd_target
            self.pd_target = np.clip(
                self.pd_target, safe_joint_lower, safe_joint_upper
            )
            self._pd_target_applied_max_step_rad = max(
                self._pd_target_applied_max_step_rad,
                float(
                    np.max(
                        np.abs(self.pd_target - previous_pd_target), initial=0.0
                    )
                ),
            )

            for _ in range(self.sim_decimation):
                self._step_mujoco_physics()

            if schedule_step is not None and control_step == schedule_step:
                event = self.apply_perturbation(
                    {
                        "kind": "velocity",
                        "magnitude": perturbation_schedule["magnitude"],
                        "direction": perturbation_schedule["direction"],
                    }
                )
                event.update(
                    {
                        "control_step": int(control_step),
                        "time_from_end_s": float(
                            perturbation_schedule["time_from_end_s"]
                        ),
                        "scheduled_control_step": int(schedule_step),
                        "num_control_steps": int(num_control_steps),
                    }
                )
                perturbation_event = event

            self._render_frame(ref_rp, ref_rr, ref_dof)

            state = self.get_robot_state()
            runtime_diag = self._capture_runtime_diagnostics(state)
            step_metrics: Dict[str, Any] = {
                "maje": float(np.mean(np.abs(state.dof_pos - ref_dof))),
                "root_height_error": float(abs(state.root_pos[2] - ref_rp[2])),
                "base_roll": runtime_diag["base_roll"],
                "base_pitch": runtime_diag["base_pitch"],
                "success_margin": float(state.root_pos[2] - self.fall_config.min_root_height),
                "root_velocity_norm": runtime_diag["root_velocity_norm"],
                "qvel_norm": runtime_diag["qvel_norm"],
                "sim_time": runtime_diag["sim_time"],
            }
            _buffer.record(
                step=control_step,
                tracked_root_pos=state.root_pos,
                tracked_root_quat_wxyz=state.root_quat,
                tracked_dof_pos=state.dof_pos,
                tracked_lin_vel=state.root_lin_vel,
                ref_root_pos=ref_rp,
                ref_root_rot_xyzw=ref_rr,
                ref_dof_pos=ref_dof,
                ref_lin_vel=ref_vel,
                base_roll=runtime_diag["base_roll"],
                base_pitch=runtime_diag["base_pitch"],
                qvel_norm=runtime_diag["qvel_norm"],
                root_velocity_norm=runtime_diag["root_velocity_norm"],
                foot_contacts=runtime_diag["foot_contacts"],
                foot_positions=runtime_diag["foot_positions"],
                joint_limit_violation=bool(
                    np.any(
                        state.dof_pos < joint_limits[:, 0] - 1e-5
                    )
                    or np.any(
                        state.dof_pos > joint_limits[:, 1] + 1e-5
                    )
                ),
            )
            if step_callback is not None:
                step_callback(
                    step=control_step,
                    num_steps=num_control_steps,
                    step_metrics=step_metrics,
                    status="tracking",
                )
            if control_mode == "pd_hold":
                self.proprio_history_buf.append(self._compute_proprio_obs())

            render_speed = getattr(self, "render_realtime_rate", None)
            if render_speed is not None and render_speed > 0.0:
                target_dt = self.control_dt / float(render_speed)
                remaining = target_dt - (time.perf_counter() - step_started)
                if remaining > 0.0:
                    time.sleep(remaining)

            # ── capture video frame ──
            if _record and _video_renderer is not None:
                _video_camera.lookat[:] = self.data.qpos[:3]
                if _video_follow_yaw:
                    _video_camera.azimuth = 90 + math.degrees(
                        float(_quat_wxyz_to_euler(self.data.qpos[3:7])[2])
                    )
                _video_renderer.update_scene(self.data, _video_camera)
                _video_frames.append(_video_renderer.render().copy())

            self._fall_streak = self._fall_streak + 1 if self._has_fallen() else 0
            if self._fall_streak >= self.fall_config.consecutive_frames:
                metrics = compute_segment_metrics(
                    _buffer, self.control_dt, self.fall_config.min_root_height,
                    reference_fps=sampler.fps,
                )
                diagnostics = {
                    "first_second_stability": compute_first_second_stability(
                        _buffer, self.control_dt
                    ),
                    "step_trace": compute_step_diagnostics(
                        _buffer, self.control_dt, self.fall_config.min_root_height
                    ) if capture_step_trace else [],
                    "joint_limit_diagnostics": joint_limit_diagnostics(
                        np.asarray(_buffer._tracked_dof_pos),
                        joint_limits,
                        joint_names,
                    ),
                    "pd_target_joint_margin_rad": self.joint_limit_margin_rad,
                    "hard_limit_projection_substeps": self._hard_limit_projection_count,
                    "pd_target_slew_rate_rad_s": pd_target_slew_rate_rad_s,
                    "pd_target_slew_clipped_steps": self._pd_target_slew_clipped_steps,
                    "pd_target_requested_max_step_rad": self._pd_target_requested_max_step_rad,
                    "pd_target_applied_max_step_rad": self._pd_target_applied_max_step_rad,
                    "future_reference_end_behavior": future_reference_end_behavior,
                    "handoff_ramp_steps": handoff_ramp_steps,
                    "handoff_ramp_schedule": handoff_ramp_schedule,
                    "handoff_ramp_alphas": handoff_ramp_alphas,
                    "perturbation_schedule": perturbation_schedule,
                    "perturbation_event": perturbation_event,
                }
                _video_path = _finish_video()
                return RunnerTrackResult(
                    success=False,
                    num_frames=control_step + 1,
                    failed_reason="fell",
                    video_path=_video_path,
                    metrics=metrics,
                    diagnostics=diagnostics,
                )

        metrics = compute_segment_metrics(
            _buffer, self.control_dt, self.fall_config.min_root_height,
            reference_fps=sampler.fps,
        )
        diagnostics = {
            "first_second_stability": compute_first_second_stability(
                _buffer, self.control_dt
            ),
            "step_trace": compute_step_diagnostics(
                _buffer, self.control_dt, self.fall_config.min_root_height
            ) if capture_step_trace else [],
            "joint_limit_diagnostics": joint_limit_diagnostics(
                np.asarray(_buffer._tracked_dof_pos),
                joint_limits,
                joint_names,
            ),
            "pd_target_joint_margin_rad": self.joint_limit_margin_rad,
            "hard_limit_projection_substeps": self._hard_limit_projection_count,
            "pd_target_slew_rate_rad_s": pd_target_slew_rate_rad_s,
            "pd_target_slew_clipped_steps": self._pd_target_slew_clipped_steps,
            "pd_target_requested_max_step_rad": self._pd_target_requested_max_step_rad,
            "pd_target_applied_max_step_rad": self._pd_target_applied_max_step_rad,
            "future_reference_end_behavior": future_reference_end_behavior,
            "handoff_ramp_steps": handoff_ramp_steps,
            "handoff_ramp_schedule": handoff_ramp_schedule,
            "handoff_ramp_alphas": handoff_ramp_alphas,
            "perturbation_schedule": perturbation_schedule,
            "perturbation_event": perturbation_event,
        }
        _video_path = _finish_video()
        return RunnerTrackResult(
            success=True,
            num_frames=num_control_steps,
            video_path=_video_path,
            metrics=metrics,
            diagnostics=diagnostics,
        )

    def _require_initialized(self):
        if not self.initialized:
            raise RuntimeError("GMTTrackingRunner is not initialized. Call initialize() first.")

    def _extract_data(self):
        dof_pos = self.data.qpos.astype(np.float32)[-self.num_dofs :]
        dof_vel = self.data.qvel.astype(np.float32)[-self.num_dofs :]
        quat = self.data.sensor("orientation").data.astype(np.float32)
        ang_vel = self.data.sensor("angular-velocity").data.astype(np.float32)
        return dof_pos.copy(), dof_vel.copy(), quat.copy(), ang_vel.copy()

    def _compute_proprio_obs(self) -> np.ndarray:
        dof_pos, dof_vel, quat, ang_vel = self._extract_data()
        rpy = _quat_wxyz_to_euler(quat)
        obs_dof_vel = dof_vel.copy()
        obs_dof_vel[[4, 5, 10, 11]] = 0.0
        obs_prop = np.concatenate(
            [
                ang_vel * self.ang_vel_scale,
                rpy[:2],
                (dof_pos - self.default_dof_pos) * self.dof_pos_scale,
                obs_dof_vel * self.dof_vel_scale,
                self.last_action,
            ]
        ).astype(np.float32)
        if obs_prop.shape[0] != self.n_proprio:
            raise RuntimeError(f"Expected proprio dim {self.n_proprio}, got {obs_prop.shape[0]}")
        return obs_prop

    def _fill_proprio_history_from_current_state(self) -> None:
        obs_prop = self._compute_proprio_obs()
        self.proprio_history_buf.clear()
        for _ in range(self.history_len):
            self.proprio_history_buf.append(obs_prop.copy())

    def _get_foot_body_ids(self):
        if self._foot_body_ids is not None:
            return self._foot_body_ids
        ids = {}
        for foot, body_name in {
            "left": "left_ankle_roll_link",
            "right": "right_ankle_roll_link",
        }.items():
            try:
                ids[foot] = int(self.model.body(body_name).id)
            except Exception:
                ids[foot] = None
        self._foot_body_ids = ids
        return ids

    def _get_foot_contacts(self):
        foot_ids = self._get_foot_body_ids()
        contacts = {foot: False for foot in foot_ids}
        if not contacts:
            return contacts
        for i in range(int(self.data.ncon)):
            contact = self.data.contact[i]
            body1 = int(self.model.geom_bodyid[int(contact.geom1)])
            body2 = int(self.model.geom_bodyid[int(contact.geom2)])
            for foot, body_id in foot_ids.items():
                if body_id is not None and (body1 == body_id or body2 == body_id):
                    contacts[foot] = True
        return contacts

    def _get_foot_positions(self):
        positions = {}
        for foot, body_id in self._get_foot_body_ids().items():
            if body_id is None:
                continue
            positions[foot] = self.data.xpos[body_id].astype(np.float32).copy()
        return positions

    def _get_foot_linear_velocities(self, positions):
        sample_time = float(self.data.time)
        velocities = {}
        dt = None
        if self._last_foot_sample_time is not None:
            dt = sample_time - float(self._last_foot_sample_time)
        for foot, pos in positions.items():
            if dt is not None and dt > 1e-6 and foot in self._last_foot_positions:
                velocities[foot] = (
                    (np.asarray(pos, dtype=np.float32) - self._last_foot_positions[foot]) / float(dt)
                ).astype(np.float32)
            else:
                velocities[foot] = np.zeros(3, dtype=np.float32)
        self._last_foot_positions = {
            foot: np.asarray(pos, dtype=np.float32).copy() for foot, pos in positions.items()
        }
        self._last_foot_sample_time = sample_time
        return velocities

    def _capture_runtime_diagnostics(self, state: RobotState):
        rpy = _quat_wxyz_to_euler(state.root_quat)
        qvel = self.data.qvel.astype(np.float32)
        root_velocity_norm = float(np.linalg.norm(state.root_lin_vel))
        foot_positions = self._get_foot_positions()
        foot_linear_velocities = self._get_foot_linear_velocities(foot_positions)
        diagnostics = {
            "base_roll": float(rpy[0]),
            "base_pitch": float(rpy[1]),
            "qvel_norm": float(np.linalg.norm(qvel)),
            "root_velocity_norm": root_velocity_norm,
            "foot_contacts": self._get_foot_contacts(),
            "foot_positions": foot_positions,
            "foot_linear_velocities": foot_linear_velocities,
            "sim_time": float(self.data.time),
        }
        self._last_runtime_diagnostics = diagnostics
        return diagnostics

    def get_runtime_diagnostics(self):
        self._require_initialized()
        if self._last_runtime_diagnostics is not None:
            sim_time = float(self._last_runtime_diagnostics.get("sim_time", -1.0))
            if abs(sim_time - float(self.data.time)) <= 1e-9:
                return self._last_runtime_diagnostics
        return self._capture_runtime_diagnostics(self.get_robot_state())

    def _build_observation(
        self,
        sampler: _ReferenceSampler,
        control_step: int,
        future_sampler: _ReferenceSampler = None,
        future_preview_horizon_steps: Optional[int] = None,
        future_reference_end_behavior: str = "hold",
    ) -> np.ndarray:
        mimic_obs = self._get_mimic_obs(
            sampler,
            control_step,
            future_sampler=future_sampler,
            future_preview_horizon_steps=future_preview_horizon_steps,
            future_reference_end_behavior=future_reference_end_behavior,
        )
        obs_prop = self._compute_proprio_obs()
        obs_hist = np.array(self.proprio_history_buf, dtype=np.float32).flatten()
        obs_buf = np.concatenate([mimic_obs, obs_prop, obs_hist]).astype(np.float32)
        self.proprio_history_buf.append(obs_prop)
        return obs_buf

    def _sample_future_reference_window(
        self,
        sampler: _ReferenceSampler,
        motion_times: np.ndarray,
        future_sampler: _ReferenceSampler = None,
        current_motion_time: float = 0.0,
        future_preview_horizon_steps: Optional[int] = None,
        future_reference_end_behavior: str = "hold",
    ):
        # End behavior is an execution contract, not a global sampler policy.
        # Prevalidated legacy GMT assets were audited with loop-phase wrapping,
        # while finite generated references must hold their terminal pose.
        wrap_future = future_reference_end_behavior == "wrap"
        root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel = sampler.sample(
            motion_times, wrap=wrap_future
        )
        if future_sampler is None:
            return root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel

        future_mask = motion_times >= sampler.length
        if future_preview_horizon_steps is not None:
            horizon_s = max(0, int(future_preview_horizon_steps)) * self.control_dt
            future_mask &= motion_times <= float(current_motion_time) + horizon_s
        if not np.any(future_mask):
            return root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel

        future_times = motion_times[future_mask] - sampler.length
        (
            future_root_pos,
            future_root_rot,
            future_root_vel,
            future_root_ang_vel,
            future_dof_pos,
            future_dof_vel,
        ) = future_sampler.sample(future_times, wrap=wrap_future)
        root_pos[future_mask] = future_root_pos
        root_rot[future_mask] = future_root_rot
        root_vel[future_mask] = future_root_vel
        root_ang_vel[future_mask] = future_root_ang_vel
        dof_pos[future_mask] = future_dof_pos
        dof_vel[future_mask] = future_dof_vel
        return root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel

    def _get_mimic_obs(
        self,
        sampler: _ReferenceSampler,
        control_step: int,
        future_sampler: _ReferenceSampler = None,
        future_preview_horizon_steps: Optional[int] = None,
        future_reference_end_behavior: str = "hold",
    ) -> np.ndarray:
        motion_time = control_step * self.control_dt
        obs_motion_times = self.tar_obs_steps.astype(np.float32) * self.control_dt + motion_time
        root_pos, root_rot, root_vel, root_ang_vel, dof_pos, _ = (
            self._sample_future_reference_window(
                sampler,
                obs_motion_times,
                future_sampler=future_sampler,
                current_motion_time=motion_time,
                future_preview_horizon_steps=future_preview_horizon_steps,
                future_reference_end_behavior=future_reference_end_behavior,
            )
        )
        roll, pitch, _ = _quat_xyzw_to_euler_batch(root_rot)
        root_vel = _quat_rotate_inverse_xyzw(root_rot, root_vel)
        root_ang_vel = _quat_rotate_inverse_xyzw(root_rot, root_ang_vel)
        mimic_obs = np.concatenate(
            [
                root_pos[:, 2:3],
                roll[:, None],
                pitch[:, None],
                root_vel,
                root_ang_vel[:, 2:3],
                dof_pos,
            ],
            axis=-1,
        )
        return mimic_obs.reshape(-1).astype(np.float32)

    def _step_mujoco_physics(self):
        import mujoco

        dof_pos = self.data.qpos.astype(np.float32)[-self.num_dofs :]
        dof_vel = self.data.qvel.astype(np.float32)[-self.num_dofs :]
        torque = (self.pd_target - dof_pos) * self.stiffness - dof_vel * self.damping
        torque = np.clip(torque, -self.torque_limits, self.torque_limits)
        self.data.ctrl[:] = torque
        if self._external_force_steps_remaining > 0:
            self.data.xfrc_applied[self._external_force_body_id, :3] = self._external_force
            self._external_force_steps_remaining -= 1
            if self._external_force_steps_remaining == 0:
                # The current step still consumes the final force sample; clear after it.
                mujoco.mj_step(self.model, self.data)
                self._enforce_hard_joint_limits()
                self.data.xfrc_applied[self._external_force_body_id, :3] = 0.0
                return
        mujoco.mj_step(self.model, self.data)
        self._enforce_hard_joint_limits()

    def _enforce_hard_joint_limits(self) -> None:
        """Model physical hard stops that MuJoCo's soft constraints may overshoot."""
        import mujoco

        joint_limits = self.model.jnt_range[1 : 1 + self.num_dofs]
        dof_pos = self.data.qpos[-self.num_dofs :]
        dof_vel = self.data.qvel[-self.num_dofs :]
        projected_pos, projected_vel, changed = _project_hard_joint_limits(
            dof_pos, dof_vel, joint_limits
        )
        if not changed:
            return
        dof_pos[:] = projected_pos
        dof_vel[:] = projected_vel
        self._hard_limit_projection_count += 1
        mujoco.mj_forward(self.model, self.data)

    def _render_frame(self, ref_rp=None, ref_rr=None, ref_dof=None):
        if self.split_viewer is None:
            return
        if ref_rp is not None:
            self.split_viewer.update_reference(ref_rp, ref_rr, ref_dof)
        self.split_viewer.render()

    def _has_fallen(self) -> bool:
        if not self.fall_config.enabled:
            return False
        state = self.get_robot_state()
        root_height = float(state.root_pos[2])
        body_tilt = _estimate_body_tilt_degrees(state.root_quat)
        if root_height < self.fall_config.min_root_height:
            return True
        if body_tilt > self.fall_config.max_body_tilt:
            return True
        return False
