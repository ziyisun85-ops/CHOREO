from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from execution_runtime.canonical import CanonicalReference, CanonicalRobotState
from execution_runtime.metrics import SegmentMetrics
from execution_runtime.motion_timing import _phase_sample
from execution_runtime.tracker.adapter import TrackerAdapter, TrackerSpec
from execution_runtime.tracker.gmt_runner import RunnerTrackResult


G1_23_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
]

G1_29_JOINT_NAMES = [
    *G1_23_JOINT_NAMES[:19],
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    *G1_23_JOINT_NAMES[19:],
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

_G1_23_TO_29 = np.array([G1_29_JOINT_NAMES.index(name) for name in G1_23_JOINT_NAMES])


def expand_g1_23_to_29(values: np.ndarray, defaults: Optional[np.ndarray] = None) -> np.ndarray:
    source = np.asarray(values, dtype=np.float32)
    if source.shape[-1] != 23:
        raise ValueError(f"expected G1 23-DoF values, got {source.shape}")
    target_shape = (*source.shape[:-1], 29)
    out = np.broadcast_to(
        np.zeros(29, dtype=np.float32) if defaults is None else np.asarray(defaults, dtype=np.float32),
        target_shape,
    ).copy()
    if out.shape[-1] != 29:
        raise ValueError("29-DoF defaults must have shape (29,)")
    out[..., _G1_23_TO_29] = source
    return out


def collapse_g1_29_to_23(values: np.ndarray) -> np.ndarray:
    source = np.asarray(values, dtype=np.float32)
    if source.shape[-1] != 29:
        raise ValueError(f"expected G1 29-DoF values, got {source.shape}")
    return source[..., _G1_23_TO_29].copy()


def _resample(reference: CanonicalReference, target_fps: float) -> CanonicalReference:
    frame_count = int(np.asarray(reference.root_pos).shape[0])
    if frame_count < 2:
        raise ValueError("tracker reference must contain at least two frames")
    if abs(float(reference.fps) - float(target_fps)) <= 1e-6:
        return reference
    duration = (frame_count - 1) / float(reference.fps)
    out_frames = max(2, int(round(duration * target_fps)) + 1)
    sampled, _ = _phase_sample(
        reference.to_reference_frames(),
        out_frames=out_frames,
        speed=(frame_count - 1) / float(out_frames - 1),
        loop=False,
        net_delta_xy=np.zeros(2, dtype=np.float32),
        output_fps=float(target_fps),
    )
    return CanonicalReference.from_reference_frames(sampled)


def reference_to_g1_29(reference: CanonicalReference, target_fps: float) -> Dict[str, np.ndarray]:
    if reference.root_quat_order != "xyzw" or reference.dof_order != "gmt_g1_23":
        raise ValueError(
            "external G1 trackers require canonical xyzw root and gmt_g1_23 joint order"
        )
    sampled = _resample(reference, target_fps)
    root_pos = np.asarray(sampled.root_pos, dtype=np.float32)
    root_xyzw = np.asarray(sampled.root_rot, dtype=np.float32)
    dof_pos = expand_g1_23_to_29(sampled.dof_pos)
    qpos = np.concatenate([root_pos, root_xyzw[:, [3, 0, 1, 2]], dof_pos], axis=1)

    root_vel = np.gradient(root_pos, 1.0 / target_fps, axis=0).astype(np.float32)
    delta = Rotation.from_quat(root_xyzw[1:]) * Rotation.from_quat(root_xyzw[:-1]).inv()
    root_ang_vel = np.zeros_like(root_pos)
    root_ang_vel[:-1] = (delta.as_rotvec() * target_fps).astype(np.float32)
    root_ang_vel[-1] = root_ang_vel[-2]
    dof_vel = np.gradient(dof_pos, 1.0 / target_fps, axis=0).astype(np.float32)
    qvel = np.concatenate([root_vel, root_ang_vel, dof_vel], axis=1)
    return {
        "fps": np.array(float(target_fps), dtype=np.float32),
        "qpos": qpos.astype(np.float32),
        "qvel": qvel.astype(np.float32),
        "joint_names": np.asarray(G1_29_JOINT_NAMES),
    }


def _state_to_npz(state: CanonicalRobotState) -> Dict[str, np.ndarray]:
    return {
        "root_pos": np.asarray(state.root_pos, dtype=np.float32),
        "root_quat": np.asarray(state.root_quat, dtype=np.float32),
        "dof_pos": expand_g1_23_to_29(state.dof_pos),
        "root_lin_vel": np.asarray(state.root_lin_vel, dtype=np.float32),
        "root_ang_vel": np.asarray(state.root_ang_vel, dtype=np.float32),
        "dof_vel": expand_g1_23_to_29(state.dof_vel),
    }


def _state_from_npz(path: Path) -> CanonicalRobotState:
    with np.load(path) as data:
        return CanonicalRobotState(
            root_pos=data["root_pos"].astype(np.float32),
            root_quat=data["root_quat"].astype(np.float32),
            dof_pos=collapse_g1_29_to_23(data["dof_pos"]),
            root_lin_vel=data["root_lin_vel"].astype(np.float32),
            root_ang_vel=data["root_ang_vel"].astype(np.float32),
            dof_vel=collapse_g1_29_to_23(data["dof_vel"]),
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ExternalTrackerAdapter(TrackerAdapter):
    """Thin client for an official tracker worker."""

    def __init__(self, spec: TrackerSpec, repo_root: str | Path) -> None:
        self.spec = spec
        self.repo_root = Path(repo_root).resolve()
        self._process: Optional[subprocess.Popen] = None
        self._messages: queue.Queue = queue.Queue()
        self._temp = tempfile.TemporaryDirectory(prefix=f"humaskill_{spec.name}_")
        self._state: Optional[CanonicalRobotState] = None
        self._initialization: Optional[dict] = None
        self._log_handle = None
        self._closed = False
        self._wsl = None
        if spec.runtime_python.startswith("wsl:"):
            _, distro, python = spec.runtime_python.split(":", 2)
            self._wsl = (distro, python)

    def _resolve(self, value: str) -> Path:
        path = Path(os.path.expandvars(value))
        return path if path.is_absolute() else self.repo_root / path

    def _worker_path(self, path: Path) -> str:
        resolved = path.resolve()
        if self._wsl is None:
            return str(resolved)
        drive = resolved.drive.rstrip(":").lower()
        if not drive:
            raise ValueError(f"{self.spec.name}: cannot map path into WSL: {resolved}")
        return f"/mnt/{drive}/{resolved.as_posix().split(':', 1)[1].lstrip('/')}"

    def _start(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        if self._wsl is None:
            python = self._resolve(self.spec.runtime_python) if self.spec.runtime_python else Path(sys.executable)
            if not python.exists():
                raise FileNotFoundError(f"{self.spec.name}: runtime Python not found: {python}")
            command = [str(python)]
        else:
            distro, python = self._wsl
            command = [
                "wsl.exe", "-d", distro, "--cd", self._worker_path(self.repo_root), "--", python
            ]
        log_path = Path(self._temp.name) / "worker.log"
        log = open(log_path, "w", encoding="utf-8")
        self._log_handle = log
        self._process = subprocess.Popen(
            command + [
                "-m",
                "execution_runtime.tracker.worker",
                "--repo-root",
                self._worker_path(self.repo_root),
                "--profile",
                self._worker_path(Path(self.spec.profile_path)),
            ],
            cwd=str(self.repo_root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            bufsize=1,
        )

        def read_messages() -> None:
            assert self._process is not None and self._process.stdout is not None
            for line in self._process.stdout:
                try:
                    self._messages.put(json.loads(line))
                except json.JSONDecodeError:
                    continue
            self._messages.put({"ok": False, "error": "tracker worker exited"})

        threading.Thread(target=read_messages, daemon=True).start()

    def _rpc(self, command: Dict[str, Any], timeout: float = 600.0) -> Dict[str, Any]:
        self._start()
        assert self._process is not None and self._process.stdin is not None
        self._process.stdin.write(json.dumps(command) + "\n")
        self._process.stdin.flush()
        try:
            response = self._messages.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(f"{self.spec.name}: worker timed out") from exc
        if not response.get("ok"):
            raise RuntimeError(f"{self.spec.name}: {response.get('error', 'worker failed')}")
        return response

    def initialize(self):
        for label, value, expected in (
            ("checkpoint", self.spec.checkpoint, self.spec.checkpoint_sha256),
            ("secondary checkpoint", self.spec.secondary_checkpoint, self.spec.secondary_checkpoint_sha256),
        ):
            if not value:
                continue
            checkpoint = self._resolve(value)
            if not checkpoint.exists():
                raise FileNotFoundError(f"{self.spec.name}: {label} not found: {checkpoint}")
            digest = _sha256(checkpoint)
            if expected and digest != expected:
                raise ValueError(
                    f"{self.spec.name}: {label} SHA256 mismatch "
                    f"(profile={expected}, actual={digest})"
                )
        response = self._rpc({"command": "initialize"})
        self._initialization = response["report"]
        return self._initialization

    def reset(self, state: CanonicalRobotState) -> None:
        self._state = state

    def get_state(self) -> CanonicalRobotState:
        if self._state is None:
            raise RuntimeError(f"{self.spec.name}: no robot state is available")
        return self._state

    def track(self, reference: CanonicalReference, **kwargs: Any):
        if self._initialization is None:
            self.initialize()
        if self._state is None:
            root_xyzw = np.asarray(reference.root_rot[0], dtype=np.float32)
            self._state = CanonicalRobotState(
                root_pos=np.asarray(reference.root_pos[0], dtype=np.float32),
                root_quat=root_xyzw[[3, 0, 1, 2]],
                dof_pos=np.asarray(reference.dof_pos[0], dtype=np.float32),
                root_lin_vel=np.zeros(3, dtype=np.float32),
                root_ang_vel=np.zeros(3, dtype=np.float32),
                dof_vel=np.zeros(23, dtype=np.float32),
            )
        work = Path(self._temp.name)
        reference_path = work / "reference.npz"
        state_path = work / "state.npz"
        output_state_path = work / "state_out.npz"
        trajectory_path = kwargs.get("trajectory_output_path")
        trajectory_arg = None
        if trajectory_path:
            trajectory_arg = self._worker_path(Path(trajectory_path))
        np.savez(reference_path, **reference_to_g1_29(reference, self.spec.reference_frequency_hz or 50.0))
        np.savez(state_path, **_state_to_npz(self._state))
        rpc_command = {
            "command": "track",
            "reference_path": self._worker_path(reference_path),
            "state_path": self._worker_path(state_path),
            "output_state_path": self._worker_path(output_state_path),
        }
        if trajectory_arg:
            rpc_command["trajectory_output_path"] = trajectory_arg
        response = self._rpc(rpc_command)
        self._state = _state_from_npz(output_state_path)
        report = dict(response["report"])
        known = SegmentMetrics.__dataclass_fields__
        metric_values = {
            "maje": 0.0,
            "root_height_error": 0.0,
            "root_pos_error": 0.0,
            "root_rot_error": 0.0,
            "velocity_error": 0.0,
            "accel_error": 0.0,
            "success_margin": 0.0,
            "phase_lag_frame": 0,
            "num_steps": int(report.get("num_frames", 0)),
        }
        metric_values.update(
            {
                key: value
                for key, value in report.get("metrics", {}).items()
                if key in known
            }
        )
        metrics = SegmentMetrics(**metric_values)
        diagnostics = dict(report.get("diagnostics") or {})
        diagnostics["tracker_report"] = report
        return RunnerTrackResult(
            success=bool(report.get("completed")),
            num_frames=int(report.get("num_frames", 0)),
            failed_reason=report.get("failure_reason"),
            metrics=metrics,
            diagnostics=diagnostics,
        )

    def get_runtime_diagnostics(self) -> Dict[str, Any]:
        state = self.get_state()
        return {
            "tracker_id": self.spec.name,
            "root_height": float(state.root_pos[2]),
            "dof_position_norm": float(np.linalg.norm(state.dof_pos)),
        }

    def close(self) -> None:
        if self._closed:
            return
        if self._process is not None and self._process.poll() is None:
            try:
                self._rpc({"command": "shutdown"}, timeout=5.0)
            except Exception:
                self._process.terminate()
            try:
                self._process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=5.0)
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
        self._temp.cleanup()
        self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
