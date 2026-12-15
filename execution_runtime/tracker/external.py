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

from execution_runtime.canonical import CanonicalAction, CanonicalReference, CanonicalRobotState
from execution_runtime.metrics import SegmentMetrics
from execution_runtime.motion_timing import _phase_sample
from execution_runtime.tracker.adapter import TrackerAdapter, TrackerSpec


from execution_runtime.g1_joints import (
    G1_23_JOINT_NAMES, G1_29_JOINT_NAMES, GMT_INDICES as _G1_23_TO_29,
    convert_g1_joints, joint_order_for_width,
)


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
    if reference.root_quat_order != "xyzw" or reference.dof_order not in {"gmt_g1_23", "g1_29"}:
        raise ValueError(
            "external G1 trackers require xyzw root and a declared G1 joint order"
        )
    sampled = _resample(reference, target_fps)
    root_pos = np.asarray(sampled.root_pos, dtype=np.float32)
    root_xyzw = np.asarray(sampled.root_rot, dtype=np.float32)
    dof_pos = convert_g1_joints(sampled.dof_pos, sampled.dof_order, "g1_29")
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
        "dof_pos": convert_g1_joints(state.dof_pos, state.dof_order, "g1_29"),
        "root_lin_vel": np.asarray(state.root_lin_vel, dtype=np.float32),
        "root_ang_vel": np.asarray(state.root_ang_vel, dtype=np.float32),
        "dof_vel": convert_g1_joints(state.dof_vel, state.dof_order, "g1_29"),
    }


def _state_from_npz(path: Path, joint_order: str = "gmt_g1_23") -> CanonicalRobotState:
    with np.load(path) as data:
        return CanonicalRobotState(
            root_pos=data["root_pos"].astype(np.float32),
            root_quat=data["root_quat"].astype(np.float32),
            dof_pos=convert_g1_joints(data["dof_pos"], "g1_29", joint_order),
            root_lin_vel=data["root_lin_vel"].astype(np.float32),
            root_ang_vel=data["root_ang_vel"].astype(np.float32),
            dof_vel=convert_g1_joints(data["dof_vel"], "g1_29", joint_order),
        )


def _initial_state_from_worker(payload: Dict[str, Any], spec: TrackerSpec, joint_order: str = "gmt_g1_23") -> CanonicalRobotState:
    if (
        not isinstance(payload, dict)
        or spec.robot != "g1"
        or payload.get("robot") != "g1"
        or payload.get("joint_names") != G1_29_JOINT_NAMES
        or len(spec.native_joint_names) != 29
        or set(spec.native_joint_names) != set(G1_29_JOINT_NAMES)
        or payload.get("root_quat_order") != "wxyz"
        or payload.get("root_position_convention") != "world"
    ):
        raise ValueError(f"{spec.name}: invalid worker initial-state G1 joint/root contract")
    values = {}
    for name, size in (
        ("root_pos", 3), ("root_quat", 4), ("dof_pos", 29),
        ("root_lin_vel", 3), ("root_ang_vel", 3), ("dof_vel", 29),
    ):
        array = np.asarray(payload.get(name), dtype=np.float32)
        if array.shape != (size,) or not np.all(np.isfinite(array)):
            raise ValueError(f"{spec.name}: invalid worker initial-state {name}")
        values[name] = array
    if not np.isclose(np.linalg.norm(values["root_quat"]), 1.0, atol=1e-4):
        raise ValueError(f"{spec.name}: invalid worker initial-state root quaternion")
    values["dof_pos"] = convert_g1_joints(values["dof_pos"], "g1_29", joint_order)
    values["dof_vel"] = convert_g1_joints(values["dof_vel"], "g1_29", joint_order)
    return CanonicalRobotState(**values)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ExternalTrackerAdapter(TrackerAdapter):
    """Thin client for an official tracker worker."""

    def __init__(
        self, spec: TrackerSpec, repo_root: str | Path,
        *, worker_log_root: str | Path | None = None,
    ) -> None:
        self.spec = spec
        self.canonical_dof_order = "gmt_g1_23"
        self.repo_root = Path(repo_root).resolve()
        self._process: Optional[subprocess.Popen] = None
        self._messages: queue.Queue = queue.Queue()
        self._temp = tempfile.TemporaryDirectory(prefix=f"humaskill_{spec.name}_")
        self._state: Optional[CanonicalRobotState] = None
        self._last_action: Optional[CanonicalAction] = None
        self._initialization: Optional[dict] = None
        self._log_handle = None
        self._worker_log_root = (
            self._resolve(str(worker_log_root)).resolve() if worker_log_root is not None else None
        )
        self._worker_log_path: Optional[Path] = None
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
        if self._log_handle is not None:
            self._log_handle.close()
        if self._worker_log_root is None:
            log_path = Path(self._temp.name) / "worker.log"
            log = open(log_path, "w", encoding="utf-8")
        else:
            self._worker_log_root.mkdir(parents=True, exist_ok=True)
            log = tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", prefix=f"{self.spec.name}_", suffix=".log",
                dir=self._worker_log_root, delete=False,
            )
            log_path = Path(log.name)
        self._worker_log_path = log_path
        self._log_handle = log
        worker_env = None
        if self.spec.adapter_type in {"mimiclite", "humanoid_gpt", "protomotions_gtp"}:
            # All native artifacts are resolved locally before starting a policy.
            worker_env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
            worker_env["HF_HUB_CACHE"] = str(self.repo_root / "external/mimiclite/hf_cache")
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                worker_env[key] = str(min(4, max(1, int(worker_env.get(key, "4")))))
        source_root = os.environ.get("CHOREO_TRACKER_SOURCE_ROOT")
        if source_root:
            snapshot = Path(source_root).resolve()
            if not (snapshot/"execution_runtime/tracker/worker.py").is_file():
                raise FileNotFoundError(f"frozen Tracker worker source missing: {snapshot}")
            launcher = ["-c", "import sys,runpy; sys.path.insert(0,sys.argv.pop(1)); "
                        "runpy.run_module('execution_runtime.tracker.worker',run_name='__main__')",
                        self._worker_path(snapshot)]
        else:
            launcher = ["-m", "execution_runtime.tracker.worker"]
        self._process = subprocess.Popen(
            command + launcher + [
                "--repo-root",
                self._worker_path(self.repo_root),
                "--profile",
                self._worker_path(Path(self.spec.profile_path)),
            ],
            cwd=str(self.repo_root),
            env=worker_env,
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
        initial_state = _initial_state_from_worker(response.get("initial_state") or {}, self.spec, self.canonical_dof_order)
        if self._state is None:
            self._state = initial_state
        self._initialization = response["report"]
        if self._worker_log_root is not None and self._worker_log_path is not None:
            self._initialization = {
                **self._initialization, "worker_log_path": str(self._worker_log_path),
            }
        return self._initialization

    def reset(self, state: CanonicalRobotState) -> None:
        self._state = state

    def get_state(self) -> CanonicalRobotState:
        if self._state is None:
            raise RuntimeError(f"{self.spec.name}: no robot state is available")
        return self._state

    def apply_perturbation(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Apply a declared simulation velocity impulse to the next native state."""
        from dataclasses import replace
        if spec.get("kind") != "velocity":
            raise ValueError("external G1 adapters support velocity perturbations only")
        direction = np.asarray(spec.get("direction", [1., 0., 0.]), dtype=np.float64)
        magnitude = float(spec.get("magnitude", 0.))
        if (direction.shape != (3,) or not np.all(np.isfinite(direction))
                or np.linalg.norm(direction) < 1e-8 or not np.isfinite(magnitude) or magnitude < 0):
            raise ValueError("velocity perturbation requires a finite direction and nonnegative magnitude")
        direction /= np.linalg.norm(direction)
        state = self.get_state()
        self._state = replace(state, root_lin_vel=np.asarray(state.root_lin_vel).copy()+magnitude*direction)
        return dict(kind="velocity", magnitude=magnitude, direction=direction.tolist(),
                    root_lin_vel=self._state.root_lin_vel.tolist())

    def get_canonical_action(self) -> Optional[CanonicalAction]:
        return self._last_action

    @staticmethod
    def _canonical_action(report: Dict[str, Any], joint_order: str = "gmt_g1_23") -> Optional[CanonicalAction]:
        values = report.get("canonical_action")
        if values is None:
            return None
        native = np.asarray(values, dtype=np.float32)
        if native.shape != (29,) or not np.all(np.isfinite(native)):
            raise ValueError(f"invalid worker canonical_action shape: {native.shape}")
        return CanonicalAction(
            "joint_position_target", convert_g1_joints(native, "g1_29", joint_order),
            joint_order=joint_order
        )

    def prewarm(
        self,
        state: CanonicalRobotState,
        reference: CanonicalReference,
        *,
        future_reference: Optional[CanonicalReference] = None,
        steps: int = 3,
    ) -> Dict[str, Any]:
        """Run a short isolated rollout; never commit its simulated state."""
        self.canonical_dof_order = reference.dof_order
        if self._initialization is None:
            self.initialize()
        steps = max(0, int(steps))
        if steps == 0:
            return {
                "supported": True,
                "steps": 0,
                "physics_steps": 0,
                "padding": "none",
            }
        frame_count = int(np.asarray(reference.root_pos).shape[0])
        indices = np.minimum(np.arange(max(2, steps + 1)), max(0, frame_count - 1))
        preview = CanonicalReference(
            fps=float(reference.fps),
            root_pos=np.asarray(reference.root_pos, dtype=np.float32)[indices],
            root_rot=np.asarray(reference.root_rot, dtype=np.float32)[indices],
            dof_pos=np.asarray(reference.dof_pos, dtype=np.float32)[indices],
            root_quat_order=reference.root_quat_order,
            dof_order=reference.dof_order,
            units=reference.units,
        )
        work = Path(self._temp.name)
        reference_path = work / "prewarm_reference.npz"
        state_path = work / "prewarm_state.npz"
        output_state_path = work / "prewarm_state_out.npz"
        np.savez(
            reference_path,
            **reference_to_g1_29(
                preview, self.spec.reference_frequency_hz or 50.0
            ),
        )
        np.savez(state_path, **_state_to_npz(state))
        response = self._rpc(
            {
                "command": "track",
                "reference_path": self._worker_path(reference_path),
                "state_path": self._worker_path(state_path),
                "output_state_path": self._worker_path(output_state_path),
            }
        )
        report = dict(response.get("report") or {})
        canonical_action = self._canonical_action(report, self.canonical_dof_order)
        return {
            "supported": True,
            "steps": min(steps, int(report.get("num_frames", steps) or steps)),
            "physics_steps": int(report.get("num_frames", 0) or 0),
            "padding": report.get(
                "observation_history_padding",
                "adapter_native_reset_from_real_state",
            ),
            "isolated_rollout": True,
            "completed": bool(report.get("completed", False)),
            "failure_reason": report.get("failure_reason"),
            "canonical_action": canonical_action,
        }

    def track(self, reference: CanonicalReference, **kwargs: Any):
        self.canonical_dof_order = reference.dof_order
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
                dof_vel=np.zeros_like(reference.dof_pos[0], dtype=np.float32),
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
        warm_start = dict(kwargs.get("handoff_warm_start") or {})
        if bool(warm_start.get("enabled", False)):
            previous_warm_target = np.asarray(
                warm_start.get("previous_target"), dtype=np.float32
            )
            if previous_warm_target.shape not in {(23,), (29,)} or not np.all(
                np.isfinite(previous_warm_target)
            ):
                raise ValueError(
                    f"{self.spec.name}: warm-start requires a finite G1 joint target"
                )
            rpc_command["warm_start"] = {
                "enabled": True,
                "mode": "canonical_action_seed",
                "history_steps": max(
                    0, int(warm_start.get("history_steps", 0) or 0)
                ),
                "previous_target": convert_g1_joints(previous_warm_target, joint_order_for_width(previous_warm_target.size), "g1_29").tolist(),
            }
        previous_target = kwargs.get("handoff_previous_target")
        ramp_steps = max(0, int(kwargs.get("handoff_ramp_steps", 0) or 0))
        if previous_target is not None and ramp_steps > 0:
            if self.spec.adapter_type not in {"opentrack", "twist2", "sonic", "mimiclite", "humanoid_gpt", "protomotions_gtp"}:
                raise ValueError(
                    f"{self.spec.name}: canonical handoff ramp is not implemented"
                )
            native_previous = convert_g1_joints(
                previous_target, joint_order_for_width(np.asarray(previous_target).size), "g1_29"
            )
            rpc_command["handoff"] = {
                "previous_target": native_previous.tolist(),
                "ramp_steps": ramp_steps,
                "ramp_schedule": str(
                    kwargs.get("handoff_ramp_schedule", "smoothstep")
                ),
            }
        if trajectory_arg:
            rpc_command["trajectory_output_path"] = trajectory_arg
        if kwargs.get("evaluation_fall_config") is not None:
            rpc_command["evaluation_fall_config"] = dict(kwargs["evaluation_fall_config"])
        perturbation_schedule = kwargs.get("perturbation_schedule")
        if perturbation_schedule:
            rpc_command["perturbation_schedule"] = dict(perturbation_schedule)
        response = self._rpc(rpc_command)
        self._state = _state_from_npz(output_state_path, self.canonical_dof_order)
        report = dict(response["report"])
        if perturbation_schedule and not report.get("perturbation_supported"):
            raise RuntimeError(
                f"{self.spec.name}: tracker worker does not support the "
                "mid-segment perturbation schedule"
            )
        self._last_action = self._canonical_action(report, self.canonical_dof_order)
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
        if perturbation_schedule:
            diagnostics["perturbation_event"] = report.get("perturbation_event")
        from execution_runtime.tracker.gmt_runner import RunnerTrackResult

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
