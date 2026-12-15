"""Finite prepared references; no robot reset, MuJoCo step or online planner."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from deploy.joints import G1_29, GMT_INDICES, expand_gmt, reorder


@dataclass
class PreparedReference:
    root_pos: np.ndarray
    root_quat_wxyz: np.ndarray
    joint_pos: np.ndarray
    end_behavior: str = "hold"
    fps: float = 50.0
    joint_vel: np.ndarray | None = None

    def __post_init__(self):
        self.root_pos = np.asarray(self.root_pos, np.float32).copy()
        self.root_quat_wxyz = np.asarray(self.root_quat_wxyz, np.float32).copy()
        self.joint_pos = np.asarray(self.joint_pos, np.float32).copy()
        n = len(self.root_pos)
        for value, width in ((self.root_pos, 3), (self.root_quat_wxyz, 4), (self.joint_pos, 29)):
            if value.shape != (n, width) or n < 2 or not np.isfinite(value).all():
                raise ValueError("reference must contain >=2 finite, aligned frames")
        if self.fps != 50.0 or self.end_behavior not in {"hold", "wrap"}:
            raise ValueError("reference must explicitly select hold/wrap at 50 Hz")
        norms = np.linalg.norm(self.root_quat_wxyz, axis=1, keepdims=True)
        if np.any(np.abs(norms - 1) > 0.05):
            raise ValueError("invalid reference quaternions")
        self.root_quat_wxyz /= norms
        if self.joint_vel is None:
            self.joint_vel = np.gradient(self.joint_pos, 1 / self.fps, axis=0).astype(np.float32)
        else:
            self.joint_vel = np.asarray(self.joint_vel, np.float32).copy()
        if self.joint_vel.shape != (n, 29) or not np.isfinite(self.joint_vel).all():
            raise ValueError("invalid reference joint velocities")
        self._gmt_sampler = None

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            names = tuple(data["joint_names"].tolist())
            joints = reorder(data["joint_pos"], names, G1_29)
            return cls(
                data["root_pos"],
                data["root_quat_wxyz"],
                joints,
                str(data["end_behavior"].item()),
                float(data["fps"]),
                reorder(data["joint_vel"], names, G1_29) if "joint_vel" in data else None,
            )

    @classmethod
    def from_canonical(cls, reference, *, wrist_defaults_29=None, end_behavior):
        """Bridge from CHOREO CanonicalReference after upstream resampling.

        Caller must supply explicit wrist references and finish all transition
        planning first. A prepared reference must already be at 50 Hz.
        """
        if reference.root_quat_order != "xyzw" or reference.dof_order not in {"gmt_g1_23", "g1_29"}:
            raise ValueError("expected CHOREO xyzw/G1 reference with declared joint order")
        if reference.units != "meters_radians":
            raise ValueError("reference units mismatch")
        return cls(
            reference.root_pos,
            np.asarray(reference.root_rot)[:, [3, 0, 1, 2]],
            (reorder(reference.dof_pos, G1_29, G1_29) if reference.dof_order == "g1_29"
             else expand_gmt(reference.dof_pos, wrist_defaults_29)),
            end_behavior,
            float(reference.fps),
        )

    def save(self, path):
        # Exclusive create: never replace a prepared reference accidentally.
        with open(path, "xb") as stream:
            np.savez_compressed(
                stream,
                root_pos=self.root_pos,
                root_quat_wxyz=self.root_quat_wxyz,
                joint_pos=self.joint_pos,
                joint_vel=self.joint_vel,
                joint_names=np.array(G1_29),
                end_behavior=self.end_behavior,
                fps=self.fps,
            )

    def future(self, values, index, count, stride):
        indices = index + np.arange(count) * stride
        if self.end_behavior == "wrap":
            indices %= len(values) - 1  # consistent with GMT's (N-1)/fps period
        else:
            indices = np.minimum(indices, len(values) - 1)
        return values[indices]

    def gmt_mimic(self, index):
        # Reuse the existing velocity smoothing / quaternion / future sampler.
        # Importing these helpers does NOT create a MuJoCo model or runner.
        from execution_runtime.robot_state import ReferenceFrames
        from execution_runtime.tracker.gmt_runner import (
            _ReferenceSampler,
            _quat_xyzw_to_euler_batch,
            _quat_rotate_inverse_xyzw,
        )

        if self._gmt_sampler is None:
            self._gmt_sampler = _ReferenceSampler(
                ReferenceFrames(
                    self.fps,
                    self.root_pos,
                    self.root_quat_wxyz[:, [1, 2, 3, 0]],
                    self.joint_pos[:, GMT_INDICES],
                )
            )
        steps = np.array([1, 5, *range(10, 100, 5)], dtype=np.float32)
        # Preserve the original float32 multiply/add order: tiny phase rounding
        # differences otherwise select a neighbouring velocity frame.
        times = steps * (1.0 / self.fps) + index * (1.0 / self.fps)
        rp, rq, rv, rw, q, _ = self._gmt_sampler.sample(times, wrap=self.end_behavior == "wrap")
        roll, pitch, _ = _quat_xyzw_to_euler_batch(rq)
        return np.concatenate(
            (
                rp[:, 2:3],
                roll[:, None],
                pitch[:, None],
                _quat_rotate_inverse_xyzw(rq, rv),
                _quat_rotate_inverse_xyzw(rq, rw)[:, 2:3],
                q,
            ),
            axis=1,
        ).reshape(-1)
