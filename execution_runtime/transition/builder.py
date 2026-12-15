from dataclasses import replace

import numpy as np

from execution_runtime.gmt_motion_adapter import get_kinematic_frame
from execution_runtime.reference_ops import (
    _derive_frame_velocity,
    _yaw_from_xyzw,
    compute_transition_metrics,
    concat_reference_frames,
    hermite_interpolate_reference_frames,
    interpolate_reference_frames,
    quintic_interpolate_reference_frames,
    reanchor_reference_frames,
    reanchor_kinematic_frame,
    slice_motion_to_reference_frames,
)
from execution_runtime.robot_state import KinematicFrame, ReferenceSegment, RobotState


def _derive_angular_velocity_at_frame(motion, frame_idx: int):
    fps = float(motion.fps)
    n = motion.num_frames
    if frame_idx <= 0:
        q0 = motion.root_rot[0]
        q1 = motion.root_rot[min(1, n - 1)]
    elif frame_idx >= n - 1:
        q0 = motion.root_rot[-2]
        q1 = motion.root_rot[-1]
    else:
        q0 = motion.root_rot[frame_idx - 1]
        q1 = motion.root_rot[frame_idx + 1]
        fps = fps / 2.0
    # Rotation from q0 to q1: dq = q1 * q0_conj
    q0_conj = np.array([-q0[0], -q0[1], -q0[2], q0[3]], dtype=np.float32)
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q0_conj
    dq = np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float32)
    dq = dq / max(float(np.linalg.norm(dq)), 1e-9)
    w_comp = float(np.clip(dq[3], -1.0, 1.0))
    sin_theta = float(np.sqrt(max(0.0, 1.0 - w_comp ** 2)))
    angle = 2.0 * float(np.arccos(abs(w_comp)))
    if sin_theta > 1e-5:
        axis = dq[:3] / sin_theta
    else:
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    ang_vel = axis * (angle * fps)
    return ang_vel.astype(np.float32), None


def _derive_frame_acceleration(motion, frame_idx: int):
    fps2 = float(motion.fps) ** 2
    count = int(motion.num_frames)
    if count < 3:
        return (
            np.zeros(3, dtype=np.float32),
            np.zeros(motion.dof_pos.shape[1], dtype=np.float32),
        )
    center = min(max(int(frame_idx), 1), count - 2)
    root_acc = fps2 * (
        motion.root_pos[center + 1]
        - 2.0 * motion.root_pos[center]
        + motion.root_pos[center - 1]
    )
    dof_acc = fps2 * (
        motion.dof_pos[center + 1]
        - 2.0 * motion.dof_pos[center]
        + motion.dof_pos[center - 1]
    )
    return root_acc.astype(np.float32), dof_acc.astype(np.float32)


def _wxyz_from_xyzw(q):
    q = np.asarray(q, dtype=np.float32)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float32)


def _rotate_root_velocity_xy(velocity, yaw_delta):
    out = np.asarray(velocity, dtype=np.float32).copy()
    c = np.cos(yaw_delta)
    s = np.sin(yaw_delta)
    x, y = float(out[0]), float(out[1])
    out[0] = c * x - s * y
    out[1] = s * x + c * y
    return out


def _zero_velocity_state_from_kinematic_frame(frame: KinematicFrame) -> RobotState:
    return RobotState(
        root_pos=np.asarray(frame.root_pos, dtype=np.float32),
        root_quat=_wxyz_from_xyzw(frame.root_quat),
        dof_pos=np.asarray(frame.dof_pos, dtype=np.float32),
        root_lin_vel=np.zeros(3, dtype=np.float32),
        root_ang_vel=np.zeros(3, dtype=np.float32),
        dof_vel=np.zeros_like(np.asarray(frame.dof_pos, dtype=np.float32)),
    )


class TransitionBuilder:
    def __init__(self, motion_source, motion_adapter, reference_fps: float = 30.0):
        self.motion_source = motion_source
        self.motion_adapter = motion_adapter
        self.reference_fps = float(reference_fps)

    def build_transition(
        self, transition_spec, current_state, next_skill_spec, target_frame_idx=None
    ) -> ReferenceSegment:
        if transition_spec.mode == "interpolation":
            return self.build_interpolation_transition(
                transition_spec, current_state, next_skill_spec, target_frame_idx=target_frame_idx
            )
        raise ValueError(f"Unsupported transition mode: {transition_spec.mode}")

    def build_interpolation_transition(
        self, spec, current_state, next_skill_spec, target_frame_idx=None
    ) -> ReferenceSegment:
        next_motion = self.motion_adapter.load_for_skill(next_skill_spec.name)
        selected = getattr(spec, "selected_entry_motion_frame", None)
        target_frame_idx = int(
            selected
            if selected is not None
            else next_skill_spec.default_start_frame if target_frame_idx is None else target_frame_idx
        )
        target_frame = get_kinematic_frame(next_motion, target_frame_idx)
        target_velocities = self._stored_velocity(next_skill_spec.name, target_frame_idx)
        num_frames = spec.num_frames or 20
        frames = self._build_interp_frames(
            spec, current_state, target_frame, next_motion, target_frame_idx, num_frames, self.reference_fps,
            target_velocities=target_velocities,
        )
        next_skill_frames = self._preview_skill_frames(next_motion, target_frame_idx)
        trans_metrics = compute_transition_metrics(frames, next_skill_frames, spec.interpolation_mode)
        return ReferenceSegment(
            segment_id=f"transition_{spec.from_skill}_to_{spec.to_skill}",
            segment_type="transition",
            skill_name=None,
            reference_frames=frames,
            transition_type="interpolation",
            from_skill=spec.from_skill,
            to_skill=spec.to_skill,
            reason=spec.reason,
            metadata={"num_frames": num_frames, "transition_metrics": trans_metrics,
                      "start_state_source": "current_runtime_robot_state",
                      "start_root_pos": np.asarray(current_state.root_pos).tolist(),
                      "start_root_quat_wxyz": np.asarray(current_state.root_quat).tolist(),
                      "start_dof_pos": np.asarray(current_state.dof_pos).tolist(),
                      "start_dof_vel": np.asarray(current_state.dof_vel).tolist(),
                      "start_root_lin_vel": np.asarray(current_state.root_lin_vel).tolist(),
                      "start_root_ang_vel": np.asarray(current_state.root_ang_vel).tolist(),
                      "first_reference_dof_error_rad": float(np.max(np.abs(
                          frames.dof_pos[0]-np.asarray(current_state.dof_pos))))},
        )

    def build_bridge_body(self, spec, current_state) -> ReferenceSegment:
        if not spec.bridge_skill:
            raise ValueError("bridge transition requires bridge_skill")

        bridge_skill_spec = self._get_skill_spec(spec.bridge_skill)
        bridge_motion = self.motion_adapter.load_for_skill(bridge_skill_spec.name)
        bridge_start = int(bridge_skill_spec.default_start_frame)
        bridge_end = bridge_skill_spec.default_end_frame or bridge_motion.num_frames
        bridge_entry = get_kinematic_frame(bridge_motion, bridge_start)
        anchored_bridge_entry = reanchor_kinematic_frame(bridge_entry, current_state)
        bridge_anchor_state = _zero_velocity_state_from_kinematic_frame(anchored_bridge_entry)
        bridge_frames = reanchor_reference_frames(
            slice_motion_to_reference_frames(bridge_motion, bridge_start, bridge_end),
            bridge_anchor_state,
            {"root_reference_mode": "absolute_root", "reanchor_yaw_only": True},
        )

        pre_frames = spec.pre_bridge_interp_frames or 0
        parts = []
        if pre_frames > 0:
            parts.append(
                self._build_interp_frames(
                    spec, current_state, bridge_entry, bridge_motion, bridge_start,
                    pre_frames, self.reference_fps,
                    target_velocities=self._stored_velocity(bridge_skill_spec.name, bridge_start),
                )
            )
        parts.append(bridge_frames)
        frames = concat_reference_frames(parts)

        return ReferenceSegment(
            segment_id=f"transition_{spec.from_skill}_to_{spec.to_skill}_body",
            segment_type="transition",
            skill_name=None,
            reference_frames=frames,
            source_motion_path=f"skill:{bridge_skill_spec.library_entry}",
            start_frame=bridge_start,
            end_frame=bridge_end,
            transition_type="bridge_body",
            from_skill=spec.from_skill,
            to_skill=spec.to_skill,
            reason=spec.reason,
            metadata={
                "bridge_skill": spec.bridge_skill,
                "pre_bridge_interp_frames": pre_frames,
                "bridge_reanchored_to_pre_target": True,
            },
        )

    def build_bridge_post(self, spec, bridge_exit_state, next_skill_spec, target_frame_idx=None):
        post_frames = spec.post_bridge_interp_frames or 0
        if post_frames <= 0:
            return None

        bridge_skill_spec = self._get_skill_spec(spec.bridge_skill)
        bridge_motion = self.motion_adapter.load_for_skill(bridge_skill_spec.name)
        next_motion = self.motion_adapter.load_for_skill(next_skill_spec.name)
        selected = getattr(spec, "selected_entry_motion_frame", None)
        next_entry_idx = int(
            selected
            if selected is not None
            else next_skill_spec.default_start_frame if target_frame_idx is None else target_frame_idx
        )
        target_entry = get_kinematic_frame(next_motion, next_entry_idx)

        post_spec = spec
        if (
            spec.interpolation_mode == "linear"
            and hasattr(bridge_exit_state, "root_lin_vel")
            and hasattr(bridge_exit_state, "dof_vel")
            and hasattr(bridge_exit_state, "root_ang_vel")
        ):
            post_spec = replace(spec, interpolation_mode="hermite", hermite_tension=1.0)

        frames = self._build_interp_frames(
            post_spec, bridge_exit_state, target_entry, next_motion, next_entry_idx,
            post_frames, self.reference_fps,
            target_velocities=self._stored_velocity(next_skill_spec.name, next_entry_idx),
        )
        next_skill_frames = self._preview_skill_frames(next_motion, next_entry_idx)
        trans_metrics = compute_transition_metrics(frames, next_skill_frames, post_spec.interpolation_mode)

        return ReferenceSegment(
            segment_id=f"transition_{spec.from_skill}_to_{spec.to_skill}_post",
            segment_type="transition",
            skill_name=None,
            reference_frames=frames,
            transition_type="bridge_post",
            from_skill=spec.from_skill,
            to_skill=spec.to_skill,
            reason=spec.reason,
            metadata={
                "post_bridge_interp_frames": post_frames,
                "post_start": "real_robot_state",
                "post_interpolation_mode": post_spec.interpolation_mode,
                "post_hermite_tension": post_spec.hermite_tension,
                "transition_metrics": trans_metrics,
            },
        )

    def _build_interp_frames(
        self,
        spec,
        current_state,
        target_kinematic_frame,
        target_motion,
        target_frame_idx,
        num_frames,
        fps,
        *,
        target_velocities=None,
    ):
        raw_target_frame = target_kinematic_frame
        target_kinematic_frame = reanchor_kinematic_frame(target_kinematic_frame, current_state)
        if spec.interpolation_mode in {"hermite", "quintic"}:
            start_lin_vel = getattr(current_state, "root_lin_vel", np.zeros(3, dtype=np.float32))
            start_dof_vel = getattr(current_state, "dof_vel", np.zeros(target_motion.dof_pos.shape[1], dtype=np.float32))
            start_ang_vel = getattr(current_state, "root_ang_vel", None)
            if target_velocities is None:
                target_lin_vel, target_dof_vel = _derive_frame_velocity(target_motion, target_frame_idx)
                target_ang_vel, _ = _derive_angular_velocity_at_frame(target_motion, target_frame_idx)
            else:
                target_lin_vel, target_ang_vel, target_dof_vel = target_velocities
            yaw_delta = _yaw_from_xyzw(target_kinematic_frame.root_quat) - _yaw_from_xyzw(raw_target_frame.root_quat)
            target_lin_vel = _rotate_root_velocity_xy(target_lin_vel, yaw_delta)
            target_ang_vel = _rotate_root_velocity_xy(target_ang_vel, yaw_delta)
            if spec.interpolation_mode == "quintic":
                if (spec.route or {}).get("zero_endpoint_acceleration", False):
                    target_lin_acc = np.zeros_like(target_lin_vel)
                    target_dof_acc = np.zeros_like(target_dof_vel)
                else:
                    target_lin_acc, target_dof_acc = _derive_frame_acceleration(
                        target_motion, target_frame_idx
                    )
                    target_lin_acc = _rotate_root_velocity_xy(target_lin_acc, yaw_delta)
                return quintic_interpolate_reference_frames(
                    start=current_state,
                    start_lin_vel=start_lin_vel,
                    start_dof_vel=start_dof_vel,
                    target_frame=target_kinematic_frame,
                    target_lin_vel=target_lin_vel,
                    target_dof_vel=target_dof_vel,
                    num_frames=num_frames,
                    fps=fps,
                    start_lin_acc=np.zeros_like(start_lin_vel),
                    start_dof_acc=np.zeros_like(start_dof_vel),
                    target_lin_acc=target_lin_acc,
                    target_dof_acc=target_dof_acc,
                    start_ang_vel=start_ang_vel,
                    target_ang_vel=target_ang_vel,
                )
            return hermite_interpolate_reference_frames(
                start=current_state,
                start_lin_vel=start_lin_vel,
                start_dof_vel=start_dof_vel,
                target_frame=target_kinematic_frame,
                target_lin_vel=target_lin_vel,
                target_dof_vel=target_dof_vel,
                num_frames=num_frames,
                fps=fps,
                tension=spec.hermite_tension,
                start_ang_vel=start_ang_vel,
                target_ang_vel=target_ang_vel,
            )
        return interpolate_reference_frames(
            current_state, target_kinematic_frame, num_frames=num_frames, fps=fps
        )

    def _stored_velocity(self, skill_name: str, frame_idx: int):
        if not hasattr(self.motion_adapter, "load_skill"):
            return None
        skill = self.motion_adapter.load_skill(skill_name)
        qvel = np.asarray(skill.qvel[frame_idx], dtype=np.float32)
        features = skill.features or {}
        root_lin = np.asarray(
            features.get("root_linear_velocity_world", skill.qvel[:, :3])[frame_idx],
            dtype=np.float32,
        )
        root_ang = np.asarray(
            features.get("root_angular_velocity", skill.qvel[:, 3:6])[frame_idx],
            dtype=np.float32,
        )
        return root_lin, root_ang, qvel[6:]

    def _preview_skill_frames(self, motion, start_idx: int):
        end_idx = min(start_idx + 5, motion.num_frames)
        return slice_motion_to_reference_frames(motion, start_idx, end_idx)

    def _get_skill_spec(self, skill_name):
        if hasattr(self.motion_source, "get"):
            return self.motion_source.get(skill_name)
        raise KeyError(f"Unknown transition skill: {skill_name}")
