"""State and command bounds shared by policy and writer; no configuration I/O."""
from __future__ import annotations

import math

import numpy as np

from deploy.types import vector


class SafetyFault(RuntimeError):
    pass


class CommandGuard:
    def __init__(self, limits, hardware):
        self.limits = dict(limits)
        required = (
            "max_state_age_s",
            "max_tilt_rad",
            "max_joint_speed_rad_s",
            "max_target_error_rad",
            "max_target_step_rad",
            "max_inference_s",
        )
        for key in required:
            if not math.isfinite(float(limits[key])) or float(limits[key]) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        self.envelope = {}
        for key in ("joint_lower_rad", "joint_upper_rad", "max_torque_nm", "max_kp", "max_kd"):
            if hardware.get(key) is not None:
                self.envelope[key] = vector(hardware[key], 29, key)
        if self.envelope and len(self.envelope) != 5:
            raise ValueError("hardware envelope must be either entirely unset or complete")
        if self.envelope:
            if np.any(self.envelope["joint_lower_rad"] >= self.envelope["joint_upper_rad"]):
                raise ValueError("invalid joint bounds")
            for key in ("max_torque_nm", "max_kp", "max_kd"):
                if np.any(self.envelope[key] <= 0):
                    raise ValueError(f"{key} must be positive")
        self.last_tick = self.last_time = self.mode_machine = None

    def state(self, state, now):
        age = now - state.received_at
        if not math.isfinite(age) or age < 0 or age > self.limits["max_state_age_s"]:
            raise SafetyFault("stale or future-dated sensor state")
        if self.last_tick is not None:
            delta = (state.tick - self.last_tick) % 2**32
            if delta == 0 or delta >= 2**31 or state.received_at <= self.last_time:
                raise SafetyFault("duplicate/out-of-order sensor state")
            if state.received_at - self.last_time > self.limits["max_state_age_s"]:
                raise SafetyFault("sensor stream gap")
            if state.mode_machine != self.mode_machine:
                raise SafetyFault("robot mode changed")
        if state.motor_fault or state.stop_requested:
            raise SafetyFault("motor fault or stop request")
        if any(not np.isfinite(v).all() for v in (state.q, state.dq, state.quat, state.gyro)):
            raise SafetyFault("non-finite sensor values")
        if abs(float(np.linalg.norm(state.quat)) - 1) > 0.05:
            raise SafetyFault("invalid IMU quaternion")
        tilt = math.acos(float(np.clip(1 - 2 * (state.quat[1] ** 2 + state.quat[2] ** 2), -1, 1)))
        if tilt > self.limits["max_tilt_rad"]:
            raise SafetyFault("body tilt limit")
        if np.max(np.abs(state.dq)) > self.limits["max_joint_speed_rad_s"]:
            raise SafetyFault("joint speed limit")
        if self.envelope and (
            np.any(state.q < self.envelope["joint_lower_rad"])
            or np.any(state.q > self.envelope["joint_upper_rad"])
        ):
            raise SafetyFault("measured joint limit")
        self.last_tick, self.last_time = state.tick, state.received_at
        self.mode_machine = state.mode_machine

    def command(self, command, state, previous):
        for name in ("q", "kp", "kd"):
            if not np.isfinite(getattr(command, name)).all():
                raise SafetyFault("non-finite command")
        if np.any(command.kp < 0) or np.any(command.kd < 0):
            raise SafetyFault("negative command gain")
        if np.max(np.abs(command.q - state.q)) > self.limits["max_target_error_rad"]:
            raise SafetyFault("target too far from measured joint position")
        if np.max(np.abs(command.q - previous.q)) > self.limits["max_target_step_rad"]:
            raise SafetyFault("target discontinuity")
        if self.envelope:
            env = self.envelope
            if np.any(command.q < env["joint_lower_rad"]) or np.any(
                command.q > env["joint_upper_rad"]
            ):
                raise SafetyFault("command joint limit")
            if np.any(command.kp > env["max_kp"]) or np.any(command.kd > env["max_kd"]):
                raise SafetyFault("command gain limit")
            estimated_tau = command.kp * (command.q - state.q) - command.kd * state.dq
            if np.any(np.abs(estimated_tau) > env["max_torque_nm"]):
                raise SafetyFault("estimated PD torque limit")
