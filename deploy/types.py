from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def vector(value, size, name):
    result = np.asarray(value, dtype=np.float32).copy()
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite ({size},) vector")
    return result


@dataclass
class SensorState:
    """SDK joint order, rad/rad/s; IMU wxyz and BODY-frame angular velocity.

    received_at is the receiver's monotonic clock, not wall/robot time.
    World root position/velocity are deliberately absent: LowState is not an
    odometry provider. Adaptive entry matching needs a separate estimator.
    """

    received_at: float
    tick: int
    q: np.ndarray
    dq: np.ndarray
    quat: np.ndarray
    gyro: np.ndarray
    mode_machine: int = 0
    motor_fault: bool = False
    stop_requested: bool = False

    def __post_init__(self):
        self.received_at = float(self.received_at)
        if not math.isfinite(self.received_at):
            raise ValueError("invalid receive timestamp")
        if not isinstance(self.tick, int) or not 0 <= self.tick < 2**32:
            raise ValueError("tick must be a uint32")
        if not isinstance(self.mode_machine, int) or not 0 <= self.mode_machine <= 255:
            raise ValueError("invalid mode_machine")
        self.q = vector(self.q, 29, "q")
        self.dq = vector(self.dq, 29, "dq")
        self.quat = vector(self.quat, 4, "quat")
        self.gyro = vector(self.gyro, 3, "gyro")
        norm = float(np.linalg.norm(self.quat))
        if abs(norm - 1) > 0.05:
            raise ValueError("IMU quaternion is not normalized")
        self.quat /= norm

    @classmethod
    def from_record(cls, record):
        """Decode a state snapshot while ignoring additional transport diagnostics."""
        if not isinstance(record, dict):
            raise ValueError("sensor record must be a mapping")
        return cls(
            **{key: value for key, value in record.items() if key in cls.__dataclass_fields__}
        )

    def to_dict(self):
        return {
            name: value.tolist() if isinstance(value, np.ndarray) else value
            for name, value in vars(self).items()
        }


@dataclass
class JointCommand:
    """Candidate serial-PR command in SDK order, before hardware validation."""

    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray

    def __post_init__(self):
        self.q = vector(self.q, 29, "command.q")
        self.kp = vector(self.kp, 29, "command.kp")
        self.kd = vector(self.kd, 29, "command.kd")
        if np.any(self.kp < 0) or np.any(self.kd < 0):
            raise ValueError("negative PD gain")

    def blend(self, other, alpha):
        if not 0 <= alpha <= 1:
            raise ValueError("invalid blend alpha")
        return JointCommand(
            *[
                (1 - alpha) * getattr(self, key) + alpha * getattr(other, key)
                for key in ("q", "kp", "kd")
            ]
        )

    def to_dict(self):
        return {key: getattr(self, key).tolist() for key in ("q", "kp", "kd")}
