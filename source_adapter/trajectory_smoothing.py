"""Deterministic joint-space smoothing and kinematic quality diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class JointSmoothingConfig:
    cutoff_hz: float
    filter_order: int = 4
    entry_ease_s: float = 0.35
    terminal_ease_s: float = 0.0
    joint_margin_rad: float = 0.05

    def validate(self, fps: float) -> None:
        if fps <= 0.0:
            raise ValueError("fps must be positive")
        if not 0.0 < self.cutoff_hz < 0.5 * fps:
            raise ValueError(
                f"cutoff_hz must be in (0, Nyquist={0.5 * fps}), got {self.cutoff_hz}"
            )
        if self.filter_order < 1:
            raise ValueError("filter_order must be positive")
        if self.entry_ease_s < 0.0 or self.terminal_ease_s < 0.0:
            raise ValueError("ease durations must be non-negative")
        if self.joint_margin_rad < 0.0:
            raise ValueError("joint_margin_rad must be non-negative")


def _peak_kinematics(values: np.ndarray, fps: float) -> dict[str, float]:
    q = np.asarray(values, dtype=np.float64)
    outputs: dict[str, float] = {"max_abs_position_step_rad": 0.0}
    names = ("velocity", "acceleration", "jerk")
    units = ("rad_s", "rad_s2", "rad_s3")
    current = q
    for index, (name, unit) in enumerate(zip(names, units)):
        if current.shape[0] < 2:
            outputs[f"max_abs_{name}_{unit}"] = 0.0
            current = np.zeros((0, q.shape[1]), dtype=np.float64)
            continue
        delta = np.diff(current, axis=0)
        if index == 0:
            outputs["max_abs_position_step_rad"] = float(
                np.max(np.abs(delta), initial=0.0)
            )
        current = delta * float(fps)
        outputs[f"max_abs_{name}_{unit}"] = float(
            np.max(np.abs(current), initial=0.0)
        )
    return outputs


def _smootherstep(count: int) -> np.ndarray:
    if count <= 1:
        return np.ones((max(1, count),), dtype=np.float64)
    t = np.linspace(0.0, 1.0, count, dtype=np.float64)
    return 6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3


def _fallback_lowpass(values: np.ndarray, passes: int) -> np.ndarray:
    kernel = np.asarray([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
    out = np.asarray(values, dtype=np.float64).copy()
    for _ in range(max(1, int(passes))):
        padded = np.pad(out, ((2, 2), (0, 0)), mode="edge")
        out = np.stack(
            [np.convolve(padded[:, col], kernel, mode="valid") for col in range(out.shape[1])],
            axis=1,
        )
    return out


def _terminal_quintic_ease(values: np.ndarray, count: int) -> np.ndarray:
    """C2 terminal segment matching incoming derivatives and ending at rest."""
    out = np.asarray(values, dtype=np.float64).copy()
    count = min(int(count), out.shape[0])
    start = out.shape[0] - count
    if count <= 1:
        return out
    if start < 2:
        weight = _smootherstep(count)[:, None]
        out[start:] = out[start] + weight * (out[-1] - out[start])
        return out

    steps = float(count - 1)
    p0 = out[start].copy()
    p1 = out[-1].copy()
    # Second-order backward differences at the splice, converted from the
    # frame coordinate to normalized t in [0, 1].
    v0 = 0.5 * (3.0 * out[start] - 4.0 * out[start - 1] + out[start - 2]) * steps
    a0 = (out[start] - 2.0 * out[start - 1] + out[start - 2]) * steps**2
    delta = p1 - p0
    c3 = 10.0 * delta - 6.0 * v0 - 1.5 * a0
    c4 = -15.0 * delta + 8.0 * v0 + 1.5 * a0
    c5 = 6.0 * delta - 3.0 * v0 - 0.5 * a0
    t = np.linspace(0.0, 1.0, count, dtype=np.float64)[:, None]
    out[start:] = (
        p0
        + v0 * t
        + 0.5 * a0 * t**2
        + c3 * t**3
        + c4 * t**4
        + c5 * t**5
    )
    out[-1] = p1
    return out


def smooth_dof_trajectory(
    values: np.ndarray,
    *,
    fps: float,
    config: JointSmoothingConfig,
    joint_names: Sequence[str],
    joint_limits: Mapping[str, tuple[float, float]],
) -> tuple[np.ndarray, dict[str, object]]:
    """Low-pass a joint trajectory, ease its boundaries, and apply safe limits."""
    config.validate(float(fps))
    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 2 or source.shape[0] < 2:
        raise ValueError(f"joint trajectory must have shape (N>=2, D), got {source.shape}")
    if source.shape[1] != len(joint_names):
        raise ValueError(
            f"joint trajectory width {source.shape[1]} != joint names {len(joint_names)}"
        )
    missing = [name for name in joint_names if name not in joint_limits]
    if missing:
        raise ValueError(f"joint limits missing {missing}")

    try:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(
            int(config.filter_order),
            float(config.cutoff_hz) / (0.5 * float(fps)),
            btype="lowpass",
            output="sos",
        )
        filtered = sosfiltfilt(sos, source, axis=0)
        method = "butterworth_sosfiltfilt"
    except (ImportError, ValueError):
        filtered = _fallback_lowpass(source, passes=max(2, int(config.filter_order)))
        method = "binomial_zero_phase_fallback"

    entry_frames = min(
        source.shape[0], max(1, int(round(float(config.entry_ease_s) * float(fps))) + 1)
    )
    if entry_frames > 1:
        weight = _smootherstep(entry_frames)[:, None]
        filtered[:entry_frames] = source[0] + weight * (
            filtered[:entry_frames] - source[0]
        )
        filtered[0] = source[0]

    terminal_frames = min(
        source.shape[0],
        max(1, int(round(float(config.terminal_ease_s) * float(fps))) + 1),
    )
    if terminal_frames > 1:
        filtered = _terminal_quintic_ease(filtered, terminal_frames)

    lower = np.asarray(
        [joint_limits[name][0] + float(config.joint_margin_rad) for name in joint_names],
        dtype=np.float64,
    )
    upper = np.asarray(
        [joint_limits[name][1] - float(config.joint_margin_rad) for name in joint_names],
        dtype=np.float64,
    )
    if np.any(lower >= upper):
        raise ValueError("joint_margin_rad leaves an empty safe range")
    constrained = np.clip(filtered, lower, upper)
    min_margin = float(
        np.min(np.minimum(constrained - lower, upper - constrained), initial=np.inf)
    )
    diagnostics: dict[str, object] = {
        "method": method,
        "cutoff_hz": float(config.cutoff_hz),
        "filter_order": int(config.filter_order),
        "entry_ease_s": float(config.entry_ease_s),
        "entry_ease_frames": int(entry_frames),
        "terminal_ease_s": float(config.terminal_ease_s),
        "terminal_ease_frames": int(terminal_frames),
        "terminal_ease_mode": "c2_quintic_match_incoming_end_at_rest",
        "joint_margin_rad": float(config.joint_margin_rad),
        "min_safe_range_margin_rad": min_margin,
        "max_abs_correction_rad": float(
            np.max(np.abs(constrained - source), initial=0.0)
        ),
        "before": _peak_kinematics(source, float(fps)),
        "after": _peak_kinematics(constrained, float(fps)),
    }
    return constrained.astype(np.float32), diagnostics


def trajectory_kinematics(values: np.ndarray, fps: float) -> dict[str, float]:
    """Public quality summary used by validation and benchmark reporting."""
    return _peak_kinematics(np.asarray(values), float(fps))
