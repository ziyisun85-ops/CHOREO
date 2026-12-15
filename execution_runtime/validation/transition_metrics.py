"""Root-relative body tracking and sampled joint seam metrics, in SI units."""
import numpy as np


def fall_events(root_height, tilt_degrees, consecutive_frames=5):
    height, tilt = np.asarray(root_height), np.asarray(tilt_degrees)
    if height.shape != tilt.shape or height.ndim != 1 or consecutive_frames < 1:
        raise ValueError("Expected aligned height/tilt observations and a positive persistence")
    events = np.zeros(len(height), dtype=bool)
    streak = 0
    for i, bad in enumerate((height < .20) | (tilt > 75.)):
        streak = streak+1 if bad else 0
        events[i] = streak >= consecutive_frames
    return events


def tracking_errors(executed, reference, dt):
    executed, reference = np.asarray(executed), np.asarray(reference)
    if executed.shape != reference.shape or executed.ndim != 3 or dt <= 0:
        raise ValueError("Expected matching [T,J,3] arrays and positive dt")
    position = np.linalg.norm(executed - reference, axis=-1).mean(axis=-1)
    velocity = np.linalg.norm(np.diff(executed, axis=0) / dt
                              - np.diff(reference, axis=0) / dt, axis=-1).mean(axis=-1)
    return position, velocity


def seam_metrics(q, dq, index, dt, half_window=10):
    if not 0 < index < len(q):
        return None
    velocity = np.asarray(dq[max(0, index-half_window):index+half_window])
    acceleration = np.diff(velocity, axis=0) / dt
    return {"position_jump_rad": float(np.abs(q[index]-q[index-1]).mean()),
            "velocity_jump_rad_s": float(np.abs(dq[index]-dq[index-1]).mean()),
            "window_max_abs_velocity_rad_s": float(np.abs(velocity).max()),
            "window_mean_abs_acceleration_rad_s2": float(np.abs(acceleration).mean())
            if acceleration.size else None,
            "window_max_abs_acceleration_rad_s2": float(np.abs(acceleration).max())
            if acceleration.size else None}
