"""Normalize saved native G1 playback to a common evaluation clock and joint set."""
import numpy as np
from execution_runtime.g1_joints import convert_g1_joints


def aligned_g1_trace(trace, evaluation_dt=0.02):
    required = ("evaluation_qpos", "evaluation_qvel", "reference_qpos", "control_dt")
    if any(key not in trace for key in required):
        raise ValueError("Native playback lacks aligned execution/reference telemetry")
    actual, velocity, reference = [np.asarray(trace[key]) for key in required[:3]]
    dt = float(trace["control_dt"])
    if (dt <= 0 or evaluation_dt < dt-1e-8 or actual.ndim != 2
            or actual.shape[1] != 36 or reference.shape != actual.shape
            or velocity.shape != (len(actual), 35)
            or not all(np.all(np.isfinite(x)) for x in (actual, velocity, reference))):
        raise ValueError("Expected finite, aligned native G1-29 trajectories and valid clock")
    count = int(np.floor((len(actual)*dt+1e-9)/evaluation_dt))
    times = np.arange(1, count+1)*evaluation_dt
    indices = np.minimum(np.ceil(times/dt-1e-7).astype(int)-1, len(actual)-1)
    a, v, r = actual[indices], velocity[indices], reference[indices]
    q = convert_g1_joints(a[:, 7:], "g1_29", "gmt_g1_23")
    dq = convert_g1_joints(v[:, 6:], "g1_29", "gmt_g1_23")
    ref_q = convert_g1_joints(r[:, 7:], "g1_29", "gmt_g1_23")
    ref_dq = np.gradient(ref_q, evaluation_dt, axis=0) if len(ref_q)>1 else np.zeros_like(ref_q)
    return dict(qpos=np.concatenate([a[:, :7], q], axis=1),
                reference_qpos=np.concatenate([r[:, :7], ref_q], axis=1),
                q=q, dq=dq, ref_q=ref_q, ref_dq=ref_dq, time=times)
