"""Paper App. S5: spherical de Casteljau rotation interpolation for bridges."""

import numpy as np

from execution_runtime.reference_ops import (
    _quat_from_rotation_vector,
    _quat_mul_xyzw,
    quaternion_de_casteljau_xyzw,
)


def _ang_vel(qa, qb, dt):
    # world angular velocity from qb = Exp(w dt) qa  (xyzw)
    inv = np.array([-qa[0], -qa[1], -qa[2], qa[3]])
    d = _quat_mul_xyzw(qb, inv)
    if d[3] < 0:
        d = -d
    angle = 2 * np.arctan2(np.linalg.norm(d[:3]), d[3])
    axis = d[:3] / max(np.linalg.norm(d[:3]), 1e-12)
    return axis * angle / dt


def test_endpoints_tangents_and_sign_continuity():
    q0 = _quat_from_rotation_vector(np.array([0.1, -0.2, 0.3]))
    q1 = -_quat_from_rotation_vector(np.array([0.4, 0.5, -1.2]))  # opposite hemisphere
    w0, w1 = np.array([0.0, 0.0, 1.0]), np.array([0.5, 0.0, -0.5])
    T, n = 1.0, 2001
    alpha = np.linspace(0, 1, n, dtype=np.float32)
    out = quaternion_de_casteljau_xyzw(q0, q1, w0, w1, alpha, T)
    assert np.allclose(np.linalg.norm(out, axis=1), 1, atol=1e-5)
    assert abs(abs(np.dot(out[0], q0)) - 1) < 1e-6
    assert abs(abs(np.dot(out[-1], q1)) - 1) < 1e-6
    assert np.all(np.sum(out[1:] * out[:-1], axis=1) > 0)  # continuous sign
    dt = T / (n - 1)
    assert np.allclose(_ang_vel(out[0], out[1], dt), w0, atol=5e-3)
    assert np.allclose(_ang_vel(out[-2], out[-1], dt), w1, atol=5e-3)
