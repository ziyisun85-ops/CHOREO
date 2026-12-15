"""Offline boundary-state screening; never admits a motion or runs a tracker."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.distance import cdist

from execution_runtime.g1_joints import convert_g1_joints
from source_adapter.feature_extraction import (
    _rotate_velocity_to_heading_frame, _yaw_from_xyzw_batch,
)


# Shared 23 joints, their velocities, height, up, linear/angular velocity,
# boundary-relative XY, contacts and contact-known flags. XY/yaw are reanchorable.
POSE, VELOCITY = slice(0, 23), slice(23, 46)
HEIGHT, UP, LINEAR, ANGULAR = slice(46, 47), slice(47, 50), slice(50, 53), slice(53, 56)
XY, CONTACT, KNOWN = slice(56, 58), slice(58, 60), slice(60, 62)


def state_vectors(qpos, qvel, contacts, confidence, frames, origin):
    """Represent physical state independently of world XY translation and yaw."""
    q = np.asarray(qpos[frames, 3:7], dtype=float)
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("zero root quaternion")
    q /= norm
    x, y, z, w = q.T
    heading = _yaw_from_xyzw_batch(q)
    up = np.column_stack((2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)))
    xy = qpos[frames, :3] - qpos[origin, :3]
    known = confidence[frames] > 0
    return np.column_stack((
        qpos[frames, 7:], qvel[frames, 6:], qpos[frames, 2],
        _rotate_velocity_to_heading_frame(up, heading),
        _rotate_velocity_to_heading_frame(qvel[frames, :3], heading),
        _rotate_velocity_to_heading_frame(qvel[frames, 3:6], heading),
        _rotate_velocity_to_heading_frame(xy, heading)[:, :2],
        np.where(known, contacts[frames] > 0, 0.5), known,
    )).astype(np.float32)


def read_boundaries(directory: Path, samples: int = 3):
    """Load a hashed asset snapshot; sample ordered entry/exit windows equally."""
    hashes = {}

    def read(name):
        data = (directory / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return data

    metadata = yaml.load(read("metadata.yaml"), Loader=yaml.CSafeLoader)
    identity, trajectory = metadata["identity"], metadata["trajectory"]
    if (identity.get("asset_id") != directory.name or identity.get("robot") != "g1"
            or trajectory.get("root_quat_order") != "xyzw"
            or trajectory.get("units") != "meters_radians"):
        raise ValueError("unsupported asset identity, robot, quaternion order or units")
    arrays = metadata["arrays"]
    qpos = np.load(io.BytesIO(read(arrays["qpos"])), allow_pickle=False)
    qvel = np.load(io.BytesIO(read(arrays["qvel"])), allow_pickle=False)
    n, dof, fps = identity["num_frames"], identity["dof"], float(identity["fps"])
    if (n < 2 or samples < 1 or not np.isfinite(fps) or fps <= 0
            or qpos.shape != (n, 7+dof) or qvel.shape != (n, 6+dof)
            or not np.isfinite(qpos).all() or not np.isfinite(qvel).all()):
        raise ValueError("invalid trajectory dimensions, fps or values")
    order = trajectory["dof_order"]
    qpos = np.column_stack((qpos[:, :7], convert_g1_joints(qpos[:, 7:], order, "gmt_g1_23")))
    qvel = np.column_stack((qvel[:, :6], convert_g1_joints(qvel[:, 6:], order, "gmt_g1_23")))
    with np.load(io.BytesIO(read(arrays["features"])), allow_pickle=False) as features:
        contacts = np.column_stack((features["left_foot_contact"], features["right_foot_contact"]))
        confidence = features["foot_contact_confidence"]
    if (contacts.shape != (n, 2) or confidence.shape != (n, 2)
            or not np.isfinite(contacts).all() or not np.isfinite(confidence).all()):
        raise ValueError("invalid contact features")
    bounds = metadata["boundaries"]
    first = int(bounds.get("default_start_frame") or 0)
    last = int(bounds.get("default_end_frame") or n)
    windows = []
    for side in ("entry", "exit"):
        start, end = bounds.get(f"{side}_window_start"), bounds.get(f"{side}_window_end")
        if start is None or end is None or end <= start:
            start, end = ((first, min(last, first+60)) if side == "entry"
                          else (max(first, last-60), last))
        windows.append([max(first, int(start)), min(last, int(end))])
    split = windows[0][1] > windows[1][0]
    if split:
        middle = (windows[0][0] + windows[1][1]) // 2
        windows[0][1] = min(windows[0][1], middle)
        windows[1][0] = max(windows[1][0], middle)
    if any(not 0 <= a < b <= n for a, b in windows) or windows[0][1] > windows[1][0]:
        raise ValueError("no ordered entry/exit windows")
    frames = [np.linspace(a, b-1, samples).round().astype(int) for a, b in windows]
    states = np.stack([state_vectors(qpos, qvel, contacts, confidence, f, a)
                       for f, (a, _) in zip(frames, windows)])
    row = dict(asset_id=directory.name, action_id=identity["action_id"],
               source=metadata["source"]["type"], native_dof=dof, frames=n, fps=fps,
               duration_s=n/fps, window_split=split,
               sampled_frames=[f.tolist() for f in frames],
               low_confidence_windows=[bool(bounds.get(f"{s}_window_low_confidence"))
                                       for s in ("entry", "exit")],
               contact_known_fraction=float(np.mean(confidence > 0)),
               root_path_length_m=float(np.linalg.norm(np.diff(qpos[:, :2], axis=0), axis=1).sum()),
               input_sha256=hashes)
    return states, row


def cluster_features(states, thresholds):
    """Scale physical blocks without letting 23 joints swamp root state."""
    x = states.copy().reshape(-1, 62)
    for block, key in ((POSE, "joint_pose"), (VELOCITY, "joint_velocity"),
                       (HEIGHT, "root_height"), (UP, "root_orientation"),
                       (LINEAR, "root_linear_velocity"), (ANGULAR, "root_angular_velocity")):
        x[:, block] /= thresholds[key] * np.sqrt(block.stop-block.start)
    # Relative displacement describes window traversal, not a pose cluster.
    return np.delete(x, [56, 57], axis=1)


def directed_matches(states, thresholds, block_size=32):
    """Asset i -> j iff some sampled exit/entry pair meets geometric thresholds.

    shortcut: sparse windows miss unsampled connections; use full windows on a
    selected shortlist before admission. Unknown contacts remain unknown, as in
    TransitionPlanner, so these edges are NOT physical validation evidence.
    """
    n, _, samples, _ = states.shape
    target = states[:, 0].reshape(-1, 62)
    edges = np.zeros((n, n), dtype=bool)
    for start in range(0, n, block_size):
        source = states[start:start+block_size, 1].reshape(-1, 62)
        ok = np.ones((len(source), len(target)), dtype=bool)
        for block, key, metric in (
            (POSE, "joint_pose", "cityblock"), (VELOCITY, "joint_velocity", "cityblock"),
            (HEIGHT, "root_height", "euclidean"), (XY, "root_position", "euclidean"),
            (LINEAR, "root_linear_velocity", "euclidean"),
            (ANGULAR, "root_angular_velocity", "euclidean"),
        ):
            limit = thresholds[key] * (block.stop-block.start if metric == "cityblock" else 1)
            ok &= cdist(source[:, block], target[:, block], metric=metric) <= limit
        ok &= source[:, UP] @ target[:, UP].T >= np.cos(thresholds["root_orientation"])
        for foot in range(2):
            mismatch = ((source[:, 58+foot, None] != target[None, :, 58+foot])
                        & (source[:, 60+foot, None] > 0) & (target[None, :, 60+foot] > 0))
            ok &= ~mismatch if thresholds["foot_contact"] < 1 else True
        edges[start:start+block_size] = ok.reshape(-1, samples, n, samples).any(axis=(1, 3))
    np.fill_diagonal(edges, False)
    return edges


def select_bridges(edges, eligible, durations, count):
    """Greedily cover new ordered asset pairs, beyond direct connections."""
    covered = edges.copy()
    np.fill_diagonal(covered, True)
    selected = []
    candidates = list(eligible)
    for _ in range(count):
        best, gain = None, 0
        for index in candidates:
            incoming, outgoing = np.flatnonzero(edges[:, index]), np.flatnonzero(edges[index])
            new = int(np.count_nonzero(~covered[np.ix_(incoming, outgoing)]))
            if new > gain or (new == gain and new > 0 and durations[index] < durations[best]):
                best, gain = index, new
        if best is None:
            break
        selected.append(dict(index=best, additional_ordered_pairs=gain))
        covered[np.ix_(np.flatnonzero(edges[:, best]), np.flatnonzero(edges[best]))] = True
        candidates.remove(best)
    return selected
