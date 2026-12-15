"""Candidate-only 22-joint proxy for MotionCraft without a licensed SMPL-X body.

This approximates SMPL-X geometry from the first standing frame of an existing
HumanML3D sample. It must pass independent semantic and physical review before
any G1 asset can be admitted.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smplx", type=Path, required=True)
    parser.add_argument("--reference-joints", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    with np.load(args.smplx) as data:
        poses = np.asarray(data["poses"], dtype=np.float64)
        trans = np.asarray(data["trans"], dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 165 or trans.shape != (len(poses), 3):
        raise ValueError("unexpected SMPL-X pose/trans shape")
    if len(poses) < 2 or not np.isfinite(poses).all() or not np.isfinite(trans).all():
        raise ValueError("invalid SMPL-X candidate")

    payload = np.load(args.reference_joints, allow_pickle=True).item()
    source = np.asarray(payload["motion"], dtype=np.float64)
    if source.ndim != 4 or source.shape[:3] != (1, 22, 3):
        raise ValueError("reference must contain (1,22,3,T) joints")
    rest = source[0, :, :, 0].copy()
    offsets = np.zeros((22, 3), dtype=np.float64)
    for joint in range(1, 22):
        offsets[joint] = rest[joint] - rest[PARENTS[joint]]
    if not np.all(np.linalg.norm(offsets[1:], axis=1) > 0.02):
        raise ValueError("reference contains collapsed bones")

    count = len(poses)
    local = Rotation.from_rotvec(poses[:, :66].reshape(-1, 3)).as_matrix().reshape(count, 22, 3, 3)
    world = np.empty_like(local)
    joints = np.empty((count, 22, 3), dtype=np.float64)
    world[:, 0] = local[:, 0]
    joints[:, 0] = trans - trans[:1] + rest[0]
    for joint in range(1, 22):
        parent = PARENTS[joint]
        world[:, joint] = world[:, parent] @ local[:, joint]
        joints[:, joint] = joints[:, parent] + np.einsum(
            "tij,j->ti", world[:, parent], offsets[joint]
        )
    if not np.isfinite(joints).all():
        raise ValueError("proxy FK produced nonfinite positions")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, {
        "motion": joints.astype(np.float32).transpose(1, 2, 0)[None],
        "fps": 30,
        "text": [args.text],
    })
    report = {
        "status": "candidate_proxy_human_joints_only",
        "source_smplx": str(args.smplx), "source_sha256": digest(args.smplx),
        "reference": str(args.reference_joints),
        "reference_sha256": digest(args.reference_joints),
        "proxy_joint_count": 22, "frames": count, "fps": 30,
        "proxy_method": "SMPL-X local axis-angle FK with fixed HumanML3D standing-frame offsets",
        "output": str(args.out), "output_sha256": digest(args.out),
        "smplx_body_model_used": False,
        "geometry_exact_smplx": False,
        "g1_admitted": False,
    }
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
