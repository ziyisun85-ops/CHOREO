"""Decode one official ECHO-G 39D sample into named G1 qpos references."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import yaml

from echo_g.evaluation.robot_repr import G1_JOINT_NAMES
from echo_g.visualization.mujoco_export import robot_repr_to_mujoco_arrays


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_SHA256 = "723a2056e4e43b2d1b55681a3604bbd13b076934f6ce159c35ade2df5329d5b7"
SCHEMA = "projecthermes-g1-39d-standard-v2"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = torch.load(args.input, map_location="cpu", weights_only=True)
    motion = torch.as_tensor(payload["robot_repr"])
    if (
        motion.ndim != 2
        or motion.shape[1] != 39
        or not torch.isfinite(motion).all()
        or payload.get("source_checkpoint_sha256") != CHECKPOINT_SHA256
        or payload.get("representation_schema") != SCHEMA
        or payload.get("representation_units") != "physical"
        or float(payload.get("fps", 0)) != 30.0
    ):
        raise ValueError("ECHO-G sample is not the pinned physical 39D G1 output")
    arrays = robot_repr_to_mujoco_arrays(motion, fps=30.0)
    source_names = [name + "_joint" for name in G1_JOINT_NAMES]
    target_names = yaml.safe_load((ROOT / "configs/trackers/gmt_g1.yaml").read_text())[
        "native_joint_names"
    ]
    if len(source_names) != 29 or len(set(source_names)) != 29 or not set(target_names) <= set(source_names):
        raise ValueError("ECHO-G joint names do not match GMT G1")
    raw = np.concatenate(
        (arrays.body_pos_w[:, 1], arrays.body_quat_w[:, 1], arrays.joint_pos), axis=1
    ).astype(np.float32)
    qpos = np.concatenate(
        (
            raw[:, :3],
            raw[:, [4, 5, 6, 3]],
            raw[:, 7 + np.asarray([source_names.index(name) for name in target_names])],
        ),
        axis=1,
    ).astype(np.float32)
    if raw.shape != (len(motion), 36) or qpos.shape != (len(motion), 30) or not np.isfinite(qpos).all():
        raise ValueError("decoded G1 qpos has invalid shape or values")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out.with_name(args.out.stem + "_raw_29dof.npy"), raw)
    np.savez(
        args.out,
        qpos=qpos,
        fps=np.float32(30.0),
        robot="g1",
        joint_order="gmt_g1_23",
        model="ECHO-G",
        stem=payload.get("stem", ""),
        seed=np.int64(payload.get("seed", -1)),
        source_checkpoint_sha256=CHECKPOINT_SHA256,
        source_condition_sha256=payload.get("source_condition_sha256", ""),
        source_prediction_sha256=sha256(args.input.read_bytes()).hexdigest(),
    )
    print(f"ECHO_G_CONVERTED={args.out} frames={len(qpos)} fps=30 raw_dof=29 gmt_dof=23")


if __name__ == "__main__":
    main()
