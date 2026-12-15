"""Project an official Isaac Lab v2.3.2 G1 rollout to the CHOREO GMT G1 layout.

The source policy controls a 37-joint older G1 morphology. This projection uses
the 21 matching lower-body/upper-body axes, maps torso yaw to waist yaw, and
sets the two unsupported waist axes to neutral. It does not create a 29-DoF
policy or copy the source finger/elbow-roll motion.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from source_adapter.diffusion.humanml3d_retarget import G1_DOF_INDICES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    with np.load(args.input, allow_pickle=False) as source:
        raw = np.asarray(source["raw_qpos_wxyz"], dtype=np.float32)
        names = [str(name) for name in source["joint_names"]]
        fps = float(source["fps"])
        command = np.asarray(source["command"], dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 7 + len(names) or fps <= 0:
        raise ValueError("invalid native G1 rollout layout")
    if len(names) != len(set(names)) or raw.shape[0] != command.shape[0] + 1:
        raise ValueError("invalid native G1 rollout joint names or command length")

    native_index = {name: index for index, name in enumerate(names)}
    aliases = {
        "waist_yaw_joint": "torso_joint",
        "left_elbow_joint": "left_elbow_pitch_joint",
        "right_elbow_joint": "right_elbow_pitch_joint",
    }
    neutral = {"waist_roll_joint", "waist_pitch_joint"}
    mapped = {}
    qpos = np.zeros((raw.shape[0], 30), dtype=np.float32)
    qpos[:, 0:3] = raw[:, 0:3]
    qpos[:, 3:7] = raw[:, [4, 5, 6, 3]]
    qpos[:, :2] -= qpos[0, :2]
    for target_name, target_index in G1_DOF_INDICES.items():
        if target_name in neutral:
            continue
        source_name = aliases.get(target_name, target_name)
        if source_name not in native_index:
            raise ValueError(f"missing source joint for {target_name}: {source_name}")
        qpos[:, 7 + target_index] = raw[:, 7 + native_index[source_name]]
        mapped[target_name] = source_name
    if not np.isfinite(qpos).all():
        raise ValueError("non-finite projected qpos")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        qpos=qpos,
        fps=np.float32(fps),
        robot=np.asarray("g1"),
        joint_order=np.asarray("gmt_g1_23"),
        root_quat_order=np.asarray("xyzw"),
        prompt=np.asarray("Walk forward on flat ground at 0.5 m/s"),
    )
    report = {
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "source_joint_count": len(names),
        "target_joint_count": len(G1_DOF_INDICES),
        "mapped_joints": mapped,
        "neutral_joints": sorted(neutral),
        "dropped_source_joints": sorted(set(names) - set(mapped.values())),
        "fps": fps,
        "frames": len(qpos),
        "native_command_mean": command.mean(axis=0).tolist(),
        "root_displacement_xy_m": (qpos[-1, :2] - qpos[0, :2]).tolist(),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
