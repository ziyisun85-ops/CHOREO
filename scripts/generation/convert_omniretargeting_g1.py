"""Map official OmniRetargeting G1 29-DoF output to CHOREO GMT G1 qpos."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from source_adapter.diffusion.humanml3d_retarget import G1_DOF_INDICES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--description", default="Retargeted source motion")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    with np.load(args.input, allow_pickle=False) as raw:
        names = [str(name) for name in raw["joint_names"]]
        joint_pos = np.asarray(raw["joint_pos"], dtype=np.float32)
        base_pos = np.asarray(raw["base_pos_w"], dtype=np.float32)
        base_quat_wxyz = np.asarray(raw["base_quat_w"], dtype=np.float32)
        fps = float(raw["framerate"])
    frames = len(joint_pos)
    if joint_pos.shape != (frames, len(names)) or base_pos.shape != (frames, 3) or base_quat_wxyz.shape != (frames, 4):
        raise ValueError("unexpected official OmniRetargeting G1 output shape")
    if frames < 2 or fps <= 0 or len(names) != len(set(names)) or not np.isfinite(joint_pos).all():
        raise ValueError("invalid motion values, frame rate, or duplicate joint names")
    if len(names) != 29 or set(G1_DOF_INDICES) - set(names):
        raise ValueError("expected complete native G1 29-DoF joint names")
    source_index = {name: index for index, name in enumerate(names)}
    qpos = np.empty((frames, 30), dtype=np.float32)
    qpos[:, :3] = base_pos
    qpos[:, :2] -= qpos[0, :2]
    qpos[:, 3:7] = base_quat_wxyz[:, [1, 2, 3, 0]]
    for name, index in G1_DOF_INDICES.items():
        qpos[:, 7 + index] = joint_pos[:, source_index[name]]
    if not np.isfinite(qpos).all():
        raise ValueError("non-finite projected motion")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, qpos=qpos, fps=np.float32(fps), robot=np.asarray("g1"),
        joint_order=np.asarray("gmt_g1_23"), root_quat_order=np.asarray("xyzw"),
        prompt=np.asarray(args.description),
    )
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    report = {
        "input": str(args.input), "input_sha256": sha(args.input),
        "output": str(args.output), "output_sha256": sha(args.output),
        "native_joint_count": 29, "mapped_joint_count": len(G1_DOF_INDICES),
        "omitted_joints": sorted(set(names) - set(G1_DOF_INDICES)),
        "frames": frames, "fps": fps,
        "root_displacement_xy_m": (qpos[-1, :2] - qpos[0, :2]).tolist(),
        "root_height_range_m": [float(qpos[:, 2].min()), float(qpos[:, 2].max())],
        "description": args.description,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
