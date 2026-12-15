"""Generate frozen MotionBricks G1 qpos clips for CHOREO engineering checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np


REVISION = "45c03facbf848e0c743091b7d9c17952096ff908"
CHECKPOINTS = {
    "G1-clip.ckpt": "84afc7c229473351a24b0a7d79fc47be9dbb81bd12774285f2f60a3c0e9028df",
    "motionbricks_vqvae/version_1/checkpoints/model-step=2000000.ckpt": "f12a09d46ad390a8e2eecbe7219b2472fcab6b59df0a13f6a40c35cb6da4d99a",
    "motionbricks_pose/version_1/checkpoints/model-step=2000000.ckpt": "0223c352b308ba638a499cc5c92104da36cb1d04cea2f8ce61d54a2489f853f1",
    "motionbricks_root/version_1/checkpoints/model-step=2000000.ckpt": "d7299a9b1f5aca35730c36dfe7ea28075708ac8266bf384fe8e2ef9c9aee69c7",
}
STYLE_SEED_OFFSETS = {"walk": 0, "walk_boxing": 1, "walk_happy_dance": 2, "walk_zombie": 3}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--styles", nargs="+", default=["walk", "walk_boxing", "walk_happy_dance", "walk_zombie"])
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if not (0 <= args.shard_index < args.num_shards) or args.frames < 64:
        parser.error("invalid shard or frame count")
    source = args.source.resolve()
    output_dir = args.output_dir.resolve()
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if actual != REVISION:
        raise RuntimeError(f"official source revision mismatch: {actual}")
    for relative, expected in CHECKPOINTS.items():
        path = source / "motionbricks" / "out" / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"missing or corrupt official checkpoint: {path}")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("select a free GPU with CUDA_VISIBLE_DEVICES")
    # The random controller never opens a keyboard listener; allow headless import.
    os.environ.setdefault("PYNPUT_BACKEND_KEYBOARD", "dummy")
    os.environ.setdefault("PYNPUT_BACKEND_MOUSE", "dummy")
    sys.path.insert(0, str(source / "motionbricks"))
    import torch
    from motionbricks.motion_backbone.demo.utils import navigation_demo
    from motionbricks.motion_backbone.demo.clips import clip_holder_G1

    if any(style not in clip_holder_G1.CLIPS for style in args.styles):
        raise ValueError("unrecognized MotionBricks style")
    torch.set_grad_enabled(False)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    demo_args = argparse.Namespace(
        controller="random", clips="G1", result_dir=str(source / "motionbricks/out"),
        humanoid_scene_xml=str(source / "motionbricks/assets/skeletons/g1/scene_29dof.xml"),
        skeleton_xml=str(source / "motionbricks/assets/skeletons/g1/g1.xml"),
        return_model_configs=True, return_dataloader=False, reprocess_clips=False,
        pre_filter_qpos=True, source_root_realignment=True, target_root_realignment=True,
        force_canonicalization=True, skip_ending_target_cond=False,
        random_speed_scale=False, use_qpos=True, planner="default", EXP="default",
        lookat_movement_direction=True, disable_running=True,
    )
    # The released model configs still refer to out/... using relative paths.
    os.chdir(source / "motionbricks")
    demo = navigation_demo(demo_args)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = output_dir / f"trials_shard{args.shard_index}.jsonl"
    fps = float(demo.inferencer.motion_rep.fps)
    for idx, style in enumerate(args.styles):
        if idx % args.num_shards != args.shard_index:
            continue
        trial_key = hashlib.sha256(f"{REVISION}:{style}:{args.seed}:{args.frames}".encode()).hexdigest()[:16]
        path = output_dir / f"{style}_{trial_key}.npz"
        if path.exists():
            record = {"trial_key": trial_key, "style": style, "status": "EXISTS", "path": str(path)}
        else:
            try:
                style_seed = args.seed + STYLE_SEED_OFFSETS.get(style, idx)
                np.random.seed(style_seed)
                torch.manual_seed(style_seed)
                demo.full_agent.reset()
                demo.controller.reset()
                demo.controller._control = None
                demo.controller._time_since_prev_control = 0.0
                frames = []
                modes = []
                for _ in range(args.frames):
                    qpos = np.asarray(demo.full_agent.get_next_frame(), dtype=np.float32).copy()
                    frames.append(qpos)
                    demo.mj_data.qpos[:] = qpos
                    control = demo.controller.generate_control_signals(
                        None, demo.mj_model, demo.mj_data, visualize=False,
                        control_info={"force_idle": False, "allowed_mode": [style]},
                    )
                    modes.append(int(control["mode"].item()))
                    control["context_mujoco_qpos"] = demo.full_agent.get_context_mujoco_qpos()
                    with torch.no_grad():
                        demo.full_agent.generate_new_frames(
                            control, demo.controller.get_controller_dt() * 2.0
                        )
                qpos = np.stack(frames)
                if qpos.shape != (args.frames, 36) or not np.isfinite(qpos).all():
                    raise ValueError(f"bad qpos shape or values: {qpos.shape}")
                if set(modes) != {list(clip_holder_G1.CLIPS).index(style)}:
                    raise ValueError(f"conditioned style mismatch: {set(modes)}")
                if np.max(np.abs(np.linalg.norm(qpos[:, 3:7], axis=1) - 1.0)) > 0.02:
                    raise ValueError("invalid root quaternion")
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp, qpos=qpos, fps=np.float32(fps), joint_order="official_mujoco_29",
                    root_quat_order="wxyz", style=style, seed=np.int64(style_seed),
                    revision=REVISION, checkpoint_sha256=json.dumps(CHECKPOINTS, sort_keys=True),
                    test_time_gradient_updates=np.int64(0),
                )
                tmp.replace(path)
                record = {"trial_key": trial_key, "style": style, "status": "GENERATED",
                          "path": str(path), "frames": len(qpos), "fps": fps,
                          "root_distance_m": float(np.linalg.norm(qpos[-1, :2] - qpos[0, :2])),
                          "joint_motion_rad": float(np.mean(np.ptp(qpos[:, 7:], axis=0)))}
            except Exception as exc:
                record = {"trial_key": trial_key, "style": style, "status": "RUNTIME_FAILED",
                          "error": str(exc), "traceback": traceback.format_exc()}
        with records.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
