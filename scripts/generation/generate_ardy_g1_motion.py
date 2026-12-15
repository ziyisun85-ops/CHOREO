"""Run frozen official ARDY G1 with Root2D constraints and zero text guidance."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import traceback
from pathlib import Path

import numpy as np
import torch

from ardy.constraints import Root2DConstraintSet
from ardy.exports.mujoco import MujocoQposConverter
from ardy.model import load_model
from ardy.motion_rep.tools import length_to_mask
from ardy.tools import seed_everything


SOURCE_COMMIT = "e706e27acc88070918308a10922b8f7174d0825e"
CASES = ("forward_walk", "backward_walk", "sidestep_left", "left_curve", "zigzag")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_constraints(model, case: str, frames: int, device: str):
    frame_ids = torch.arange(0, frames, 4, dtype=torch.long)
    if frame_ids[-1] != frames - 1:
        frame_ids = torch.cat((frame_ids, torch.tensor([frames - 1])))
    t = frame_ids.float() / 25.0
    u = t / float((frames - 1) / 25.0)
    zeros = torch.zeros_like(t)
    if case == "forward_walk":
        x, z, heading = zeros, 0.18 * t, zeros
    elif case == "backward_walk":
        x, z, heading = zeros, -0.15 * t, zeros
    elif case == "sidestep_left":
        x, z, heading = 0.15 * t, zeros, zeros
    elif case == "left_curve":
        angle = u * (math.pi / 3)
        radius = 0.95
        x, z, heading = radius * (1 - torch.cos(angle)), radius * torch.sin(angle), angle
    elif case == "zigzag":
        x, z = 0.18 * torch.sin(2 * math.pi * u), 0.18 * t
        heading = 0.2 * torch.sin(2 * math.pi * u)
    else:
        raise ValueError(f"Unknown case {case}")
    xy = torch.stack((x, z), dim=-1).to(device)
    return Root2DConstraintSet(
        model.skeleton, frame_ids, xy, global_root_heading=heading.to(device)
    ), xy


def run(args):
    checkpoint = args.checkpoints_dir / "ARDY-G1-RP-25FPS-Horizon52"
    weights = (checkpoint / "denoiser.safetensors", checkpoint / "tokenizer.safetensors")
    for path in weights:
        if not path.is_file() or path.stat().st_size < 100_000_000:
            raise FileNotFoundError(f"Official G1 checkpoint missing or incomplete: {path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for ARDY G1 inference")
    seed_everything(args.seed)
    model = load_model("g1", device=args.device, text_encoder=False,
                       checkpoints_dir=str(args.checkpoints_dir))
    if model.motion_rep.fps != 25 or model.gen_horizon_len != 52:
        raise ValueError("Unexpected ARDY G1 checkpoint interface")
    if type(model.denoiser).__name__ != "AutoLatentClassifierFreeGuidedModelSeparated":
        raise ValueError("Constraint-only guidance requires official separated CFG")
    constraint, targets = make_constraints(model, args.case, args.frames, args.device)
    lengths = torch.tensor([args.frames], device=args.device)
    observed, mask = model.motion_rep.create_conditions_from_constraints_batched(
        [constraint], lengths, to_normalize=True, device=args.device
    )
    max_steps = int(model.diffusion.num_base_steps)
    history_frames = ((int(10 * 25) - model.gen_horizon_len) // model.num_frames_per_token) * model.num_frames_per_token
    with torch.inference_mode():
        motion = model(
            [""], args.frames, num_denoising_steps=max_steps,
            pad_mask=length_to_mask(lengths),
            first_heading_angle=torch.zeros(1, device=args.device),
            motion_mask=mask, observed_motion=observed,
            cfg_weight=(0.0, 2.0),
            text_feat=torch.zeros((1, 1, 4096), device=args.device),
            text_pad_mask=torch.zeros((1, 1), device=args.device, dtype=torch.bool),
            crop_history_length=history_frames,
        )
        output = model.motion_rep.inverse(motion, is_normalized=True)
        qpos = MujocoQposConverter(model.skeleton).dict_to_qpos(output, args.device)[0]
    if qpos.shape != (args.frames, 36) or not np.isfinite(qpos).all():
        raise ValueError(f"Invalid generated native G1 qpos {qpos.shape}")
    if np.max(np.abs(np.linalg.norm(qpos[:, 3:7], axis=-1) - 1.0)) > 0.01:
        raise ValueError("Invalid root quaternion norm")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, qpos=qpos.astype(np.float32), fps=np.float32(25),
        robot=np.asarray("g1"), source_model=np.asarray("ARDY-G1-RP-25FPS-Horizon52"),
        conditioning=np.asarray("Root2D constraint only; text guidance weight zero"),
        root2d_targets=targets.cpu().numpy().astype(np.float32),
        constraint_frame_indices=constraint.frame_indices.cpu().numpy(),
    )
    target_end = np.array([targets[-1, 1].item(), targets[-1, 0].item()])
    return {
        "status": "GENERATED_UNVALIDATED", "frames": args.frames, "fps": 25,
        "root_end_xy_m": qpos[-1, :2].tolist(), "target_root_end_xy_m": target_end.tolist(),
        "root_end_error_m": float(np.linalg.norm(qpos[-1, :2] - target_end)),
        "min_root_height_m": float(qpos[:, 2].min()),
        "max_root_height_m": float(qpos[:, 2].max()),
        "qpos_path": str(args.output), "qpos_sha256": digest(args.output),
        "checkpoint_sha256": {p.name: digest(p) for p in weights},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("assets/actions/models/external"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials-jsonl", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=125)
    parser.add_argument("--seed", type=int, default=4701)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    key = hashlib.sha256(
        f"ARDY|{SOURCE_COMMIT}|{args.case}|{args.seed}|{args.frames}".encode()
    ).hexdigest()[:16]
    trial = {
        "trial_key": key, "case": args.case, "seed": args.seed,
        "frames_requested": args.frames, "source_commit": SOURCE_COMMIT,
        "scope": "official frozen G1 checkpoint, constraint-only generation; not benchmark",
        "text_guidance_weight": 0.0, "constraint_guidance_weight": 2.0,
    }
    try:
        trial.update(run(args))
    except Exception as error:
        trial.update(status="FAILED", failure_type="resource_or_runtime",
                     reason=str(error), traceback=traceback.format_exc())
    args.trials_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.trials_jsonl.open("a") as stream:
        stream.write(json.dumps(trial, ensure_ascii=False) + "\n")
    print(json.dumps({k: trial.get(k) for k in ("trial_key", "case", "status", "reason", "root_end_error_m")}, ensure_ascii=False), flush=True)
    if trial["status"] == "FAILED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
