"""Run the frozen Tencent HY-Motion-1.0-Lite model and export 22 human joints."""

from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from retarget_tencent_hymotion_g1 import smplh_to_humanml_joints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.output.resolve()
    checkpoint = repo / "ckpts/tencent/HY-Motion-1.0-Lite/latest.ckpt"
    if not 0 < args.duration <= 5:
        raise ValueError("duration must be in (0, 5] seconds for the validated Lite path")
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    with checkpoint.open("rb") as stream:
        checkpoint_digest = file_digest(stream, "sha256").hexdigest()
    if checkpoint_digest != args.checkpoint_sha256:
        raise ValueError("checkpoint SHA256 mismatch")

    os.environ["USE_HF_MODELS"] = "0"
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    import torch
    from hymotion.utils.t2m_runtime import T2MRuntime

    if not torch.cuda.is_available():
        raise RuntimeError("HY-Motion Lite requires an available CUDA GPU")
    output.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = output.parent / f"{output.stem}_official_raw"
    raw_dir.mkdir(exist_ok=True)
    runtime = T2MRuntime(
        config_path=str(repo / "ckpts/tencent/HY-Motion-1.0-Lite/config.yml"),
        ckpt_name=str(checkpoint),
        device_ids=[0],
        disable_prompt_engineering=True,
    )
    with torch.inference_mode():
        runtime.generate_motion(
            text=args.prompt,
            seeds_csv=str(args.seed),
            duration=args.duration,
            cfg_scale=5.0,
            output_format="dict",
            output_dir=str(raw_dir),
            output_filename="sample",
        )
    raw = raw_dir / "sample_000.npz"
    if not raw.exists():
        raise RuntimeError("Official HY-Motion runtime produced no SMPL-H NPZ")
    joints = smplh_to_humanml_joints(raw, repo / "scripts/gradio/static/assets/dump_wooden")
    # CHOREO's existing MDM parser expects [batch, joint, xyz, frame].
    motion = np.transpose(joints, (1, 2, 0))[None]
    np.save(output, {"motion": motion, "fps": 30.0, "text": [args.prompt]})
    metadata = {
        "model_name": "HY-Motion-1.0-Lite",
        "model_type": "text-conditioned flow-matching DiT motion generator",
        "official_repository": "https://github.com/Tencent-Hunyuan/HY-Motion-1.0",
        "source_commit": args.source_commit,
        "checkpoint_sha256": args.checkpoint_sha256,
        "prompt": args.prompt,
        "seed": args.seed,
        "duration_seconds": args.duration,
        "native_representation": "SMPL-H 52-joint axis-angle, 30 fps",
        "converted_representation": "HumanML3D-order 22 joint positions, 30 fps",
        "frames": int(len(joints)),
        "raw_npz": str(raw),
        "raw_npz_sha256": sha256(raw.read_bytes()).hexdigest(),
        "output_sha256": sha256(output.read_bytes()).hexdigest(),
        "test_time_gradient_updates": 0,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
