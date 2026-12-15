"""Generate ViMoGen DART276 motion and export 22 joints for the G1 retargeter."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motius-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--wan-dir", type=Path, required=True)
    parser.add_argument("--mean", type=Path, required=True)
    parser.add_argument("--std", type=Path, required=True)
    parser.add_argument("--null-context", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    required = {
        "checkpoint": (args.checkpoint, 4_000_000_000),
        "Wan UMT5-XXL": (args.wan_dir / "models_t5_umt5-xxl-enc-bf16.pth", 10_000_000_000),
        "Wan tokenizer": (args.wan_dir / "google/umt5-xxl/tokenizer_config.json", 1),
        "Wan config": (args.wan_dir / "config.json", 1),
        "mean": (args.mean, 1),
        "std": (args.std, 1),
        "null context": (args.null_context, 1),
    }
    for name, (path, minimum_bytes) in required.items():
        if not path.is_file() or path.stat().st_size < minimum_bytes:
            parser.error(f"incomplete {name}: {path}")
    if not 40 <= args.frames <= 200:
        parser.error("ViMoGen frame count must be 40..200")

    import torch

    if not torch.cuda.is_available():
        parser.error("ViMoGen requires CUDA")
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    sys.path.insert(0, str(args.motius_repo.resolve()))
    from motius.models.vimogen import ViMoGenBundle
    from motius.motion.representation.dart276 import dart276_to_joints
    from motius.pipelines.vimogen.pipeline import ViMoGenPipeline

    bundle = ViMoGenBundle(
        artifact_dir=str(args.checkpoint.parent.resolve()),
        checkpoint=str(args.checkpoint.resolve()),
        wan_dir=str(args.wan_dir.resolve()),
        mean_path=str(args.mean.resolve()),
        std_path=str(args.std.resolve()),
        context_null_path=str(args.null_context.resolve()),
        device=args.device,
    )
    pipeline = ViMoGenPipeline(bundle, device=args.device)
    with torch.no_grad():
        motion = pipeline.infer_text_to_motion(
            [args.prompt], [args.frames], seed=args.seed
        )[0]
    joints = np.asarray(dart276_to_joints(motion, coord="mbench", equal_length=True))
    if joints.ndim != 3 or joints.shape[1:] != (22, 3) or not np.isfinite(joints).all():
        raise ValueError(f"invalid ViMoGen joint output: {joints.shape}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, {"motion": joints.transpose(1, 2, 0)[None], "fps": 20.0,
                          "text": [args.prompt]})
    report = {
        "model": "ViMoGen-DiT-1.3B",
        "model_type": "generative",
        "source": "https://github.com/MotrixLab/ViMoGen",
        "source_commit": "bf891dea867c19b99a099e520705e3f9fa0856ec",
        "checkpoint_sha256": sha256(args.checkpoint),
        "wan_text_encoder_sha256": sha256(required["Wan UMT5-XXL"][0]),
        "prompt": args.prompt, "seed": args.seed, "device": args.device,
        "native_representation": "DART276", "native_fps": 20.0,
        "joints_shape": list(joints.shape), "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
