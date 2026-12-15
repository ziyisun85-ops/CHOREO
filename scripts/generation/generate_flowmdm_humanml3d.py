"""Generate a frozen FlowMDM HumanML3D motion for the G1 retargeting bridge."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motius-repo", type=Path, required=True)
    parser.add_argument("--clip-repo", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--prompt", action="append", required=True,
                        help="Repeat to compose consecutive prompt segments")
    parser.add_argument("--frames", type=int, action="append")
    parser.add_argument("--duration", type=float, help="Single-prompt duration in seconds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-resources", action="store_true")
    args = parser.parse_args()
    if args.duration is not None:
        if args.frames or len(args.prompt) != 1:
            parser.error("--duration needs exactly one prompt and no --frames")
        args.frames = [max(40, min(196, 4 * round(args.duration * 20 / 4)))]
    if not args.frames:
        parser.error("provide --frames for each prompt or --duration")
    if len(args.prompt) != len(args.frames):
        parser.error("each prompt needs one frame count")
    if any(n < 40 or n > 196 or n % 4 for n in args.frames):
        parser.error("each segment must have 40..196 frames in multiples of four")
    if not (args.motius_repo / "motius" / "pipelines" / "flowmdm" / "pipeline.py").is_file():
        parser.error("missing Motius FlowMDM pipeline")
    if not (args.clip_repo / "clip" / "clip.py").is_file():
        parser.error("missing OpenAI CLIP package")
    required = ("model000500000.pt", "clip.safetensors", "Mean.npy", "Std.npy", "args.json")
    missing = [name for name in required if not (args.artifact / name).is_file()]
    if missing:
        parser.error("incomplete FlowMDM artifact: " + ", ".join(missing))
    hashes = {name: digest(args.artifact / name) for name in required}
    if args.check_resources:
        print(json.dumps({"artifact": str(args.artifact), "sha256": hashes}))
        return

    sys.path.insert(0, str(args.motius_repo.resolve()))
    sys.path.insert(0, str(args.clip_repo.resolve()))
    import torch
    from scipy.ndimage import gaussian_filter
    from motius.motion.representation.humanml import hml263_to_joints
    from motius.pipelines.flowmdm import FlowMDMPipeline

    torch.set_num_threads(4)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA device is unavailable")
    pipeline = FlowMDMPipeline.from_pretrained(str(args.artifact), device=args.device)
    if len(args.prompt) == 1:
        features = pipeline.infer_t2m(args.prompt, args.frames, seed=args.seed)[0]
    else:
        features = pipeline.infer_sequential_t2m([args.prompt], [args.frames], seed=args.seed)[0]
    joints = hml263_to_joints(features)
    joints = gaussian_filter(joints, sigma=(2.5, 0, 0), mode="nearest")
    expected = (sum(args.frames), 22, 3)
    if joints.shape != expected or not np.isfinite(joints).all():
        raise ValueError(f"invalid decoded motion: {joints.shape}, expected {expected}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, {"motion": joints.transpose(1, 2, 0)[None],
                          "fps": 20.0, "text": args.prompt})
    report = {"model": "FlowMDM HumanML3D", "prompts": args.prompt,
              "segment_frames": args.frames, "seed": args.seed,
              "features_shape": list(features.shape), "joints_shape": list(joints.shape),
              "fps": 20.0, "checkpoint_sha256": hashes["model000500000.pt"],
              "clip_sha256": hashes["clip.safetensors"],
              "output_sha256": digest(args.output), "test_time_gradient_updates": 0}
    args.output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
