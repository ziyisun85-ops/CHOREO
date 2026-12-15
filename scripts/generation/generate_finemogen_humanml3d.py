"""Generate frozen FineMoGen text motions as HumanML3D joint sequences."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clip-weights", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-resources", action="store_true")
    args = parser.parse_args()
    if args.duration is not None:
        args.frames = round(args.duration * 20)
    if not 16 <= args.frames <= 196:
        parser.error("frames must be 16..196")

    config = args.repo / "configs/finemogen/finemogen_t2m.py"
    mean_path = args.repo / "data/datasets/human_ml3d/mean.npy"
    std_path = args.repo / "data/datasets/human_ml3d/std.npy"
    files = (config, args.checkpoint, args.clip_weights, mean_path, std_path)
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        parser.error("missing resources: " + ", ".join(missing))
    if args.check_resources:
        print(json.dumps({str(path): sha256(path) for path in files}, indent=2))
        return

    # Tutel compiles kernels on first use. The system nvcc is too old for
    # this machine's compute_89 GPU, while the installed CUDA 12.1 toolkit works.
    toolkit = Path("/usr/local/cuda-12.1")
    if args.device.startswith("cuda") and not os.environ.get("CUDA_HOME") and (toolkit / "bin/nvcc").is_file():
        os.environ["CUDA_HOME"] = str(toolkit)
        os.environ["PATH"] = str(toolkit / "bin") + os.pathsep + os.environ["PATH"]

    import clip
    import mmcv
    import torch
    from scipy.ndimage import gaussian_filter

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("requested CUDA device is unavailable")

    # The frozen official model requests ViT-B/32 at construction time.
    original_clip_load = clip.load

    def load_local_clip(name, *positional, **keywords):
        if name != "ViT-B/32":
            raise ValueError(f"unexpected CLIP model: {name}")
        return original_clip_load(str(args.clip_weights), *positional, **keywords)

    clip.load = load_local_clip
    sys.path.insert(0, str(args.repo.resolve()))
    from mmcv.runner import load_checkpoint
    from mogen.models import build_architecture
    from mogen.utils.plot_utils import recover_from_ric

    cfg = mmcv.Config.fromfile(str(config))
    model = build_architecture(cfg.model)
    load_checkpoint(model, str(args.checkpoint), map_location="cpu")
    model = model.to(device).eval()
    length = torch.tensor([args.frames], device=device, dtype=torch.long)
    inputs = {
        "motion": torch.zeros(1, args.frames, 263, device=device),
        "motion_mask": torch.ones(1, args.frames, device=device),
        "motion_length": length,
        "num_intervals": 1,
        "motion_metas": [{"text": args.prompt}],
        "inference_kwargs": {},
    }
    with torch.no_grad():
        prediction = model(**inputs)[0]["pred_motion"][: args.frames].cpu().numpy()
        features = prediction * np.load(std_path) + np.load(mean_path)
        joints = recover_from_ric(torch.from_numpy(features).float(), 22).numpy()
    joints = gaussian_filter(joints, sigma=(2.5, 0, 0), mode="nearest")
    if joints.shape != (args.frames, 22, 3) or not np.isfinite(joints).all():
        raise ValueError(f"invalid generated motion: {joints.shape}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, {"motion": joints.transpose(1, 2, 0)[None], "fps": 20.0, "text": [args.prompt]})
    report = {
        "source": "https://github.com/MotrixLab/FineMoGen",
        "source_commit": "d5697b5aa6ad2de0301e77a251c7d28fb177ee23",
        "checkpoint_sha256": sha256(args.checkpoint),
        "clip_sha256": sha256(args.clip_weights),
        "mean_sha256": sha256(mean_path),
        "std_sha256": sha256(std_path),
        "prompt": args.prompt,
        "frames": args.frames,
        "seed": args.seed,
        "device": str(device),
        "shape": list(joints.shape),
        "fps": 20.0,
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
