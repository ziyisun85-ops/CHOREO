"""Run frozen official ReMoDiffuse inference into CHOREO's HumanML3D bridge."""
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
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--retrieval-database", type=Path)
    parser.add_argument("--clip-weights", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-sha256", default="aaa34b3328942769478e96283678424c95c4b817ca6f7162c4cf1fc512d4951b")
    parser.add_argument("--check-resources", action="store_true")
    args = parser.parse_args()
    if args.duration is not None:
        args.frames = round(args.duration * 20)
    if not 20 <= args.frames <= 196:
        parser.error("frames must be 20..196")

    config = args.repo / "configs/remodiffuse/remodiffuse_t2m.py"
    database = args.retrieval_database or args.repo / "data/database/t2m_text_train.npz"
    mean_path = args.repo / "data/datasets/human_ml3d/mean.npy"
    std_path = args.repo / "data/datasets/human_ml3d/std.npy"
    files = (config, database, mean_path, std_path, args.checkpoint, args.clip_weights)
    absent = [str(path) for path in files if not path.is_file()]
    if absent:
        parser.error("missing resources: " + ", ".join(absent))
    database_hash = sha256(database)
    if database_hash != "ae3575b686e29623f9e1715345b052726650f53c5bfcc770d9fb87a827a60249":
        parser.error("retrieval database is incomplete or differs from the author's pinned Space")
    if sha256(args.checkpoint) != args.expected_checkpoint_sha256:
        parser.error("checkpoint SHA256 differs from the pinned value")
    if args.check_resources:
        print(json.dumps({"resource_paths": [str(path) for path in files], "checkpoint_sha256": sha256(args.checkpoint), "database_sha256": database_hash}))
        return

    import torch
    import mmcv

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("requested CUDA device is unavailable")

    # The official model calls clip.load('ViT-B/32') during construction.
    # Resolve it to the already pinned local weights to avoid a network fetch.
    sys.path.insert(0, str(args.repo))
    import clip

    original_clip_load = clip.load

    def load_local_clip(name, *positional, **keywords):
        if name != "ViT-B/32":
            raise ValueError(f"unexpected CLIP model: {name}")
        return original_clip_load(str(args.clip_weights), *positional, **keywords)

    clip.load = load_local_clip
    from mmcv.runner import load_checkpoint
    from mogen.models import build_architecture
    from mogen.utils.plot_utils import recover_from_ric
    from scipy.ndimage import gaussian_filter

    cfg = mmcv.Config.fromfile(str(config))
    cfg.model.model.retrieval_cfg.retrieval_file = str(database.resolve())
    model = build_architecture(cfg.model)
    load_checkpoint(model, str(args.checkpoint), map_location="cpu")
    model = model.to(device).eval()
    lengths = torch.tensor([args.frames], device=device, dtype=torch.long)
    inputs = {
        "motion": torch.zeros(1, args.frames, 263, device=device),
        "motion_mask": torch.ones(1, args.frames, device=device),
        "motion_length": lengths,
        "motion_metas": [{"text": args.prompt}],
        "inference_kwargs": {},
    }
    with torch.no_grad():
        prediction = model(**inputs)[0]["pred_motion"].cpu().numpy()
        features = prediction * np.load(std_path) + np.load(mean_path)
        joints = recover_from_ric(torch.from_numpy(features).float(), 22).numpy()
    joints = gaussian_filter(joints, sigma=(2.5, 0, 0), mode="nearest")
    if joints.shape != (args.frames, 22, 3) or not np.isfinite(joints).all():
        raise ValueError(f"invalid generated motion: {joints.shape}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, {"motion": joints.transpose(1, 2, 0)[None], "fps": 20.0, "text": [args.prompt]})
    report = {
        "source": "https://github.com/MotrixLab/ReMoDiffuse",
        "source_commit": "d81c83ddbf72a989dc334cd48cb7d46fb6feba63",
        "checkpoint_sha256": sha256(args.checkpoint),
        "retrieval_database_sha256": database_hash,
        "clip_sha256": sha256(args.clip_weights),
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
