"""Run frozen official T2M-GPT weights and export CHOREO's HumanML3D format."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


SOURCE_COMMIT = "b1446f1239f0fce579f922b5b10dd1b1103669cc"
WEIGHTS_REVISION = "e311a992ac49d0123aafc019b24150ed763b83a0"
EXPECTED_SHA256 = {
    "vq": "54874cf49ce978a1cd4a9a579e8ebbe8ffb4e4aeda2d84d746653a8a6da991e1",
    "gpt": "297716615cedec3bbbcd7697938fdcede99b1ca72fdf689d415d1e77af4cf9b7",
    "mean": "0bdb5ba69a3a9e34d71990db15bc535ebc024c8d95ddb5574196f96058faa7d3",
    "std": "6a5f7d60301c9465972fc225f8ad0ee8f957e7720431189123eb6d15873a9557",
    "clip": "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--clip-repo", type=Path, required=True)
    parser.add_argument("--clip-weights", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = {
        "vq": args.checkpoint_root / "VQVAE/net_best_fid.pth",
        "gpt": args.checkpoint_root / "VQTransformer_corruption05/net_best_fid.pth",
        "mean": args.checkpoint_root / "meta/mean.npy",
        "std": args.checkpoint_root / "meta/std.npy",
        "clip": args.clip_weights,
    }
    for name, path in paths.items():
        if not path.is_file() or sha256(path) != EXPECTED_SHA256[name]:
            parser.error(f"missing or nonmatching frozen {name}: {path}")

    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("requested CUDA device is unavailable")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    # The official 2023 quaternion helper uses this NumPy alias.
    np.float = float  # type: ignore[attr-defined]
    sys.path.insert(0, str(args.clip_repo.resolve()))
    sys.path.insert(0, str(args.repo.resolve()))
    import clip
    from models.t2m_trans import Text2Motion_Transformer
    from models.vqvae import HumanVQVAE
    from utils.motion_process import recover_from_ric

    model_args = SimpleNamespace(dataname="t2m", quantizer="ema_reset", mu=0.99)
    vq = HumanVQVAE(model_args, 512, 512, 512, 2, 2, 512, 3, 3)
    gpt = Text2Motion_Transformer(
        num_vq=512, embed_dim=1024, clip_dim=512,
        block_size=51, num_layers=9, n_head=16,
        drop_out_rate=0.1, fc_rate=4,
    )
    # Both files are pinned to the model repository revision above.
    vq.load_state_dict(torch.load(paths["vq"], map_location="cpu", weights_only=False)["net"], strict=True)
    gpt.load_state_dict(torch.load(paths["gpt"], map_location="cpu", weights_only=False)["trans"], strict=True)
    vq.to(device).eval().requires_grad_(False)
    # Official evaluation samples tokens with dropout active; parameters stay frozen.
    gpt.to(device).train().requires_grad_(False)
    clip_model, _ = clip.load(str(paths["clip"].resolve()), device=device, jit=False)
    clip_model.eval().requires_grad_(False)

    with torch.no_grad():
        text = clip.tokenize([args.prompt], truncate=True).to(device)
        condition = clip_model.encode_text(text).float()
        indices = gpt.sample(condition, if_categorial=True)
        if indices.ndim != 2 or indices.shape[1] < 5:
            raise ValueError(f"too few generated motion tokens: {tuple(indices.shape)}")
        features = vq.forward_decoder(indices)[0].float().cpu().numpy()
        mean = np.load(paths["mean"])
        std = np.load(paths["std"])
        joints = recover_from_ric(torch.from_numpy(features * std + mean).float(), 22).numpy()
    if joints.ndim != 3 or joints.shape[1:] != (22, 3) or not np.isfinite(joints).all():
        raise ValueError(f"invalid generated joints: {joints.shape}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, {"motion": joints.transpose(1, 2, 0)[None],
                          "fps": 20.0, "text": [args.prompt]})
    report = {
        "source": "https://github.com/Mael-zys/T2M-GPT",
        "source_commit": SOURCE_COMMIT,
        "checkpoint_source": "https://huggingface.co/vumichien/T2M-GPT",
        "checkpoint_revision": WEIGHTS_REVISION,
        "checkpoint_sha256": {name: sha256(path) for name, path in paths.items()},
        "prompt": args.prompt, "seed": args.seed, "device": str(device),
        "tokens": int(indices.shape[1]), "shape": list(joints.shape), "fps": 20.0,
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
