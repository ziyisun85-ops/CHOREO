"""Run frozen official MotionGPT weights and export CHOREO's HumanML3D format."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np


SOURCE_COMMIT = "001aaca8d0ee218fc17f8265d11ac124044fe42f"
CHECKPOINT_REVISION = "a0a37a388137f15df8299c643a885a42b07772fe"
EXPECTED_SHA256 = {
    "checkpoint": "0d8a9e1a0c3bd15ed2d2160a22abe3edef299920eb9565a7e9decf1da4c8e79c",
    "t5": "1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8",
    "mean": "0bdb5ba69a3a9e34d71990db15bc535ebc024c8d95ddb5574196f96058faa7d3",
    "std": "6a5f7d60301c9465972fc225f8ad0ee8f957e7720431189123eb6d15873a9557",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recover_from_ric(features):
    """Decode HumanML3D 263 features using MotionGPT's root and RIC convention."""
    import torch

    def rotate(q, v):
        uv = torch.cross(q[..., 1:].expand_as(v), v, dim=-1)
        uuv = torch.cross(q[..., 1:].expand_as(v), uv, dim=-1)
        return v + 2 * (q[..., :1] * uv + uuv)

    angle = torch.cumsum(torch.cat((torch.zeros_like(features[:1, 0]), features[:-1, 0])), dim=0)
    q = torch.stack((torch.cos(angle), torch.zeros_like(angle), -torch.sin(angle), torch.zeros_like(angle)), dim=-1)
    root = torch.zeros((features.shape[0], 3), dtype=features.dtype, device=features.device)
    root[1:, [0, 2]] = features[:-1, 1:3]
    root = torch.cumsum(rotate(q, root), dim=0)
    root[:, 1] = features[:, 3]
    joints = features[:, 4:67].reshape(-1, 21, 3)
    joints = rotate(q[:, None, :].expand(-1, 21, -1), joints)
    joints[..., 0] += root[:, None, 0]
    joints[..., 2] += root[:, None, 2]
    return torch.cat((root[:, None], joints), dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--t5-dir", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {
        "checkpoint": args.checkpoint,
        "t5": args.t5_dir / "model.safetensors",
        "mean": args.repo / "assets/meta/mean.npy",
        "std": args.repo / "assets/meta/std.npy",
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
    random.seed(args.seed)
    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    sys.path.insert(0, str(args.repo.resolve()))
    from mGPT.archs.mgpt_lm import MLM
    from mGPT.archs.mgpt_vq import VQVae

    vq = VQVae(nfeats=263, quantizer="ema_reset", code_num=512, code_dim=512,
               output_emb_width=512, down_t=2, stride_t=2, width=512, depth=3,
               dilation_growth_rate=3, activation="relu")
    lm = MLM(model_path=str(args.t5_dir.resolve()), model_type="t5",
             stage="lm_instruct", motion_codebook_size=512)
    state = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False)["state_dict"]
    vq.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("vae.")}, strict=True)
    lm.load_state_dict({k[3:]: v for k, v in state.items() if k.startswith("lm.")}, strict=True)
    vq.to(device).eval().requires_grad_(False)
    lm.to(device).eval().requires_grad_(False)

    with torch.no_grad():
        tokens, output_text = lm.generate_direct([args.prompt], do_sample=True)
        if len(tokens) != 1 or tokens[0].ndim != 1 or not 5 <= tokens[0].shape[0] <= 49:
            raise ValueError(f"invalid generated motion token count: {[tuple(x.shape) for x in tokens]}")
        if torch.any((tokens[0] < 0) | (tokens[0] >= 512)):
            raise ValueError("generated token outside MotionGPT codebook")
        features = vq.decode(tokens[0])[0].float()
        mean = torch.from_numpy(np.load(paths["mean"])).to(features)
        std = torch.from_numpy(np.load(paths["std"])).to(features)
        joints = recover_from_ric(features * std + mean).cpu().numpy()
    if joints.ndim != 3 or joints.shape[1:] != (22, 3) or not np.isfinite(joints).all():
        raise ValueError(f"invalid generated joints: {joints.shape}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, {"motion": joints.transpose(1, 2, 0)[None],
                          "fps": 20.0, "text": [args.prompt]})
    report = {
        "source": "https://github.com/OpenMotionLab/MotionGPT",
        "source_commit": SOURCE_COMMIT,
        "checkpoint_source": "https://huggingface.co/OpenMotionLab/MotionGPT-base",
        "checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint_sha256": {name: sha256(path) for name, path in paths.items()},
        "prompt": args.prompt, "seed": args.seed, "device": str(device),
        "tokens": int(tokens[0].shape[0]), "output_text": output_text,
        "shape": list(joints.shape), "fps": 20.0,
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
