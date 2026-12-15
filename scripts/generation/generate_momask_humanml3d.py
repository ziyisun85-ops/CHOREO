"""Run frozen official MoMask models and export CHOREO's HumanML3D format."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


MODEL_NAMES = {
    "vq": "rvq_nq6_dc512_nc512_noshare_qdp0.2",
    "mask": "t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns",
    "residual": "tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw",
}
EXPECTED_SHA256 = {
    "vq": "fd42f54df6d4ecf1226959b5a7de3f849a04e76bfb9d8dde0a588f98de180088",
    "mask": "80776600ae3398ca9cebe250b42fe3cd5c25d0b950fc8f57118673bec1ec860e",
    "residual": "2541adf3b1028b27b95cbe2a6e7866b70dc171f2d08f96d4fb741c49ac010f8d",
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
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frames = round(args.duration * 20 / 4) * 4
    if not 20 <= frames <= 196:
        parser.error("duration must yield 20..196 frames at 20 FPS")

    root = args.checkpoint_root / "t2m"
    paths = {
        "vq": root / MODEL_NAMES["vq"] / "model/net_best_fid.tar",
        "mask": root / MODEL_NAMES["mask"] / "model/latest.tar",
        "residual": root / MODEL_NAMES["residual"] / "model/net_best_fid.tar",
        "clip": args.clip_weights,
    }
    for name, path in paths.items():
        if not path.is_file() or sha256(path) != EXPECTED_SHA256[name]:
            parser.error(f"missing or nonmatching frozen {name} weights: {path}")

    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("requested CUDA device is unavailable")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    # MoMask's 2024 quaternion helper still uses aliases removed by NumPy 2.
    np.float = float  # type: ignore[attr-defined]
    np.int = int  # type: ignore[attr-defined]
    sys.path.insert(0, str(args.clip_repo.resolve()))
    sys.path.insert(0, str(args.repo.resolve()))
    import clip
    from models.mask_transformer.transformer import MaskTransformer, ResidualTransformer
    from models.vq.model import RVQVAE
    from utils.get_opt import get_opt
    from utils.motion_process import recover_from_ric

    clip_load = clip.load

    def local_clip(name, *positional, **keyword):
        if name != "ViT-B/32":
            raise ValueError(f"unexpected CLIP model: {name}")
        return clip_load(str(args.clip_weights.resolve()), *positional, **keyword)

    clip.load = local_clip
    vq_opt = get_opt(str(root / MODEL_NAMES["vq"] / "opt.txt"), device)
    mask_opt = get_opt(str(root / MODEL_NAMES["mask"] / "opt.txt"), device)
    res_opt = get_opt(str(root / MODEL_NAMES["residual"] / "opt.txt"), device)
    assert mask_opt.vq_name == res_opt.vq_name == vq_opt.name
    vq_opt.dim_pose = 263
    mask_opt.num_tokens = res_opt.num_tokens = vq_opt.nb_code
    mask_opt.num_quantizers = res_opt.num_quantizers = vq_opt.num_quantizers
    mask_opt.code_dim = res_opt.code_dim = vq_opt.code_dim

    vq = RVQVAE(
        vq_opt, vq_opt.dim_pose, vq_opt.nb_code, vq_opt.code_dim,
        vq_opt.output_emb_width, vq_opt.down_t, vq_opt.stride_t,
        vq_opt.width, vq_opt.depth, vq_opt.dilation_growth_rate,
        vq_opt.vq_act, vq_opt.vq_norm,
    )
    masked = MaskTransformer(
        code_dim=mask_opt.code_dim, cond_mode="text",
        latent_dim=mask_opt.latent_dim, ff_size=mask_opt.ff_size,
        num_layers=mask_opt.n_layers, num_heads=mask_opt.n_heads,
        dropout=mask_opt.dropout, clip_dim=512,
        cond_drop_prob=mask_opt.cond_drop_prob, clip_version="ViT-B/32",
        opt=mask_opt,
    )
    residual = ResidualTransformer(
        code_dim=vq_opt.code_dim, cond_mode="text",
        latent_dim=res_opt.latent_dim, ff_size=res_opt.ff_size,
        num_layers=res_opt.n_layers, num_heads=res_opt.n_heads,
        dropout=res_opt.dropout, clip_dim=512,
        shared_codebook=vq_opt.shared_codebook,
        cond_drop_prob=res_opt.cond_drop_prob,
        share_weight=res_opt.share_weight, clip_version="ViT-B/32", opt=res_opt,
    )
    # Hash-checked official archives contain ordinary PyTorch pickles.
    vq_state = torch.load(paths["vq"], map_location="cpu", weights_only=False)
    mask_state = torch.load(paths["mask"], map_location="cpu", weights_only=False)
    res_state = torch.load(paths["residual"], map_location="cpu", weights_only=False)
    vq.load_state_dict(vq_state.get("vq_model", vq_state.get("net")))
    for model, state, key in (
        (masked, mask_state, "t2m_transformer"),
        (residual, res_state, "res_transformer"),
    ):
        missing, unexpected = model.load_state_dict(state[key], strict=False)
        if unexpected or any(not name.startswith("clip_model.") for name in missing):
            raise ValueError(f"checkpoint mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        model.to(device).eval().requires_grad_(False)
    vq.to(device).eval().requires_grad_(False)

    with torch.no_grad():
        token_lens = torch.tensor([frames // 4], device=device)
        coarse = masked.generate([args.prompt], token_lens, timesteps=18,
                                 cond_scale=4, temperature=1, topk_filter_thres=0.9,
                                 gsample=False)
        tokens = residual.generate(coarse, [args.prompt], token_lens,
                                   temperature=1, cond_scale=5)
        features = vq.forward_decoder(tokens)[0].detach().cpu().numpy()
        mean = np.load(root / MODEL_NAMES["vq"] / "meta/mean.npy")
        std = np.load(root / MODEL_NAMES["vq"] / "meta/std.npy")
        joints = recover_from_ric(torch.from_numpy(features[:frames] * std + mean).float(), 22).numpy()
    if joints.shape != (frames, 22, 3) or not np.isfinite(joints).all():
        raise ValueError(f"invalid generated joints: {joints.shape}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, {"motion": joints.transpose(1, 2, 0)[None],
                          "fps": 20.0, "text": [args.prompt]})
    report = {
        "source": "https://github.com/EricGuo5513/momask-codes",
        "source_commit": "94a6636c9c463b7a9414c3401a6f1b67e6c51824",
        "checkpoint_sha256": {name: sha256(path) for name, path in paths.items()},
        "prompt": args.prompt, "seed": args.seed, "device": str(device),
        "shape": list(joints.shape), "fps": 20.0,
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
