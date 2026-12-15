"""Run the frozen official MoMADiff T2M checkpoint and export 22-joint motion."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np


SOURCE_COMMIT = "6dd9bea254bbca6cf19756ac3ee037cbf4f6021c"
MODEL_NAME = "Trans-B_EMA_klv0-stable_masked-only_diff1000"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--clip-weights", type=Path, required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-json", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if args.duration is not None and not args.batch_json:
        args.frames = round(args.duration * 20 / 4) * 4
    if args.batch_json:
        if not args.output_root:
            parser.error("--output-root is required with --batch-json")
        cases = json.loads(args.batch_json.read_text())["trials"]
        for case in cases:
            if case["frames"] % 4 or not 20 <= case["frames"] <= 196:
                parser.error("each case needs frames as a multiple of 4 in 20..196")
    else:
        if not args.prompt or not args.output:
            parser.error("--prompt and --output are required for single generation")
        cases = [{"name": "single", "prompt": args.prompt, "frames": args.frames, "seed": args.seed}]
        if args.frames % 4 or not 20 <= args.frames <= 196:
            parser.error("frames must be a multiple of 4 in 20..196")

    root = args.checkpoint_root.resolve() / "t2m"
    files = {
        "transformer_diffusion": root / MODEL_NAME / "model/latest_ema.tar",
        "vae": root / "kl_vae_ver0-stable/net_last.pth",
        "vae_args": root / "kl_vae_ver0-stable/args_for_pretrained_klvae.pkl",
        "mean": root / "kl_vae_ver0-stable/meta/mean.npy",
        "std": root / "kl_vae_ver0-stable/meta/std.npy",
        "clip": args.clip_weights.resolve(),
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        parser.error("missing official dependencies: " + ", ".join(missing))

    import clip
    import torch
    import yaml
    from scipy.signal import savgol_filter
    from torch_ema import ExponentialMovingAverage

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA device unavailable")

    upstream_clip_load = clip.load

    def load_local_clip(name, *positional, **keyword):
        if name != "ViT-B/32":
            raise ValueError(f"unexpected official CLIP encoder: {name}")
        return upstream_clip_load(str(files["clip"]), *positional, **keyword)

    clip.load = load_local_clip
    sys.path.insert(0, str(args.repo.resolve()))
    from models.klvae.autoencoder import AutoencoderKL
    from models.mask_transformer.latent_transformer import MaskLatentTransformer
    from utils.diffusion import create_model_and_diffusion, create_gaussian_diffusion_ddim
    from utils.motion_process import recover_from_ric

    config = yaml.safe_load((args.repo / "configs/t2m.yaml").read_text())
    from argparse import Namespace
    opt = Namespace(**config)
    opt.use_ema = True
    opt.ema_decay = 0.999
    opt.diff_dropout = 0.0
    opt.diffusion_steps = 1000
    opt.ddim_steps = 100
    opt.trans_infer_timesteps = 9
    opt.guidance_param = 3
    opt.loss_strategy = "masked"
    opt.device = device
    opt.checkpoints_dir = str(args.checkpoint_root.resolve())
    opt.meta_dir = str((root / "kl_vae_ver0-stable/meta").resolve())

    with files["vae_args"].open("rb") as stream:
        vae_args = pickle.load(stream)
    vae = AutoencoderKL(
        vae_args, vae_args.output_emb_width, vae_args.down_t, vae_args.stride_t,
        vae_args.width, vae_args.depth, vae_args.dilation_growth_rate,
    )
    vae_state = torch.load(files["vae"], map_location="cpu", weights_only=False)
    vae.load_state_dict(vae_state["net"], strict=True)

    diffusion_model, _ = create_model_and_diffusion(opt)
    transformer = MaskLatentTransformer(
        code_dim=opt.code_dim, cond_mode="text", latent_dim=opt.latent_dim,
        ff_size=opt.ff_size, num_layers=opt.n_layers, num_heads=opt.n_heads,
        dropout=opt.dropout, clip_dim=512, cond_drop_prob=opt.cond_drop_prob,
        opt=opt, clip_version="ViT-B/32", use_ema=True,
    )
    state = torch.load(files["transformer_diffusion"], map_location="cpu", weights_only=False)
    ema = ExponentialMovingAverage(
        itertools.chain(transformer.parameters(), diffusion_model.parameters()),
        decay=opt.ema_decay,
    )
    ema.load_state_dict(state)
    ema.copy_to(itertools.chain(transformer.parameters(), diffusion_model.parameters()))
    vae.to(device).eval().requires_grad_(False)
    transformer.to(device).eval().requires_grad_(False)
    diffusion_model.to(device).eval().requires_grad_(False)
    diffusion = create_gaussian_diffusion_ddim(opt, opt.ddim_steps)

    file_hashes = {name: sha256(path) for name, path in files.items()}
    mean = np.load(files["mean"])
    std = np.load(files["std"])
    for case in cases:
        prompt, frames, seed = case["prompt"], int(case["frames"]), int(case["seed"])
        output = args.output_root / case["name"] / "results.npy" if args.batch_json else args.output
        if output.exists() and output.with_suffix(".json").exists():
            print(json.dumps({"name": case["name"], "status": "already_generated", "output": str(output)}), flush=True)
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        with torch.no_grad():
            token_lens = torch.tensor([frames // 4], device=device, dtype=torch.long)
            latent = transformer.generate(
                [prompt], token_lens, 7, 3, diffusion_model, diffusion,
                noise_schedule=None,
            )
            decoded = vae.decode(latent).detach().cpu().numpy()
            features = decoded * std + mean
            joints = recover_from_ric(torch.from_numpy(features).float(), 22).numpy()[0]
            joints = savgol_filter(joints, 15, 3, axis=0)
        if joints.shape != (frames, 22, 3) or not np.isfinite(joints).all():
            raise RuntimeError(f"invalid decoded motion: {case['name']} {joints.shape}")

        output.parent.mkdir(parents=True, exist_ok=True)
        np.save(output, {
            "motion": joints.transpose(1, 2, 0)[None],
            "fps": 20.0,
            "text": [prompt],
        })
        report = {
            "model": "MoMADiff",
            "type": "text-to-motion masked autoregressive diffusion generator",
            "source": "https://github.com/zzysteve/MoMADiff",
            "source_commit": SOURCE_COMMIT,
            "checkpoint_revision": "daf83c1441fbb9e8bacd377e28f557b54080c2a1",
            "files_sha256": file_hashes,
            "prompt": prompt,
            "seed": seed,
            "device": str(device),
            "shape": list(joints.shape),
            "fps": 20.0,
            "output_sha256": sha256(output),
            "test_time_gradient_updates": 0,
        }
        output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"name": case["name"], **report}), flush=True)


if __name__ == "__main__":
    main()
