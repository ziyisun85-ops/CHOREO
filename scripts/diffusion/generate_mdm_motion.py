"""Generate one REAL MDM (Motion Diffusion Model) HumanML3D motion, offline.

This runs the genuine pretrained MDM 50-step encoder checkpoint and saves an
MDM-format ``results.npy`` (dict with ``motion`` of shape (samples, 22, 3,
frames) = HumanML3D joint *positions*). It is NOT a synthetic fixture.

It deliberately bypasses MDM's HumanML3D *dataset* loader (which needs the gated
multi-GB dataset on disk) because, with ``--text_prompt``, the only things the
sampler truly needs are: the checkpoint + args.json, the CLIP text encoder, and
the dataset normalization stats (``t2m_mean.npy`` / ``t2m_std.npy``) which ship
inside the MDM repo. ``inv_transform`` is therefore done manually here.

Run with the isolated venv that has clip/ftfy/regex (created under the mdm
external area), e.g.::

    external/motion_sources/diffusion_models/mdm/venv/Scripts/python.exe \
        scripts/diffusion/generate_mdm_motion.py \
        --text "a person stands still and waves their right hand" \
        --motion-length 4.0 --seed 10

All large assets (repo, checkpoint, CLIP weights, venv) live under the gitignored
``external/motion_sources/diffusion_models/mdm/`` area and are never committed.
"""
import argparse
import json
import os
import sys
import types
from types import SimpleNamespace

import numpy as np
import torch

MDM_BASE = os.path.join(
    "external", "motion_sources", "diffusion_models", "mdm"
)


def _abs(*parts):
    return os.path.abspath(os.path.join(MDM_BASE, *parts))


def _install_unused_smpl_stub():
    """Avoid gated SMPL assets for the HumanML3D joint-position path.

    MDM imports its mesh decoder while constructing every model, even though
    hml_vec sampling below never invokes it.  The stub keeps that unused branch
    unavailable and fails loudly if a future code path tries to call it.
    """
    module = types.ModuleType("model.smpl")

    class UnavailableSMPL(torch.nn.Module):
        num_betas = 10

        def forward(self, *args, **kwargs):
            raise RuntimeError(
                "SMPL mesh decoding is unavailable in CHOREO's joint-position-only MDM sampler"
            )

    module.SMPL = UnavailableSMPL
    module.JOINTSTYPE_ROOT = {"a2m": 0, "smpl": 0, "a2mpl": 0, "vibe": 8}
    sys.modules["model.smpl"] = module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="text prompt")
    parser.add_argument("--motion-length", type=float, default=4.0,
                        help="seconds (HumanML3D is 20 fps; capped at 196 frames)")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--guidance", type=float, default=2.5,
                        help="classifier-free guidance scale")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or an explicit torch device")
    parser.add_argument("--out", default=_abs("generated", "results.npy"))
    args_cli = parser.parse_args()
    device_name = (
        "cuda" if args_cli.device == "auto" and torch.cuda.is_available()
        else "cpu" if args_cli.device == "auto"
        else args_cli.device
    )
    device = torch.device(device_name)

    repo = _abs("repo")
    clip_repo = _abs("clip_repo")
    ckpt_dir = _abs("checkpoints", "humanml_enc_512_50steps")
    ckpt = os.path.join(ckpt_dir, "model000750000.pt")
    clip_weights = _abs("clip_cache", "ViT-B-32.pt")
    for p in (repo, clip_repo, ckpt, clip_weights):
        if not os.path.exists(p):
            raise SystemExit(f"required MDM asset missing: {p}")

    # MDM calls clip.load(...) with the default cache (~/.cache/clip). Make sure
    # the genuine ViT-B/32 weights we already downloaded are found there (the
    # filename's embedded SHA256 is verified by CLIP, so this is the real file).
    cache = os.path.expanduser(os.path.join("~", ".cache", "clip"))
    os.makedirs(cache, exist_ok=True)
    cached = os.path.join(cache, "ViT-B-32.pt")
    if not os.path.exists(cached):
        import shutil
        shutil.copyfile(clip_weights, cached)

    sys.path.insert(0, clip_repo)
    sys.path.insert(0, repo)
    _install_unused_smpl_stub()

    from utils.model_util import create_model_and_diffusion, load_saved_model
    from utils.sampler_util import ClassifierFreeSampleModel
    from data_loaders.tensors import collate
    from data_loaders.humanml.scripts.motion_process import recover_from_ric
    from utils.fixseed import fixseed

    fixseed(args_cli.seed)

    with open(os.path.join(ckpt_dir, "args.json"), "r") as f:
        cfg = json.load(f)
    args = SimpleNamespace(**cfg)
    args.model_path = ckpt
    args.guidance_param = float(args_cli.guidance)
    args.use_ema = bool(cfg.get("use_ema", False))
    args.batch_size = 1
    args.num_samples = 1
    args.num_repetitions = 1

    fps = 12.5 if args.dataset == "kit" else 20
    max_frames = 196 if args.dataset in ("humanml", "kit") else 60
    n_frames = min(max_frames, int(args_cli.motion_length * fps))

    # No dataset on disk: get_model_args only reads data.dataset.num_actions
    # (absent -> defaults to 1 for humanml).
    data = SimpleNamespace(dataset=SimpleNamespace())

    print(f"Creating model and diffusion (50 steps, {device})...", flush=True)
    model, diffusion = create_model_and_diffusion(args, data)
    sample_fn = diffusion.p_sample_loop

    print(f"Loading checkpoint {ckpt}", flush=True)
    load_saved_model(model, args.model_path, use_avg=args.use_ema)
    if args.guidance_param != 1:
        model = ClassifierFreeSampleModel(model)
    model.to(device)
    model.eval()

    texts = [args_cli.text] * args.num_samples
    collate_args = [{"inp": torch.zeros(n_frames), "tokens": None, "lengths": n_frames}]
    collate_args = [dict(a, text=t) for a, t in zip(collate_args, texts)]
    _, model_kwargs = collate(collate_args)
    model_kwargs["y"] = {
        k: (v.to(device) if torch.is_tensor(v) else v)
        for k, v in model_kwargs["y"].items()
    }
    if args.guidance_param != 1:
        model_kwargs["y"]["scale"] = torch.ones(args.batch_size, device=device) * args.guidance_param
    model_kwargs["y"]["text_embed"] = model.encode_text(model_kwargs["y"]["text"])

    njoints, nfeats = 263, 1  # humanml hml_vec
    shape = (args.batch_size, njoints, nfeats, n_frames)
    print(f"Sampling {n_frames} frames for prompt: {args_cli.text!r}", flush=True)
    with torch.no_grad():
        sample = sample_fn(
            model, shape, clip_denoised=False, model_kwargs=model_kwargs,
            skip_timesteps=0, init_image=None, progress=True, dump_steps=None,
            noise=None, const_noise=False,
        )

    # Manual inv_transform with the shipped HumanML3D stats, then recover joint
    # positions from the redundant RIC representation (same math as generate.py).
    mean = np.load(os.path.join(repo, "dataset", "t2m_mean.npy"))
    std = np.load(os.path.join(repo, "dataset", "t2m_std.npy"))
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device)
    std_t = torch.tensor(std, dtype=torch.float32, device=device)
    x = sample.permute(0, 2, 3, 1).float()             # (bs, 1, frames, 263)
    x = x * std_t + mean_t
    joints = recover_from_ric(x, 22)                    # (bs, 1, frames, 22, 3)
    joints = joints.view(-1, *joints.shape[2:]).permute(0, 2, 3, 1)  # (bs,22,3,frames)
    motion = joints.cpu().numpy()

    os.makedirs(os.path.dirname(args_cli.out), exist_ok=True)
    payload = {
        "motion": motion,
        "text": [args_cli.text],
        "lengths": np.array([n_frames]),
        "num_samples": args.num_samples,
        "num_repetitions": args.num_repetitions,
        # provenance so downstream code/metadata can prove this is real MDM output
        "choreo_provenance": {
            "model": "mdm",
            "checkpoint": "humanml-encoder-512-50steps/model000750000.pt",
            "diffusion_steps": int(cfg.get("diffusion_steps", 50)),
            "guidance_param": args.guidance_param,
            "seed": args_cli.seed,
            "fps": fps,
            "skeleton": "humanml3d_22",
            "synthetic_fixture": False,
            "device": str(device),
            "smpl_mesh_decoder_loaded": False,
            "joint_position_recovery": "recover_from_ric",
        },
    }
    np.save(args_cli.out, payload)
    print(f"saved real MDM motion -> {args_cli.out}  motion shape {motion.shape}")


if __name__ == "__main__":
    main()
