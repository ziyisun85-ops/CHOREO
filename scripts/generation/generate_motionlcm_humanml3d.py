"""Frozen author MotionLCM v1 inference, omitting evaluation-only data loaders."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text-encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="a person stands still and waves their left arm")
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--expected-checkpoint-sha256", default="40b5a2db36f05d9be0388301bacf6884266b97d777fd44a3e17a3a95d9155128")
    parser.add_argument("--expected-text-encoder-sha256", default="3bfd89bf229f7b369a9853c07e9d420483e31dfb922954757ada5a59d6ecb4b7")
    args = parser.parse_args()
    if args.duration is not None:
        args.frames = round(args.duration * 20 / 4) * 4
    if args.frames < 40 or args.frames > 196 or args.frames % 4:
        parser.error("frames must be divisible by four in 40..196")
    for path in (args.checkpoint, args.text_encoder / "model.safetensors"):
        if not path.is_file():
            parser.error(f"missing frozen weight: {path}")
    checkpoint_sha256 = sha256(args.checkpoint)
    if checkpoint_sha256 != args.expected_checkpoint_sha256:
        parser.error("MotionLCM checkpoint SHA256 differs from the verified author checkpoint")
    text_encoder_sha256 = sha256(args.text_encoder / "model.safetensors")
    if text_encoder_sha256 != args.expected_text_encoder_sha256:
        parser.error("SentenceT5 SHA256 differs from the verified text encoder")

    sys.path.insert(0, str(args.repo.resolve()))
    from mld.config import get_module_config
    from mld.data.humanml.scripts.motion_process import recover_from_ric
    from mld.models.modeltype.base import BaseModel
    from mld.models.modeltype.mld import MLD

    cfg_path = args.repo / "configs_v1/motionlcm_t2m.yaml"
    cfg = OmegaConf.load(cfg_path)
    cfg.model = get_module_config(cfg.model, cfg.model.target, str(cfg_path.parent))
    cfg.DATASET.NFEATS = 263
    cfg.DATASET.NJOINTS = 22
    cfg.model.t5_path = str(args.text_encoder.resolve())
    cfg.METRIC.TYPE = []
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    cond_key = "denoiser.time_embedding.cond_proj.weight"
    if cond_key not in state:
        raise ValueError("checkpoint is not MotionLCM v1")
    cfg.model.denoiser.params.time_cond_proj_dim = state[cond_key].shape[1]
    cfg.model.is_controlnet = False
    torch.set_num_threads(4)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_grad_enabled(False)

    mean = torch.from_numpy(np.load(args.repo / "datasets/humanml3d/Mean.npy")).float()
    std = torch.from_numpy(np.load(args.repo / "datasets/humanml3d/Std.npy")).float()

    class InferenceData:
        def feats2joints(self, features: torch.Tensor) -> torch.Tensor:
            return recover_from_ric(features * std + mean, 22)

    # The author constructor loads a text-motion evaluator and metrics only for
    # benchmark scoring. Neither participates in the frozen forward pass.
    BaseModel._get_t2m_evaluator = lambda self, _cfg: None
    MLD.configure_metrics = lambda self: None
    model = MLD(cfg, InferenceData()).to(args.device).eval().requires_grad_(False)
    incompatible = model.load_state_dict(state, strict=False)
    required_prefixes = ("text_encoder.", "vae.", "denoiser.")
    missing_required = [k for k in incompatible.missing_keys if k.startswith(required_prefixes)]
    unexpected_required = [k for k in incompatible.unexpected_keys if k.startswith(required_prefixes)]
    if missing_required or unexpected_required:
        raise ValueError(f"generative weights mismatch: {missing_required[:8]} / {unexpected_required[:8]}")
    # Current public SentenceT5 safetensors are half precision while this
    # checkpoint's denoiser is float32. Keep frozen inference in float32.
    model.text_encoder.float()
    with torch.no_grad():
        joints = model({"text": [args.prompt], "length": [args.frames]})[0][0].cpu().numpy()
    if joints.shape != (args.frames, 22, 3) or not np.isfinite(joints).all():
        raise ValueError(f"invalid generated joints: {joints.shape}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, {"motion": joints.transpose(1, 2, 0)[None], "fps": 20.0, "text": [args.prompt]})
    report = {
        "source": "https://github.com/Dai-Wenxun/MotionLCM",
        "source_commit": "81c06368c17b056713deef2e9f6483f3172eea42",
        "checkpoint_sha256": checkpoint_sha256,
        "text_encoder_sha256": text_encoder_sha256,
        "prompt": args.prompt,
        "frames": args.frames,
        "fps": 20.0,
        "seed": args.seed,
        "device": args.device,
        "shape": list(joints.shape),
        "motion_sha256": sha256(args.output),
        "missing_evaluator_keys": len(incompatible.missing_keys),
        "unexpected_evaluator_keys": len(incompatible.unexpected_keys),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
