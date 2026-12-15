"""Frozen official MotionDiffuse inference to CHOREO's HumanML3D bridge format."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import types

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--clip-weights", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-sha256", default="60a8b95aa5d190a95a6b3c20515301f72d70646b7a0d7f927c7167b968fa1222")
    parser.add_argument("--check-environment", action="store_true")
    args = parser.parse_args()
    if args.duration is not None:
        args.frames = round(args.duration * 20)
    if not 20 <= args.frames <= 196:
        parser.error("frames must be 20..196")
    if not args.clip_weights.is_file():
        parser.error("CLIP weights are missing")
    ckpt = args.checkpoint_root / "t2m" / "t2m_motiondiffuse" / "model" / "latest.tar"
    if not args.check_environment:
        if not ckpt.is_file() or sha256(ckpt) != args.expected_checkpoint_sha256:
            parser.error("MotionDiffuse checkpoint is absent or fails its fixed SHA256")

    import torch

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("requested CUDA device is unavailable")
    device = torch.device(args.device)

    # These NumPy aliases and MMCV's distributed helper are needed by 2022
    # upstream imports, even though neither is used during frozen inference.
    np.float = float  # type: ignore[attr-defined]
    np.int = int  # type: ignore[attr-defined]
    mmcv = types.ModuleType("mmcv")
    mmcv_runner = types.ModuleType("mmcv.runner")
    mmcv_utils = types.ModuleType("mmcv.utils")
    mmcv_runner.get_dist_info = lambda: (0, 1)
    mmcv_utils.Registry = type("UnusedTrainingRegistry", (), {})
    mmcv_utils.build_from_cfg = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("MMCV training registry is unavailable in frozen inference")
    )
    mmcv.runner = mmcv_runner
    mmcv.utils = mmcv_utils
    sys.modules.setdefault("mmcv", mmcv)
    sys.modules.setdefault("mmcv.runner", mmcv_runner)
    sys.modules.setdefault("mmcv.utils", mmcv_utils)

    sys.path.insert(0, str(args.repo / "text2motion"))
    import clip

    original_clip_load = clip.load

    def load_local_clip(name, *positional, **keywords):
        if name != "ViT-B/32":
            raise ValueError(f"unexpected CLIP model: {name}")
        return original_clip_load(str(args.clip_weights), *positional, **keywords)

    clip.load = load_local_clip
    from models import MotionTransformer
    from trainers import DDPMTrainer
    from utils.get_opt import get_opt
    from utils.motion_process import recover_from_ric
    from utils.utils import motion_temporal_filter

    opt_file = args.checkpoint_root / "t2m" / "t2m_motiondiffuse" / "opt.txt"
    opt = get_opt(str(opt_file), device)
    opt.checkpoints_dir = str(args.checkpoint_root)
    opt.save_root = str(args.checkpoint_root / "t2m" / "t2m_motiondiffuse")
    opt.model_dir = str(Path(opt.save_root) / "model")
    opt.meta_dir = str(Path(opt.save_root) / "meta")
    opt.do_denoise = True
    assert opt.dataset_name == "t2m" and opt.dim_pose == 263 and opt.joints_num == 22
    mean = np.load(Path(opt.meta_dir) / "mean.npy")
    std = np.load(Path(opt.meta_dir) / "std.npy")
    encoder = MotionTransformer(
        input_feats=opt.dim_pose,
        num_frames=opt.max_motion_length,
        num_layers=opt.num_layers,
        latent_dim=opt.latent_dim,
        no_clip=opt.no_clip,
        no_eff=opt.no_eff,
    ).to(device)
    if args.check_environment:
        print(json.dumps({"environment_imports": "passed", "model_constructed": True, "parameters": sum(p.numel() for p in encoder.parameters()), "torch": torch.__version__}))
        return
    trainer = DDPMTrainer(opt, encoder)
    # The checkpoint comes from the author's Space and is hash-checked below.
    original_torch_load = torch.load

    def trusted_checkpoint_load(*positional, **keywords):
        keywords.setdefault("weights_only", False)
        return original_torch_load(*positional, **keywords)

    torch.load = trusted_checkpoint_load
    try:
        trainer.load(str(ckpt))
    finally:
        torch.load = original_torch_load
    trainer.eval_mode()
    with torch.no_grad():
        encoded = trainer.generate([args.prompt], torch.LongTensor([args.frames]).to(device), 263)[0]
        features = encoded.cpu().numpy() * std + mean
        joints = recover_from_ric(torch.from_numpy(features).float(), 22).numpy()
        joints = motion_temporal_filter(joints, sigma=1)
    if joints.shape != (args.frames, 22, 3) or not np.isfinite(joints).all():
        raise ValueError(f"invalid generated motion: {joints.shape}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Match the existing MDMHumanML3DParser contract: batch, joint, xyz, time.
    np.save(args.output, {"motion": joints.transpose(1, 2, 0)[None], "fps": 20.0, "text": [args.prompt]})
    report = {
        "source": "https://github.com/MotrixLab/MotionDiffuse",
        "source_commit": "aba848edd22133919ca96b67f4908399c67685b1",
        "checkpoint_sha256": sha256(ckpt),
        "clip_sha256": sha256(args.clip_weights),
        "prompt": args.prompt,
        "frames": args.frames,
        "seed": args.seed,
        "device": str(device),
        "shape": list(joints.shape),
        "serialized_shape": [1, 22, 3, args.frames],
        "fps": 20.0,
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
