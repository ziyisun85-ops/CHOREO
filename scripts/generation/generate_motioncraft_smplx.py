"""Generate a frozen MotionCraft T2M SMPL-X sample without body-model rendering.

The output is a human-motion candidate. It is not a G1 SkillMotion admission.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import types

import numpy as np


DEFAULT_REPO = Path(
    "external/motion_sources/generation_models/motioncraft/upstream"
)
DEFAULT_CHECKPOINT = Path(
    "external/motion_sources/generation_models/motioncraft/checkpoints/t2m_epoch_12_fast.pth"
)
CONFIG = "configs/stmogen/T2M_motionx_align_Finedance_Beats2_face_no_loss_0_125b.py"
EXPECTED_CHECKPOINT_BYTES = 2_173_849_519


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--text", default="a person raises their right hand above their head")
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check-resources", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    checkpoint = args.checkpoint.resolve()
    stats = repo / "data/datasets/motionx"
    required = [repo / CONFIG, stats / "humanml3d_align_mean.npy",
                stats / "humanml3d_align_std.npy", checkpoint]
    missing = [str(path) for path in required if not path.is_file()]
    if checkpoint.is_file() and checkpoint.stat().st_size != EXPECTED_CHECKPOINT_BYTES:
        missing.append(f"{checkpoint}: incomplete checkpoint")
    if missing:
        print(json.dumps({"status": "resource_pending", "missing": missing}, indent=2))
        raise SystemExit(2)
    if not 64 <= args.frames <= 196:
        parser.error("MotionCraft MotionX T2M requires 64..196 frames")
    mean = np.load(required[1])
    std = np.load(required[2])
    if mean.shape != (322,) or std.shape != (322,):
        raise RuntimeError("unexpected MotionCraft MotionX statistics shape")
    if args.check_resources:
        print(json.dumps({"status": "ready", "checkpoint_bytes": checkpoint.stat().st_size,
                          "stats_shape": list(mean.shape)}, indent=2))
        return

    # The official MotionDiffusion constructor instantiates an unused SMPL-X
    # skeleton from a private absolute path. Keep inference and its weights
    # unchanged, and prevent accidental use of this preflight-only placeholder.
    vis = types.ModuleType("mogen.models.utils.vis")

    class UnavailableSkeleton:
        def __init__(self, **_kwargs):
            pass

        def __getattr__(self, name: str):
            raise RuntimeError(f"SMPL-X body skeleton unavailable: {name}")

    vis.SMPLX_Skeleton = UnavailableSkeleton
    sys.modules["mogen.models.utils.vis"] = vis
    sys.path.insert(0, str(repo))
    sys.path.append(str(
        Path(__file__).resolve().parents[2]
        / "external_baselines/environments/gvhmr_310/lib/python3.10/site-packages"
    ))
    import torch
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from scipy.ndimage import gaussian_filter
    from mogen.models import build_architecture

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    config = Config.fromfile(str(repo / CONFIG))
    config.model["opt"] = argparse.Namespace(
        same_overlap_noisy=False, overlap_len=0, addBlend=True,
        no_repaint=False, no_resample=False, timestep_respacing="ddim1000",
        jump_length=3, jump_n_sample=5,
    )
    model = build_architecture(config.model)
    load_checkpoint(model, str(checkpoint), map_location="cpu")
    model = model.to(args.device).eval()
    motion = torch.zeros(1, args.frames, 322, device=args.device)
    motion_mask = torch.ones(1, args.frames, device=args.device)
    motion_length = torch.tensor([args.frames], device=args.device)
    with torch.no_grad():
        result = model(
            motion=motion, motion_mask=motion_mask,
            motion_length=motion_length, num_intervals=1,
            motion_metas=[{"text": args.text}], inference_kwargs={},
        )
    raw = result[0]["pred_motion"][:args.frames].detach().cpu().numpy()
    if raw.shape != (args.frames, 322) or not np.isfinite(raw).all():
        raise RuntimeError(f"invalid generated feature array: {raw.shape}")
    features = raw * std + mean

    # Same feature-to-SMPL-X layout and temporal filtering as upstream
    # tools/visualize.py, without its licensed body-model renderer.
    poses = np.zeros((args.frames, 165), dtype=np.float32)
    poses[:, :66] = features[:, :66]
    poses[:, 66:69] = features[:, 156:159]
    poses[:, 75:165] = features[:, 66:156]
    trans = np.asarray(features[:, 309:312], dtype=np.float32)
    expressions = np.asarray(features[:, 209:309], dtype=np.float32)
    for array, sigma in ((poses, 3.5), (trans, 3.0), (expressions, 2.0)):
        for column in range(array.shape[1]):
            array[:, column] = gaussian_filter(array[:, column], sigma=sigma, mode="nearest")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = args.output_dir / "motioncraft_features_322.npy"
    smplx_path = args.output_dir / "motioncraft_smplx.npz"
    np.save(feature_path, features.astype(np.float32))
    np.savez_compressed(
        smplx_path, betas=np.zeros(300, dtype=np.float32),
        poses=poses, pose_body=poses[:, 3:66], root_orient=poses[:, :3],
        expressions=expressions, trans=trans, model="smplx2020",
        gender="neutral", mocap_frame_rate=30,
    )
    report = {
        "status": "generated_human_motion_only", "official_repo": str(repo),
        "official_commit": "a72b1327b5ffefa4f1a9e3ffa2427b9b83f840f9",
        "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
        "mean_sha256": file_sha256(required[1]), "std_sha256": file_sha256(required[2]),
        "prompt": args.text, "seed": args.seed, "frames": args.frames,
        "fps": 30, "representation": "SMPL-X 322D", "device": args.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "feature_path": str(feature_path), "feature_sha256": file_sha256(feature_path),
        "smplx_path": str(smplx_path), "smplx_sha256": file_sha256(smplx_path),
        "g1_retargeted": False, "mainline_tested": False,
    }
    (args.output_dir / "generation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
