"""Generate one DART sample using a disclosed neutral-SMPL-X body surrogate."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/dart_g1_mainline_20261025_v2"
sys.path.insert(0, str(OUT / "isolated_deps"))
import numpy as np
import torch

MOTIUS = ROOT / "external/motion_sources/generation_models/motius_hymotion/repo"
NETWORK = OUT / "network_py311"
CLIP_SOURCE = ROOT / "external/motion_sources/diffusion_models/mdm/clip_repo"
ARTIFACT = ROOT / "external/motion_sources/generation_models/dart/hf_checkpoint"
BODY = OUT / "body_model_neutral"
CASES = {
    "walk_forward": ("a person walks forward", 80, 20261025),
    "wave_right": ("a person stands and waves the right hand", 80, 20261026),
    "turn_left": ("a person turns left while walking", 80, 20261027),
    "sidestep_right": ("a person takes a side step to the right", 80, 20261028),
    "walk_and_wave": ("a person walks forward and waves the right hand", 80, 20261029),
    "crouch_stand": ("a person crouches down and stands up", 80, 20261030),
    "kick_right": ("a person kicks with the right foot", 80, 20261031),
}
EXPECTED = {
    "clip.safetensors": "431adb635d7a35aaaf5b70acf8738712c6f9ae30d08e17698c6f505c9a686fb8",
    "mld_denoiser/smplh_hml3d_2_8_4/checkpoint_300000.pt": "9a3acd0a0fdadff64ff9fad41a94cc2911316169a7bb80c69a97e6934ae73528",
    "mvae/mvae_smplh_hml3d_2_8_4/checkpoint_200000.pt": "3db8211c2f83007a242c8d75c63c8618a88354439bd55816bb5b376d5a0e7261",
}


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--prompt")
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.case:
        case = args.case
        prompt, frames, seed = CASES[case]
        path = args.output or OUT / "raw" / f"{case}.npy"
    else:
        if not args.prompt or not args.output:
            parser.error("--prompt and --output are required without --case")
        case = "custom"
        prompt, frames, seed = args.prompt, max(8, int(round(args.duration * 20))), args.seed
        path = args.output
    if path.suffix != ".npy":
        parser.error("--output must end in .npy")
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = path.with_suffix(".json")
    if path.exists() or meta.exists():
        raise FileExistsError(f"preserving existing trial: {case}")
    missing = [name for name, expected in EXPECTED.items()
               if not (ARTIFACT / name).is_file() or digest(ARTIFACT / name) != expected]
    if missing:
        raise RuntimeError(f"DART artifact incomplete or hash mismatch: {missing}")
    body_path = BODY / "smplx/SMPLX_NEUTRAL.npz"
    if not body_path.is_file():
        raise FileNotFoundError(f"neutral SMPL-X body model missing: {body_path}")
    if digest(body_path) != "bdf06146e27d92022fe5dadad3b9203373f6879eca8e4d8235359ee3ec6a5a74":
        raise ValueError("neutral SMPL-X body model hash mismatch")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable")

    sys.path.insert(0, str(MOTIUS))
    sys.path.insert(0, str(CLIP_SOURCE))
    sys.path.insert(0, str(NETWORK))
    import smplx
    from utils import smpl_utils
    from motius.models.dart import bundle as dart_bundle

    dart_bundle._NETWORK_DIR = NETWORK
    DARTBundle = dart_bundle.DARTBundle

    def neutral_body(_model_type, _gender, _ext):
        return smplx.build_layer(str(BODY), model_type="smplx", gender="neutral",
                                 ext="npz", num_pca_comps=12)

    smpl_utils._build_body_model = neutral_body
    smpl_utils._BODY_MODEL_CACHE.clear()
    torch.set_grad_enabled(False)
    bundle = DARTBundle.from_pretrained(str(ARTIFACT), device=args.device, guidance_param=5.0)
    seq = bundle.generate_smpl_sequences([prompt], [frames], seed=seed)[0]
    joints = seq["joints"].detach().cpu().numpy().astype(np.float32)
    if joints.shape != (frames, 22, 3) or not np.isfinite(joints).all():
        raise ValueError(f"invalid DART joints: {joints.shape}")
    # Motius' DART-to-HumanML3D axis mapping: x'=-x, y'=z, z'=y.
    humanml_joints = joints[..., [0, 2, 1]].copy()
    humanml_joints[..., 0] *= -1.0
    np.save(path, {"motion": humanml_joints, "fps": 20.0,
                   "text": [prompt], "lengths": [frames]}, allow_pickle=True)
    row = {
        "trial_key": sha256(f"DART|58b3526|{case}|{prompt}|{frames}|{seed}|neutral_smplx".encode()).hexdigest()[:16],
        "status": "generated", "case": case, "prompt": prompt, "seed": seed,
        "frames": frames, "fps": 20.0, "joints": 22,
        "source_repository": "https://github.com/zkf1997/DART",
        "source_commit": "bb67ae1ed6ce051080468bf15bc6e54a6c3f8417",
        "motius_checkpoint_revision": "58b3526c76fc8f9c05ae8309eeb563a3753671a2",
        "checkpoint_sha256": EXPECTED,
        "body_model": "user_supplied_smplx_neutral_surrogate_for_smplh_runtime",
        "body_model_sha256": digest(body_path),
        "official_smplh_body_used": False, "test_time_gradient_updates": 0,
        "raw": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "raw_sha256": digest(path),
    }
    meta.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
    with (OUT / "raw_trials.jsonl").open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
