"""Generate one AnimateCanvas SMPL-22 motion for CHOREO's GMR source adapter."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "external/motion_sources/generation_models/animatecanvas/repo"
CHECKPOINT = ROOT / "external/motion_sources/generation_models/animatecanvas/hf_checkpoint"
EXPECTED_SHA256 = "33c98ff00f59d38091400651f1b8ebc956b2a09b4650b85626e7d8fac5156c19"
SOURCE_COMMIT = "e59d68184ab8cb7852f598d688183f62303ae45e"
CHECKPOINT_REVISION = "6ef7830c5872b747a938251958c588e5e291107e"


def digest(path: Path) -> str:
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--duration", required=True, type=float)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument(
        "--serialization-python",
        default=os.environ.get("CHOREO_NUMPY1_PYTHON", "${CONDA_ROOT}/envs/tangshengyi_env/bin/python"),
        help="CHOREO main Python with NumPy 1.x, for the MDM dict payload",
    )
    args = parser.parse_args()
    if args.duration <= 0 or args.steps < 1 or args.output.suffix != ".npy":
        parser.error("duration and steps must be positive; output must end in .npy")
    frames = max(8, int(round(args.duration * 30)))
    if frames > 360:
        parser.error("AnimateCanvas supports at most 360 frames")
    output = args.output.resolve()
    meta = output.with_suffix(".json")
    if output.exists() or meta.exists():
        raise FileExistsError(f"preserving existing generated trial: {output}")
    weights = CHECKPOINT / "motion_transformer.safetensors"
    if not weights.is_file() or digest(weights) != EXPECTED_SHA256:
        raise RuntimeError("AnimateCanvas official checkpoint SHA256 mismatch")
    if not (CHECKPOINT / "text_encoder/llm/config.json").is_file():
        raise FileNotFoundError("AnimateCanvas Qwen3 text encoder unavailable")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable")

    sys.path.insert(0, str(MODEL))
    from animatecanvas import load_pipeline

    torch.set_grad_enabled(False)
    pipeline = load_pipeline(str(CHECKPOINT), device=args.device, num_steps=args.steps, local_files_only=True)
    with torch.inference_mode():
        result = pipeline.infer_text_to_motion(args.prompt, num_frames=frames, seed=args.seed)
    joints = result["keypoints3d"].detach().cpu().numpy().astype(np.float32)
    if joints.ndim == 4 and joints.shape[0] == 1:
        joints = joints[0]
    if joints.shape != (frames, 22, 3) or not np.isfinite(joints).all():
        raise ValueError(f"invalid AnimateCanvas skeleton: {joints.shape}")

    output.parent.mkdir(parents=True, exist_ok=True)
    bridge = output.with_suffix(".bridge.npz")
    np.savez(bridge, motion=joints)
    pack = (
        "import numpy as np,sys; a=np.load(sys.argv[1])['motion']; "
        "a=np.transpose(a,(1,2,0))[None]; "
        "np.save(sys.argv[2], {'motion':a,'fps':30.0,'text':[sys.argv[3]],"
        "'lengths':[len(a)]}, allow_pickle=True)"
    )
    try:
        subprocess.run(
            [args.serialization_python, "-c", pack, str(bridge), str(output), args.prompt],
            check=True,
        )
    finally:
        bridge.unlink(missing_ok=True)
    row = {
        "trial_key": sha256(
            f"AnimateCanvas|{SOURCE_COMMIT}|{CHECKPOINT_REVISION}|{args.prompt}|{frames}|{args.seed}|{args.steps}".encode()
        ).hexdigest()[:16],
        "status": "generated",
        "prompt": args.prompt,
        "seed": args.seed,
        "frames": frames,
        "fps": 30.0,
        "joints": 22,
        "source_commit": SOURCE_COMMIT,
        "checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint_sha256": EXPECTED_SHA256,
        "raw": str(output),
        "raw_sha256": digest(output),
        "test_time_gradient_updates": 0,
    }
    meta.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
