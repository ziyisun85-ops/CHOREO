"""Reproduce the one validated MotionCraft text-to-G1 source sample.

The upstream model generates SMPL-X. This entrypoint exports an approximate
22-joint proxy for the existing GMR retarget route; only the fixed prompt and
seed have passed a G1 semantic and physical review.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
PROMPT = "a person squats down and stands up"
REFERENCE = ROOT / "outputs/momask_g1_mainline_20261023_v1/generated/results.npy"
CHECKPOINT = ROOT / "external/motion_sources/generation_models/motioncraft/checkpoints/t2m_epoch_12_fast_small.pth"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.prompt != PROMPT or args.seed != 42:
        parser.error("this admitted G1 source profile is verified only for the fixed squat prompt and seed 42")
    if not REFERENCE.is_file():
        raise SystemExit(f"proxy rest-pose reference missing: {REFERENCE}")
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    cuda_home = Path("/usr/local/cuda-12.1")
    if cuda_home.is_dir():
        env["CUDA_HOME"] = str(cuda_home)
        env["PATH"] = str(cuda_home / "bin") + os.pathsep + env.get("PATH", "")
    commands = [
        [sys.executable, str(ROOT / "scripts/generation/generate_motioncraft_smplx.py"),
         "--checkpoint", str(CHECKPOINT), "--output-dir", str(out.parent / "smplx"),
         "--text", args.prompt, "--frames", "90", "--seed", str(args.seed), "--device", "cuda:0"],
        [sys.executable, str(ROOT / "scripts/generation/convert_motioncraft_smplx_proxy22.py"),
         "--smplx", str(out.parent / "smplx/motioncraft_smplx.npz"),
         "--reference-joints", str(REFERENCE), "--out", str(out), "--text", args.prompt],
    ]
    for command in commands:
        completed = subprocess.run(command, cwd=ROOT, env=env, check=False)
        if completed.returncode:
            raise SystemExit(completed.returncode)
    (out.parent / "motioncraft_proxy_source.json").write_text(
        json.dumps({"model": "MotionCraft", "prompt": args.prompt, "seed": args.seed,
                    "upstream_frames": 90, "approved_retarget_window": [0, 66],
                    "proxy_geometry_exact_smplx": False, "output": str(out)}, indent=2) + "\n"
    )
    print(json.dumps({"status": "generated_proxy_human_motion", "output": str(out)}))


if __name__ == "__main__":
    main()
