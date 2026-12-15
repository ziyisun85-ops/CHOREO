"""Generate one G1 motion from a verified, released ECHO-G text condition."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_SHA256 = "723a2056e4e43b2d1b55681a3604bbd13b076934f6ce159c35ade2df5329d5b7"
MANIFEST_SHA256 = "81e0b1197821f9014d147c8d17970ac9143a7d7f72c529d74e891a944d692b01"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--condition-dir", type=Path, required=True)
    parser.add_argument("--condition-manifest", type=Path, required=True)
    parser.add_argument("--lengths-csv", type=Path, required=True)
    parser.add_argument("--stem", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.seed not in (0, 1):
        raise ValueError("only the tested ECHO-G seeds 0 and 1 are enabled")
    if not args.stem.isascii() or not all(c.isalnum() or c == "_" for c in args.stem):
        raise ValueError("invalid condition stem")
    if sha256(args.checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("ECHO-G checkpoint differs from the official pinned file")
    if sha256(args.condition_manifest.read_bytes()).hexdigest() != MANIFEST_SHA256:
        raise ValueError("ECHO-G condition manifest differs from the official pinned file")
    if not (args.condition_dir / f"{args.stem}.pt").is_file():
        raise FileNotFoundError(f"released condition is missing: {args.stem}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem_list = args.output_dir / "selected_stem.txt"
    stem_list.write_text(args.stem + "\n", encoding="utf-8")
    upstream = ROOT / "external/motion_sources/generation_models/echo_g"
    inference_dir = args.output_dir / "inference"
    commands = [
        [
            str(Path(sys.executable).parent / "echo-g-infer"), "--checkpoint", str(args.checkpoint),
            "--config", str(upstream / "configs/sgdit_text_only.yaml"),
            "--condition-dir", str(args.condition_dir),
            "--condition-manifest", str(args.condition_manifest),
            "--condition-manifest-sha256", MANIFEST_SHA256,
            "--lengths-csv", str(args.lengths_csv),
            "--stem-list", str(stem_list), "--output-dir", str(inference_dir),
            "--device", args.device, "--seeds", str(args.seed),
            "--batch-size", "1", "--num-workers", "0",
        ],
        [
            sys.executable, str(ROOT / "scripts/generation/convert_echo_g_g1_motion.py"),
            "--input", str(inference_dir / f"seed_{args.seed:03d}" / f"{args.stem}.pt"),
            "--out", str(args.output_dir / "results.npz"),
        ],
    ]
    for index, command in enumerate(commands):
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        (args.output_dir / f"step_{index}.stdout.log").write_text(result.stdout, encoding="utf-8")
        (args.output_dir / f"step_{index}.stderr.log").write_text(result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"ECHO-G step {index} failed with exit {result.returncode}: {result.stderr[-1000:]}")
    print(args.output_dir / "results.npz")


if __name__ == "__main__":
    main()
