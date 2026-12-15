"""Run frozen official MoGeFlow inference and export its real 22-joint motion."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


CHECKPOINT_SHA256 = "be2e8c2312a3fccbaceb8b8de8c108e3a1ac234f5c66f8b30b525d82bf12d206"
VQ_SHA256 = "b42a4c6f2d06274cbbf594af3cd12db37309edb9be7fb3a1ef15b2681d1105a5"


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--clip-weights", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-resources", action="store_true")
    args = parser.parse_args()
    if (args.frames is None) == (args.duration is None):
        parser.error("provide exactly one of --frames and --duration")
    frames = args.frames if args.frames is not None else round(args.duration * 20)
    frames = max(40, min(196, (frames // 4) * 4))
    files = {
        "checkpoint": args.artifact / "codeflow/codeflow_hml3d_best_top3_ema.pt",
        "vq": args.artifact / "rvq/part_vq_hml3d_overlap_best_top3.pth",
        "partition": args.artifact / "rvq/skeleton_partition.json",
        "mean": args.artifact / "stats/mean.npy",
        "std": args.artifact / "stats/std.npy",
        "clip": args.clip_weights,
        "entrypoint": args.repo / "gen_codeflow_t2m.py",
    }
    absent = [name for name, path in files.items() if not path.is_file()]
    if absent:
        parser.error("missing model resources: " + ", ".join(absent))
    hashes = {name: digest(files[name]) for name in ("checkpoint", "vq", "partition", "mean", "std", "clip")}
    if hashes["checkpoint"] != CHECKPOINT_SHA256 or hashes["vq"] != VQ_SHA256:
        parser.error("checkpoint or tokenizer SHA256 differs from pinned official release")
    if args.check_resources:
        print(json.dumps({"files": {k: str(v) for k, v in files.items()}, "sha256": hashes}))
        return

    upstream_dir = args.output.parent / "upstream"
    if args.output.exists() or upstream_dir.exists():
        parser.error("trial output already exists; use a new output directory or resume without rerunning")
    # The upstream HumanML3D helpers still use NumPy's removed np.float alias.
    # Set it only in this isolated inference process; leave upstream files intact.
    compatibility = ("import numpy as np,runpy,sys; np.float=float; "
                     "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')")
    command = [sys.executable, "-c", compatibility, str(files["entrypoint"].resolve()),
               "--local_dir", str(args.artifact.resolve()),
               "--clip_path", str(args.clip_weights.resolve()),
               "--text_prompt", args.prompt, "--motion_length", str(frames),
               "--steps", str(args.steps), "--cond_scale", "6.0",
               "--seed", str(args.seed), "--device", args.device,
               "--output_dir", str(upstream_dir.resolve())]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(command, cwd=args.repo.resolve(), capture_output=True, text=True)
    (args.output.parent / "upstream.stdout.log").write_text(completed.stdout)
    (args.output.parent / "upstream.stderr.log").write_text(completed.stderr)
    if completed.returncode:
        raise RuntimeError(f"official inference failed (exit {completed.returncode}); see upstream.stderr.log")
    records = json.loads((upstream_dir / "results.json").read_text())["records"]
    if len(records) != 1:
        raise ValueError(f"expected one actual generated sample, got {len(records)}")
    joints = np.load(records[0]["joints"])
    if joints.shape != (frames, 22, 3) or not np.isfinite(joints).all():
        raise ValueError(f"invalid generated joints: {joints.shape}")
    from scipy.ndimage import gaussian_filter
    joints_smooth = gaussian_filter(joints, sigma=(2.5, 0, 0), mode="nearest")
    np.save(args.output, {"motion": joints_smooth.transpose(1, 2, 0)[None],
                          "fps": 20.0, "text": [args.prompt]})
    report = {"model": "MoGeFlow", "official_repository": "https://github.com/PengchengFang-cs/MoGeFlow",
              "checkpoint_sha256": hashes["checkpoint"], "tokenizer_sha256": hashes["vq"],
              "clip_sha256": hashes["clip"], "prompt": args.prompt, "seed": args.seed,
              "frames": frames, "fps": 20.0, "joints_shape": list(joints.shape),
              "upstream_joints_sha256": digest(Path(records[0]["joints"])),
              "postprocessing": "Gaussian temporal smoothing sigma=2.5 frames",
              "results_sha256": digest(args.output), "test_time_gradient_updates": 0}
    args.output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
