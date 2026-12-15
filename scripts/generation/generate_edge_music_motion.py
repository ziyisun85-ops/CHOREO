"""Generate frozen EDGE dance samples from real music through Motius' EDGE port."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from motius.pipelines.edge import EDGEPipeline


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--music", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jukebox-cache", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()

    if args.seconds < 5.0:
        raise ValueError("EDGE requires at least five seconds of music")
    config = json.loads((args.checkpoint / "edge_config.json").read_text())
    conversion = json.loads((args.checkpoint / "conversion_report.json").read_text())
    official_hash = "28ca4ce167bb17c36869b4d021af8762a34c6df034002f61b3bc1c1d0b1b02c7"
    if conversion.get("source_sha256") != official_hash or config.get("official_checkpoint_sha256") != official_hash:
        raise ValueError("Converted checkpoint metadata does not name the expected official EDGE hash")
    args.output.mkdir(parents=True, exist_ok=True)
    pipeline = EDGEPipeline.from_pretrained(str(args.checkpoint), device=args.device)
    for index, music in enumerate(args.music):
        key = sha256(f"EDGE|{digest(music)}|{args.seed + index}|{args.seconds}".encode()).hexdigest()[:16]
        output = args.output / f"{music.stem}_{key}.npz"
        metadata = output.with_suffix(".json")
        if output.is_file() and metadata.is_file():
            previous = json.loads(metadata.read_text())
            if previous.get("status") != "generated" or previous.get("output_sha256") != digest(output):
                raise ValueError(f"Existing EDGE output failed resume verification: {output}")
            print(json.dumps({"music": str(music), "status": "already_generated", "output": str(output)}, flush=True))
            continue
        try:
            sample = pipeline.infer_music_to_dance(
                music, max_seconds=args.seconds, seed=args.seed + index,
                jukebox_cache_dir=args.jukebox_cache,
            )
            joints = np.asarray(sample.joints, dtype=np.float32)
            if joints.ndim != 3 or joints.shape[1:] != (24, 3) or not np.isfinite(joints).all():
                raise ValueError(f"Invalid generated joints {joints.shape}")
            np.savez_compressed(
                output, joints=joints, edge_motion=sample.edge_motion,
                motion_135=sample.motion_135, contacts=sample.contacts,
                music_features=sample.music_features, fps=np.float32(sample.fps),
            )
            report = {
                "trial_key": key, "status": "generated", "music": str(music),
                "music_sha256": digest(music), "output": str(output),
                "output_sha256": digest(output), "seed": args.seed + index,
                "frames": len(joints), "fps": float(sample.fps),
                "native_representation": "EDGE-151 / SMPL-24 joints",
                "model_name": "EDGE", "model_type": "music-conditioned diffusion dance generator",
                "source_repository": "https://github.com/Stanford-TML/EDGE",
                "source_commit": "17c3428669ed6733edd9d8c66f7dc62060b8e46d",
                "official_checkpoint_sha256": official_hash,
                "converted_checkpoint_sha256": digest(args.checkpoint / "model.safetensors"),
                "motius_checkpoint_revision": "4d8440edeb35c6330c7a3997183fb2033f4cddf7",
                "device": str(pipeline.device), "test_time_gradient_updates": 0,
                "coordinate_system": "AIST++ Y-up metres",
            }
            metadata.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps(report, ensure_ascii=False), flush=True)
        except Exception as exc:
            report = {"trial_key": key, "status": "failed", "music": str(music),
                      "failure_class": "runtime_or_resource", "reason": f"{type(exc).__name__}: {exc}"}
            metadata.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps(report, ensure_ascii=False), flush=True)
            raise


if __name__ == "__main__":
    main()
