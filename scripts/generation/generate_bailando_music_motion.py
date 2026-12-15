"""Generate frozen Bailando SMPL-24 dance candidates from music files."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from motius.pipelines.bailando import BailandoPipeline


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--music", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--frames", type=int, default=300)
    args = parser.parse_args()
    if args.frames < 8 or args.frames % 2:
        raise ValueError("frames must be even and at least 8")
    config = json.loads((args.checkpoint / "conversion_report.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    pipe = BailandoPipeline.from_pretrained(str(args.checkpoint), device=args.device)
    for index, music in enumerate(args.music):
        seed = args.seed + index
        music_hash = digest(music)
        key = sha256(f"Bailando|{music_hash}|{seed}|{args.frames}".encode()).hexdigest()[:16]
        output = args.output / f"{music.stem}_{key}.npz"
        status_path = output.with_suffix(".json")
        if output.is_file() and status_path.is_file():
            previous = json.loads(status_path.read_text())
            if previous.get("status") != "generated" or previous.get("output_sha256") != digest(output):
                raise ValueError(f"Existing Bailando output failed resume verification: {output}")
            print(json.dumps({"music": str(music), "status": "already_generated", "output": str(output)}), flush=True)
            continue
        try:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            result = pipe.infer_music_to_dance(music, max_frames=args.frames)
            joints = np.asarray(result.joints[0], dtype=np.float32)
            if joints.shape != (args.frames, 24, 3) or not np.isfinite(joints).all():
                raise ValueError(f"Invalid Bailando joints: {joints.shape}")
            if float(result.fps) != 60.0:
                raise ValueError(f"Unexpected Bailando FPS: {result.fps}")
            np.savez_compressed(
                output, joints=joints, model_motion=result.model_motion[0],
                codes_up=result.codes_up[0], codes_down=result.codes_down[0],
                music_features=result.music_features[0], fps=np.float32(result.fps),
            )
            status = {
                "trial_key": key, "status": "generated", "music": str(music),
                "music_sha256": music_hash, "seed": seed, "output": str(output),
                "output_sha256": digest(output), "frames": len(joints),
                "fps": float(result.fps), "model_name": "Bailando",
                "model_type": "music-conditioned dance generation model",
                "official_repository": "https://github.com/lisiyao21/Bailando",
                "official_commit": "cc90b98bff81c9709570db413c9610c2562e27ca",
                "converted_checkpoint_revision": "0c30aee33b8d3998dff97887d563e57a5d229aab",
                "vqvae_sha256": digest(args.checkpoint / "vqvae.safetensors"),
                "gpt_sha256": digest(args.checkpoint / "gpt.safetensors"),
                "converter_provenance": config.get("provenance", {}), "device": str(pipe.device),
                "initial_codes": [423, 12], "test_time_gradient_updates": 0,
                "coordinate_system": "AIST++ Y-up metres",
            }
            status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps(status, ensure_ascii=False), flush=True)
        except Exception as exc:
            status = {"trial_key": key, "status": "failed", "music": str(music),
                      "failure_class": "runtime_or_resource", "reason": f"{type(exc).__name__}: {exc}"}
            status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps(status, ensure_ascii=False), flush=True)
            raise


if __name__ == "__main__":
    main()
