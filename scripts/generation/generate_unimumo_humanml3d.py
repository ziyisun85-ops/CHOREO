"""Run frozen UniMuMo text/music-to-motion inference and export HumanML3D joints."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.io import wavfile
import torch


SHARDS = {
    "core-00001-of-00002.safetensors": "b5e3019652f148bee3c73611c5576a51d91f9e61153af8f8464ec45cb2ea1683",
    "core-00002-of-00002.safetensors": "4cc59c2038d73471ba7443aa2a92e4fd8facc1cf9041f5c3971db70014f1fa07",
    "text_encoder/model.safetensors": "095878c81d21f17d235e1b4aa20e9595289177e2658ef4dcec69fa5aa3b07ca2",
    "audio_codec/model.safetensors": "faf2bf67766b859f3812ff1d4f5073c1359be3191bbc49d7420a7fd179a1396f",
    "captioner/model.safetensors": "12e8f876e872ee84b8a0645da8d4eea2042b1bcee9f208cc99f0bfde383aef38",
}


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--music-prompt", default="")
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check-resources", action="store_true")
    args = parser.parse_args()
    if not 0 < args.duration <= 10:
        parser.error("duration must be in (0, 10] seconds")
    missing = [name for name in SHARDS if not (args.artifact / name).is_file()]
    if missing:
        parser.error(f"missing pinned UniMuMo resources: {missing}")
    hashes = {name: digest(args.artifact / name) for name in SHARDS}
    if any(hashes[name] != expected for name, expected in SHARDS.items()):
        parser.error("UniMuMo checkpoint shard SHA256 mismatch")
    if args.check_resources:
        print(json.dumps({"artifact": str(args.artifact), "sha256": hashes}))
        return
    if args.output.exists() or (args.output.parent / "native_joints_60fps.npy").exists():
        parser.error("output already exists; use a fresh directory or resume without rerunning")

    from motius.pipelines.unimumo import UniMuMoPipeline
    torch.set_num_threads(4)
    pipeline = UniMuMoPipeline.from_pretrained(
        str(args.artifact), bundle_kwargs={"local_files_only": True}, device=args.device)
    result = pipeline.infer_text_to_music_motion(
        music_prompt=args.music_prompt, motion_prompt=args.prompt,
        duration_seconds=args.duration, guidance_scale=4.0,
        temperature=1.0, top_k=250, seed=args.seed)
    native_joints = np.asarray(result.joints, dtype=np.float32)
    native_motion = np.asarray(result.motion, dtype=np.float32)
    if float(result.motion_fps) != 60 or native_joints.ndim != 3 or native_joints.shape[1:] != (22, 3):
        raise ValueError(f"unexpected UniMuMo output: {native_joints.shape}, {result.motion_fps} FPS")
    if native_motion.shape != (len(native_joints), 263) or not np.isfinite(native_joints).all():
        raise ValueError(f"invalid generated motion: {native_motion.shape}")
    joints20 = gaussian_filter(native_joints[1::3], sigma=(2.5, 0, 0), mode="nearest")
    if len(joints20) < 40:
        raise ValueError(f"too few frames: {len(joints20)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output.parent / "native_joints_60fps.npy", native_joints)
    np.save(args.output.parent / "native_motion_60fps.npy", native_motion)
    np.save(args.output.parent / "motion_codes.npy", result.motion_codes)
    if result.waveform is not None:
        audio = np.clip(np.asarray(result.waveform), -1.0, 1.0)
        wavfile.write(args.output.parent / "generated_music.wav", int(result.sample_rate),
                      (audio * 32767).astype(np.int16))
    np.save(args.output, {"motion": joints20.transpose(1, 2, 0)[None],
                          "fps": 20.0, "text": [args.prompt]})
    report = {"model": "UniMuMo", "official_repository": "https://github.com/hanyangclarence/UniMuMo",
              "official_commit": "a75ddac791ff6806b5bd511d1ce887a1980e20d5",
              "inference_port": "https://github.com/ZeyuLing/Motius",
              "inference_port_commit": "8ace07573153067079358e6da34e4377bc951001",
              "checkpoint_revision": "74a855ba146dad96dc81e66595a6e286901172f6",
              "checkpoint_shards_sha256": hashes, "prompt": args.prompt,
              "music_prompt": args.music_prompt, "seed": args.seed,
              "native_frames": len(native_joints), "native_fps": 60.0,
              "human_joints_shape": list(joints20.shape), "human_fps": 20.0,
              "postprocessing": "phase-aligned 60-to-20 FPS extraction and Gaussian temporal smoothing sigma=2.5 frames",
              "results_sha256": digest(args.output), "test_time_gradient_updates": 0}
    args.output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
