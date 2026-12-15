"""Generate Kimodo-G1-SEED motion as canonical GMT G1 qpos NPZ."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
KIMODO_ROOT = REPO_ROOT / "external/motion_sources/diffusion_models/kimodo/repo"
CHECKPOINT_DIR = REPO_ROOT / "external/motion_sources/diffusion_models/kimodo/checkpoints"
MODEL_NAME = "Kimodo-G1-SEED-v1"
UPSTREAM_REVISION = "e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954"
MODEL_REVISION = "5e6f2c7e18c2ab834c8d7983b9dcce701e5c6097"
MODEL_HASHES = {
    "config.yaml": "73b550ba606d69847725ee257d5d99fa5cd56bd8bac320dbe5c2a49f0873846c",
    "model.safetensors": "1a99c6671aa5e0a0af242b84dc2fc397686a2ca418a15a0fb9f38096dab884a0",
    "stats/motion/body/mean.npy": "185564a7246ee03d7a7aa2a16b3c7e49cffd5a858f637ab2b8fa04574f18d29b",
    "stats/motion/body/std.npy": "5df7b200de9bdb0d92cf23cd1426d2ded6c7688d1dcb6e403c3886f1d130f59e",
    "stats/motion/global_root/mean.npy": "c292f97ed86266332abdbb7e98d464eb91115a4ec1def3c87aa9362ae483b062",
    "stats/motion/global_root/std.npy": "691f1ada7ac34f4854d8d5920cafb26fd22f1d5fb9dbc331030292eb6675c6eb",
    "stats/motion/local_root/mean.npy": "b0aab16477bd39f03934bb930786526563b6e5955d1ee0b2face7d1e2c04bba8",
    "stats/motion/local_root/std.npy": "9b8f34564fda07cffb5689b2f509b6864b4031a764ca53bfa149ce8487495c62",
}
TEXT_ENCODER_REVISIONS = {
    "meta-llama/Meta-Llama-3-8B-Instruct": "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
    "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp": "31474e395ada192e8ed1586db6be79fb3b70c9c0",
    "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised": "baa8ebf04a1c2500e61288e7dad65e8ae42601a7",
}
TEXT_ENCODER_FILES = {
    "meta-llama/Meta-Llama-3-8B-Instruct": (
        "config.json",
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
    ),
    "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp": ("adapter_config.json", "adapter_model.safetensors"),
    "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised": ("adapter_config.json", "adapter_model.safetensors"),
}
if str(KIMODO_ROOT) not in sys.path:
    sys.path.insert(0, str(KIMODO_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _optional_int(value: str) -> int | None:
    return int(value) if str(value).strip() else None


def _optional_float(value: str) -> float | None:
    return float(value) if str(value).strip() else None


def _cycle_crop(qpos: np.ndarray, count: int) -> tuple[np.ndarray, int]:
    dof = qpos[:, 7:]
    if qpos.shape[0] < 3:
        return qpos, 0
    index = int(np.argmax(np.ptp(dof, axis=0)))
    signal = dof[:, index]
    prominence = max(0.05, 0.2 * float(np.ptp(signal)))
    peaks = np.flatnonzero(
        (signal[1:-1] > signal[:-2])
        & (signal[1:-1] >= signal[2:])
        & (signal[1:-1] >= float(np.min(signal)) + prominence)
    ) + 1
    if peaks.size < count:
        return qpos, int(peaks.size)
    last_peak = int(peaks[count - 1])
    tail = signal[last_peak:]
    troughs = np.flatnonzero((tail[1:-1] < tail[:-2]) & (tail[1:-1] <= tail[2:])) + last_peak + 1
    end = int(troughs[0] + 1) if troughs.size else int(last_peak + 1)
    return qpos[:end], int(count)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--duration", required=True, type=float)
    parser.add_argument("--cycle-count", default="")
    parser.add_argument("--target-angle-deg", default="")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    args = parser.parse_args()

    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be positive and finite")
    revision = subprocess.check_output(
        ["git", "-C", str(KIMODO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != UPSTREAM_REVISION:
        raise RuntimeError(f"Kimodo revision mismatch: {revision} != {UPSTREAM_REVISION}")
    model_dir = CHECKPOINT_DIR / MODEL_NAME
    for name, expected in MODEL_HASHES.items():
        path = model_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Kimodo checkpoint resource required: {path}")
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"Kimodo checkpoint hash mismatch: {path}: {actual}")
    os.environ["CHECKPOINT_DIR"] = str(CHECKPOINT_DIR)
    os.environ["HF_HOME"] = str(CHECKPOINT_DIR.parent / "hf_cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TEXT_ENCODER_MODE"] = "local"
    os.environ.pop("TEXT_ENCODERS_DIR", None)

    from huggingface_hub import snapshot_download

    for repo_id, expected_revision in TEXT_ENCODER_REVISIONS.items():
        try:
            snapshot = snapshot_download(repo_id=repo_id, local_files_only=True)
        except Exception:
            print(f"KIMODO_RESOURCE_BLOCKED: text encoder missing from local cache: {repo_id}", file=sys.stderr)
            return 3
        if Path(snapshot).name != expected_revision:
            print(f"KIMODO_RESOURCE_BLOCKED: text encoder revision mismatch: {repo_id}", file=sys.stderr)
            return 3
        missing = [name for name in TEXT_ENCODER_FILES[repo_id] if not (Path(snapshot) / name).is_file()]
        if missing:
            print(f"KIMODO_RESOURCE_BLOCKED: text encoder files missing: {repo_id}: {missing}", file=sys.stderr)
            return 3

    import torch

    from kimodo import load_model
    from kimodo.exports.mujoco import MujocoQposConverter
    from kimodo.tools import seed_everything

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    seed_everything(args.seed)
    model, resolved = load_model(
        MODEL_NAME, device=device, default_family="Kimodo", return_resolved_name=True
    )
    frames = int(round(args.duration * float(model.fps)))
    if frames < 2:
        raise ValueError(f"Kimodo requires at least two frames, got {frames}")
    output = model(
        [args.text.rstrip(".") + "."],
        [frames],
        constraint_lst=[],
        num_denoising_steps=args.diffusion_steps,
        num_samples=1,
        multi_prompt=True,
        num_transition_frames=5,
        post_processing=False,
        return_numpy=True,
    )
    # The official converter owns Kimodo/G1 axes, rest offsets, and joint limits.
    converter = MujocoQposConverter(model.skeleton)
    converter_joint_order = [
        name.replace("_skel", "_joint")
        for name in converter._mujoco_joint_including_root_list[1:]
    ]
    tracker = yaml.safe_load((REPO_ROOT / "configs/trackers/gmt_g1.yaml").read_text())
    tracker_joint_order = tracker["native_joint_names"]
    if (
        len(converter_joint_order) != 29
        or len(set(tracker_joint_order)) != 23
        or not set(tracker_joint_order) <= set(converter_joint_order)
    ):
        raise ValueError("Kimodo G1 joint order differs from CHOREO GMT joint order")
    joint_indices = [converter_joint_order.index(name) for name in tracker_joint_order]
    full = converter.dict_to_qpos(
        output, device=device, root_quat_w_first=False, numpy=True
    )
    full = np.asarray(full[0] if full.ndim == 3 else full, dtype=np.float32)
    if full.ndim != 2 or full.shape[1] != 36 or not np.all(np.isfinite(full)):
        raise ValueError(f"Kimodo G1 qpos must be finite (T, 36), got {full.shape}")
    qpos = np.concatenate(
        [full[:, :7], full[:, 7:][:, joint_indices]], axis=1
    ).astype(np.float32)
    requested_cycles = _optional_int(args.cycle_count)
    detected_cycles = None
    if requested_cycles is not None:
        qpos, detected_cycles = _cycle_crop(qpos, requested_cycles)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        qpos=qpos,
        fps=np.float32(model.fps),
        robot=np.array("g1"),
        joint_order=np.array("gmt_g1_23"),
        prompt=np.array(args.text),
        model=np.array(resolved),
        seed=np.int64(args.seed),
        synthetic_fixture=np.array(False),
        detected_cycles=np.int64(detected_cycles if detected_cycles is not None else -1),
        requested_target_angle_deg=np.float32(
            _optional_float(args.target_angle_deg) or 0.0
        ),
        upstream_revision=np.array(UPSTREAM_REVISION),
        checkpoint_sha256=np.array(MODEL_HASHES["model.safetensors"]),
        model_revision=np.array(MODEL_REVISION),
    )
    print(f"saved real {resolved} qpos {qpos.shape} -> {args.out}")
    return 0


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
