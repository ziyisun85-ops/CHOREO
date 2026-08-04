"""Generate real Kimodo-G1-SEED motion as canonical GMT G1 qpos NPZ."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
KIMODO_ROOT = REPO_ROOT / "third_party/kimodo"
if str(KIMODO_ROOT) not in sys.path:
    sys.path.insert(0, str(KIMODO_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.qpos.lafan1_csv_clip import LAFAN1_G1_TO_GMT_23_INDICES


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

    from kimodo import load_model
    from kimodo.exports.mujoco import MujocoQposConverter
    from kimodo.tools import seed_everything

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    seed_everything(args.seed)
    model, resolved = load_model(
        "kimodo-g1-seed", device=device, default_family="Kimodo", return_resolved_name=True
    )
    frames = int(round(args.duration * float(model.fps)))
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
    full = MujocoQposConverter(model.skeleton).dict_to_qpos(
        output, device=device, root_quat_w_first=False, numpy=True
    )
    full = np.asarray(full[0] if full.ndim == 3 else full, dtype=np.float32)
    qpos = np.concatenate(
        [full[:, :7], full[:, 7:][:, LAFAN1_G1_TO_GMT_23_INDICES]], axis=1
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
        upstream_revision=np.array("1aece8c124d73d255ceff5086d983b844c9f4e94"),
    )
    print(f"saved real {resolved} qpos {qpos.shape} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
