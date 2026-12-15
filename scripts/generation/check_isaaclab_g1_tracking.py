"""Check whether a projected Isaac Lab G1 clip moves in frozen GMT/MuJoCo."""

import argparse
import json
from pathlib import Path

import numpy as np

from execution_runtime.robot_state import ReferenceFrames
from execution_runtime.tracker.gmt_runner import GMTTrackingRunner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with np.load(args.input, allow_pickle=False) as clip:
        qpos = np.asarray(clip["qpos"], dtype=np.float32)
        fps = float(clip["fps"])
    if qpos.ndim != 2 or qpos.shape[1] != 30:
        raise ValueError("expected GMT G1 qpos with 30 columns")
    reference = ReferenceFrames(
        fps=fps, root_pos=qpos[:, :3], root_rot=qpos[:, 3:7], dof_pos=qpos[:, 7:]
    )
    runner = GMTTrackingRunner(
        gmt_root=".", robot="g1", device="cpu",
        model_path="assets/robots/g1/g1.xml",
        policy_path="assets/trackers/gmt_g1/pretrained.pt",
        render=False,
    )
    runner.initialize()
    runner.reset_to_reference_frame(reference)
    initial = runner.get_robot_state().root_pos.copy()
    tracked = []

    def capture(**_kwargs):
        tracked.append(runner.get_robot_state().root_pos.copy())

    result = runner.track(reference, step_callback=capture, capture_step_trace=True)
    final = runner.get_robot_state().root_pos.copy()
    positions = np.asarray(tracked, dtype=np.float32)
    target_delta = qpos[-1, :2] - qpos[0, :2]
    actual_delta = final[:2] - initial[:2]
    report = {
        "tracker": "frozen GMT",
        "simulator": "Unitree G1 MuJoCo",
        "policy_frozen": True,
        "reference_frames": int(len(qpos)),
        "duration_s": float((len(qpos) - 1) / fps),
        "runner_success": bool(result.success),
        "runner_failed_reason": result.failed_reason,
        "initial_root_xyz_m": initial.tolist(),
        "final_root_xyz_m": final.tolist(),
        "reference_displacement_xy_m": target_delta.tolist(),
        "tracked_displacement_xy_m": actual_delta.tolist(),
        "reference_forward_m": float(target_delta[0]),
        "tracked_forward_m": float(actual_delta[0]),
        "forward_tracking_ratio": float(actual_delta[0] / target_delta[0]) if abs(target_delta[0]) > 1e-6 else None,
        "tracking_maje_rad": float(result.metrics.maje),
        "foot_sliding_m": float(result.metrics.foot_sliding),
        "tracked_root_path_xy_m": positions[:, :2].tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "tracked_root_path_xy_m"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
