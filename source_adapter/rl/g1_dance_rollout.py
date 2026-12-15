"""Run the frozen G1 Dance Pipeline key-3 policy and return actual MuJoCo states."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from execution_runtime.g1_joints import G1_29_JOINT_NAMES
from source_adapter.rl.rl_policy_rollout import RLRolloutRecording


def rollout(config, request: dict, *, repo_root: Path, output_root: Path):
    root = Path(repo_root).resolve()
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    spec = config.raw["rollout"]
    if (config.dof, config.joint_order, config.fps, config.control_dt) != (29, "g1_29", 50.0, 0.02):
        raise ValueError("G1 Dance Pipeline profile requires native G1-29 at 50 Hz")
    if request.get("input_conditions") or float(request.get("requested_duration_s") or 0) != 8.0:
        raise ValueError("validated G1 Dance Pipeline profile accepts only the first 8 s of key 3")
    if int(request.get("seed", 42)) != 42:
        raise ValueError("validated G1 Dance Pipeline profile requires seed 42")
    for name, expected in [(config.policy_path, config.raw["policy"]["sha256"]),
                           (spec["reference_motion_path"], spec["reference_motion_sha256"]),
                           (config.model_path, spec["model_sha256"])]:
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"missing or changed frozen G1 Dance Pipeline resource: {path}")
    command = [str(root / spec["python"]), str(root / "source_adapter/rl/g1_dance_record.py"),
               "--key", "3", "--steps", "400", "--output", str(output)]
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"})
    (output / "recorder_command.json").write_text(json.dumps(command, indent=2) + "\n")
    proc = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    (output / "recorder.stdout.log").write_text(proc.stdout, encoding="utf-8")
    (output / "recorder.stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"G1 dance recorder exited {proc.returncode}; see {output}/recorder.stderr.log")
    report = json.loads((output / "policy_episode_summary.json").read_text())
    data = np.load(output / "policy_episode_raw.npz")
    if report["completed_steps"] != 400 or report["failure_category"] or report["min_root_height_m"] < 0.45:
        raise RuntimeError("G1 dance policy episode fell or terminated early")
    if data["joint_names"].tolist() != G1_29_JOINT_NAMES:
        raise ValueError("G1 dance joint names differ from CHOREO G1-29")
    qpos, qvel = data["qpos"].copy(), data["qvel"].copy()
    qpos[:, :2] -= qpos[0, :2]
    if qpos.shape != (400, 36) or qvel.shape != (400, 35) or not np.isfinite(qpos).all():
        raise ValueError("invalid G1 dance policy state recording")
    return RLRolloutRecording(qpos=qpos, qvel=qvel, fps=50.0), report
