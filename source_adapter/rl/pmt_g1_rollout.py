"""Run the frozen official PMT G1 policy in isolated Isaac Lab and convert its states."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from execution_runtime.g1_joints import G1_29_JOINT_NAMES
from source_adapter.rl.rl_policy_rollout import RLRolloutRecording


def _checked(root: Path, name: str, digest: str) -> Path:
    path = (root / name).resolve()
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"missing or changed PMT resource: {path}")
    return path


def rollout(config, request: dict, *, repo_root: Path, output_root: Path):
    root = Path(repo_root).resolve()
    out = Path(output_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = config.raw["rollout"]
    if (config.dof, config.joint_order, config.fps, config.control_dt) != (29, "g1_29", 50.0, 0.02):
        raise ValueError("PMT profile requires G1-29 at 50 Hz")
    if request.get("input_conditions") or float(request.get("requested_duration_s") or 0) != 3.0:
        raise ValueError("PMT verified profile accepts only the 3 s fixed reference episode")
    if int(request.get("seed", 42)) != 42:
        raise ValueError("PMT verified profile requires seed 42")
    checkpoint = _checked(root, config.policy_path, config.raw["policy"]["sha256"])
    reference = _checked(root, spec["reference_motion_path"], spec["reference_motion_sha256"])
    source = root / spec["upstream_root"]
    if not source.is_dir():
        raise ValueError(f"PMT source missing: {source}")
    env = os.environ.copy()
    env.update({"PYTHONPATH": os.pathsep.join([str(source), str(root), env.get("PYTHONPATH", "")]),
                "PMT_MULTIMOTION_FLAT_MOTION": str(reference), "CUDA_VISIBLE_DEVICES": str(spec["cuda_visible_devices"]),
                "OMNI_KIT_ACCEPT_EULA": "YES", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                "OPENBLAS_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1", "PMT_DEVICE": "cuda:0"})
    command = [str(root / spec["python"]), str(root / "source_adapter/rl/pmt_g1_record.py"),
               "--output", str(out), "--checkpoint", str(checkpoint), "--reference", str(reference),
               "--seed", "42", "--steps", "150"]
    (out / "recorder_command.json").write_text(json.dumps(command, indent=2) + "\n")
    proc = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    (out / "recorder.stdout.log").write_text(proc.stdout, encoding="utf-8")
    (out / "recorder.stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"PMT Isaac Lab recorder failed with exit {proc.returncode}; see {out}/recorder.stderr.log")
    report = json.loads((out / "policy_episode_summary.json").read_text())
    data = np.load(out / "policy_episode_raw.npz")
    names = data["joint_names"].tolist()
    if len(names) != 29 or set(names) != set(G1_29_JOINT_NAMES):
        raise ValueError("PMT G1 joint names differ from CHOREO G1-29")
    if report["steps"] != 150 or report["done_count"] or not report["all_finite"] or report["min_root_height_m"] < 0.45:
        raise RuntimeError("PMT policy episode terminated, fell, or contains nonfinite state")
    perm = [names.index(name) for name in G1_29_JOINT_NAMES]
    qpos = data["qpos_relative_xy"].copy()
    qvel = data["qvel_world"].copy()
    qpos[:, 7:] = qpos[:, 7:][:, perm]
    qvel[:, 6:] = qvel[:, 6:][:, perm]
    return RLRolloutRecording(qpos=qpos, qvel=qvel, fps=50.0), report
