"""Isolated frozen FALCON G1 ONNX policy rollout for CHOREO SkillMotion."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from source_adapter.rl.rl_policy_rollout import RLRolloutRecording


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rollout(config, request: dict, *, repo_root: Path, output_root: Path):
    if config.dof != 29 or config.joint_order != "g1_29" or not np.isclose(config.control_dt, 0.02):
        raise ValueError("FALCON requires native G1-29 at 50 Hz")
    values = request.get("input_conditions") or {}
    command = np.asarray([values.get(name, 0.0) for name in
                          ("linear_velocity_x", "linear_velocity_y", "yaw_rate")], dtype=float)
    if not np.isfinite(command).all() or np.any(np.abs(command) > [0.6, 0.4, 0.5]):
        raise ValueError("FALCON command outside conservative evaluation range")
    duration = float(request.get("requested_duration_s") or config.duration_seconds)
    if not np.isfinite(duration) or not 1 <= duration <= 10:
        raise ValueError("FALCON rollout duration must be within [1, 10] seconds")
    root = Path(repo_root)
    source = root / "external/motion_sources/rl_policies/falcon"
    policy = root / config.policy_path
    scene = root / config.model_path
    cfg = root / config.raw["rollout"]["official_config_path"]
    for path, expected in ((policy, config.raw["policy"]["sha256"]),
                           (scene, config.raw["rollout"]["model_sha256"]),
                           (cfg, config.raw["rollout"]["official_config_sha256"])):
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"missing or changed frozen FALCON resource: {path}")
    trial = Path(output_root) / "policy_rollout"
    trial.mkdir(parents=True, exist_ok=True)
    output = trial / "recording.npz"
    argv = [str(source / "venv/bin/python"), str(root / "source_adapter/rl/falcon_g1_policy.py"),
            "--name", config.skill_name, "--vx", str(command[0]), "--vy", str(command[1]),
            "--yaw", str(command[2]), "--duration", str(duration), "--output", str(output)]
    result = subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=300)
    (trial / "command.json").write_text(json.dumps(argv, indent=2) + "\n")
    (trial / "stdout.log").write_text(result.stdout)
    (trial / "stderr.log").write_text(result.stderr)
    if result.returncode or not output.is_file():
        raise RuntimeError(f"FALCON isolated rollout failed ({result.returncode}); see {trial}")
    data = np.load(output, allow_pickle=False)
    report = json.loads(str(data["report"]))
    if report["status"] != "complete":
        raise RuntimeError(f"FALCON rollout physical failure; see {trial}")
    qpos = np.asarray(data["qpos"], np.float32).copy()
    qpos[:, 3:7] = qpos[:, [4, 5, 6, 3]]  # MuJoCo wxyz to Skill xyzw.
    qvel = np.asarray(data["qvel"], np.float32)
    contacts = np.asarray(data["contacts"], np.float32)
    if qpos.shape != (round(duration / 0.02), 36) or qvel.shape != (len(qpos), 35):
        raise RuntimeError("FALCON rollout shape mismatch")
    if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise RuntimeError("FALCON rollout contains nonfinite state")
    return RLRolloutRecording(qpos=qpos, qvel=qvel, contacts=contacts, fps=50.0), report
