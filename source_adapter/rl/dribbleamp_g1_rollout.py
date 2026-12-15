"""Frozen DribbleAMP G1 rollout for two validated soccer commands."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from source_adapter.physical_refinement import _resample_qpos
from source_adapter.rl.rl_policy_rollout import RLRolloutRecording


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rollout(config, request: dict, *, repo_root: Path, output_root: Path):
    if config.dof != 29 or config.joint_order != "g1_29" or config.fps != 30:
        raise ValueError("DribbleAMP requires G1-29 at 30 Hz")
    fixed = config.raw["rollout"]["validated_request"]
    validated = {
        "dribbleamp_g1_pursuit_target_right": (0, -1, 12, 2),
        "dribbleamp_g1_pursuit_target_left": (0, 1, 13, 2),
    }
    values = (fixed["target_x"], fixed["target_y"], fixed["seed"], fixed["retime_factor"])
    if validated.get(config.skill_name) != values or float(fixed["target_speed_mps"]) != 1.0:
        raise ValueError("DribbleAMP source configuration is outside the validated commands")
    requested_duration = request.get("requested_duration_s")
    if requested_duration is not None and not np.isclose(float(requested_duration), config.duration_seconds):
        raise ValueError("Only the validated DribbleAMP clip duration is available")
    if request.get("seed") is not None and int(request["seed"]) != int(fixed["seed"]):
        raise ValueError("DribbleAMP request seed differs from the validated source episode")
    conditions = request.get("input_conditions") or {}
    expected_conditions = {
        "ball_target_velocity_x": float(fixed["target_x"]) * float(fixed["target_speed_mps"]),
        "ball_target_velocity_y": float(fixed["target_y"]) * float(fixed["target_speed_mps"]),
    }
    if any(key not in expected_conditions or not np.isclose(float(value), expected_conditions[key])
           for key, value in conditions.items()):
        raise ValueError("DribbleAMP request differs from the validated soccer command")
    root = Path(repo_root)
    source = root / "external/motion_sources/rl_policies/dribbleamp"
    revision = subprocess.check_output(["git", "-C", str(source / "source_git"), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != config.raw["upstream_revision"]:
        raise ValueError("DribbleAMP source revision differs from the validated commit")
    policy = root / config.policy_path
    model = root / config.model_path
    env_config = source / "source_git/MimicKit/data/envs/amp_soccer_g1_env_phase2.yaml"
    engine_config = source / "source_git/MimicKit/data/engines/newton_engine.yaml"
    for path, expected in ((policy, config.raw["policy"]["sha256"]),
                           (model, config.raw["rollout"]["model_sha256"]),
                           (env_config, config.raw["rollout"]["env_config_sha256"]),
                           (engine_config, config.raw["rollout"]["engine_config_sha256"])):
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"missing or changed frozen DribbleAMP resource: {path}")
    trial = Path(output_root) / "policy_rollout"
    trial.mkdir(parents=True, exist_ok=True)
    raw = trial / "official_episode.npz"
    command = [str(source / "venv/bin/python"), str(root / "source_adapter/rl/dribbleamp_g1_policy.py"),
               "--stage", "2", "--name", config.skill_name,
               "--target-x", str(fixed["target_x"]), "--target-y", str(fixed["target_y"]),
               "--target-speed", str(fixed["target_speed_mps"]), "--seed", str(fixed["seed"]),
               "--duration", "8", "--output", str(raw)]
    # Newton's CPU path must see the same device and thread environment as the validated trials.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4")
    result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=900)
    (trial / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    (trial / "stdout.log").write_text(result.stdout)
    (trial / "stderr.log").write_text(result.stderr)
    if result.returncode or not raw.is_file():
        raise RuntimeError(f"DribbleAMP official episode failed ({result.returncode}); see {trial}")
    with np.load(raw, allow_pickle=False) as data:
        report = json.loads(str(data["report"]))
        if report["status"] != "complete":
            raise RuntimeError("DribbleAMP source episode terminated before the validated window")
        start, end = (int(v) for v in fixed["source_window_frames"])
        scale = int(fixed["retime_factor"])
        if (start, end) != (90, 135) or scale not in (2, 3):
            raise ValueError("DribbleAMP conversion is outside the tested scope")
        source_qpos = np.asarray(data["qpos"][start:end], np.float32)
        source_qvel = np.asarray(data["qvel"][start:end], np.float32)
        if source_qpos.shape != (45, 36) or source_qvel.shape != (45, 35):
            raise RuntimeError("DribbleAMP source G1 trajectory shape mismatch")
        count = 45 * scale
        qpos = _resample_qpos(source_qpos, count)
        old_t, new_t = np.linspace(0, 1, 45), np.linspace(0, 1, count)
        qvel = np.stack([np.interp(new_t, old_t, source_qvel[:, i]) for i in range(35)], axis=1)
        qvel = (qvel / scale).astype(np.float32)
        ball = np.asarray(data["ball_pos"][start:end], np.float32)
        ball_delta = ball[-1, :2] - ball[0, :2]
        if not np.isfinite(qpos).all() or not np.isfinite(qvel).all() or np.linalg.norm(ball_delta) < 0.5:
            raise RuntimeError("DribbleAMP source motion is invalid or ball did not move")
    report.update(source_window_frames=[start, end], retime_factor=scale,
                  output_frames=count, output_fps=30, ball_window_displacement_xy_m=ball_delta.tolist(),
                  source_report=str(raw.with_suffix(".json")),
                  tested_scope="fixed G1 soccer command and seed; robot-only Runtime replay")
    return RLRolloutRecording(qpos=qpos, qvel=qvel, fps=30.0), report, raw
