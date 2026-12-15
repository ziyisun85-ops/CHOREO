"""Run the frozen Caporal policy in its isolated G1 mjlab environment."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np

from source_adapter.rl.rl_policy_rollout import RLRolloutRecording, RLRolloutSourceConfig


def rollout(config: RLRolloutSourceConfig, request: dict, *, repo_root: Path,
            output_root: Path) -> tuple[RLRolloutRecording, dict]:
    case = str(config.raw["rollout"]["reference_case"])
    if request.get("case", case) != case:
        raise ValueError(f"this source profile supports only {case}")
    if config.raw["upstream_revision"] != "20ba3a800777ad9f33ab4c60e0dd976ff3bf6f4c":
        raise ValueError("unexpected Caporal source revision")
    checkpoint = repo_root / config.policy_path
    if checkpoint.name != "model_46000.pt" or not checkpoint.is_file():
        raise ValueError("expected frozen official 46k checkpoint")
    python = repo_root / config.raw["rollout"]["python"]
    script = repo_root / "source_adapter/rl/unitree_rl_mjlab_peru_native.py"
    native_root = (repo_root / output_root / "native_policy_rollouts").resolve()
    native_root.mkdir(parents=True, exist_ok=True)
    command = [str(python), str(script), "--case", case, "--plan", "trial_plan_v2.json",
               "--checkpoint", "46000", "--steps", "100", "--output-root", str(native_root)]
    environment = os.environ.copy()
    environment.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                        "OPENBLAS_NUM_THREADS": "4"})
    result = subprocess.run(command, cwd=repo_root, env=environment, capture_output=True, text=True)
    (output_root / f"{case}.stdout.log").write_text(result.stdout)
    (output_root / f"{case}.stderr.log").write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(f"official Caporal rollout failed; see {output_root / f'{case}.stderr.log'}")
    summaries = [p for p in native_root.glob(f"{case}_46000_*/summary.json")]
    if len(summaries) != 1:
        raise RuntimeError(f"expected one deterministic rollout summary for {case}, got {len(summaries)}")
    report = json.loads(summaries[0].read_text())
    if report["steps_completed"] != 100 or report["terminated"] or report["checkpoint_sha256"] != config.raw["policy"]["sha256"]:
        raise RuntimeError(f"incomplete or unverified Caporal policy rollout: {report}")
    with np.load(repo_root / report["raw_path"], allow_pickle=False) as raw:
        qpos = np.asarray(raw["qpos"][1:], dtype=np.float32).copy()
        qpos[:, 3:7] = qpos[:, [4, 5, 6, 3]]
        qpos[:, :2] -= qpos[0, :2]
        qvel = np.concatenate([raw["root_vel"][1:], raw["joint_vel"][1:]], axis=1).astype(np.float32)
    if qpos.shape != (100, 36) or qvel.shape != (100, 35) or not np.isfinite(qpos).all():
        raise RuntimeError("invalid native G1-29 recording")
    return RLRolloutRecording(qpos=qpos, qvel=qvel, fps=50.0), report
