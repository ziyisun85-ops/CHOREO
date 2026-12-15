"""Record a frozen official Pushable G1 PPO command episode as a Skill source."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import mujoco
import numpy as np

from execution_runtime.g1_joints import G1_29_JOINT_NAMES
from source_adapter.rl.rl_policy_rollout import RLRolloutRecording


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rollout(config, request: dict, *, repo_root: Path):
    if config.dof != 29 or config.joint_order != "g1_29" or not np.isclose(config.control_dt, 0.02):
        raise ValueError("Pushable requires native G1-29 with 50 Hz control")
    values = request.get("input_conditions") or {}
    command = np.asarray([values.get(name, 0.0) for name in
                          ("linear_velocity_x", "linear_velocity_y", "yaw_rate")], dtype=np.float32)
    if not np.isfinite(command).all() or np.any(np.abs(command) > [1.0, 0.5, 1.0]):
        raise ValueError("Pushable command outside official training range")
    duration = float(request.get("requested_duration_s") or config.duration_seconds)
    if not np.isfinite(duration) or duration <= 0 or duration > 10:
        raise ValueError("Pushable rollout duration must be in (0, 10] seconds")
    root = Path(repo_root)
    policy_path = root / config.policy_path
    scene_path = root / config.model_path
    upstream = root / config.raw["rollout"]["upstream_root"]
    for path, expected in ((policy_path, config.raw["policy"]["sha256"]),
                           (scene_path, config.raw["rollout"]["model_sha256"])):
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"missing or changed frozen Pushable resource: {path}")
    module_spec = importlib.util.spec_from_file_location("pushable_official_sim", upstream / "eval/sim.py")
    upstream_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(upstream_module)
    sim = upstream_module.Simulator(upstream_module.Policy.load(policy_path), upstream)
    if (sim.model.nq, sim.model.nv, sim.model.nu) != (36, 35, 29):
        raise ValueError("Pushable G1 simulator dimensions changed")
    names = [sim.model.joint(i).name for i in range(1, sim.model.njnt)]
    if names != G1_29_JOINT_NAMES:
        raise ValueError("Pushable joint order does not match CHOREO G1-29")
    sim.reset(command=command)
    floor = sim.model.geom("floor").id
    feet = [{i for i in range(sim.model.ngeom)
             if (sim.model.geom(i).name or "").startswith(side + "_foot")}
            for side in ("left", "right")]
    qpos_rows, qvel_rows, contact_rows = [], [], []
    max_action = 0.0
    for step in range(int(round(duration / config.control_dt))):
        result = sim.step()
        qpos = result["qpos"]
        if not np.isfinite(qpos).all() or not np.isfinite(sim.data.qvel).all():
            raise RuntimeError(f"Pushable nonfinite state at step {step}")
        if qpos[2] < float(config.termination.get("min_root_height", 0.45)):
            raise RuntimeError(f"Pushable physical fall at step {step}")
        w, x, y, z = qpos[3:7]
        qpos_rows.append(np.concatenate((qpos[:3], (x, y, z, w), qpos[7:])).astype(np.float32))
        qvel_rows.append(sim.data.qvel.copy().astype(np.float32))
        contact_rows.append([float(any(floor in (sim.data.contact[i].geom1, sim.data.contact[i].geom2)
                                      and bool({sim.data.contact[i].geom1, sim.data.contact[i].geom2} & ids)
                                      for i in range(sim.data.ncon))) for ids in feet])
        max_action = max(max_action, float(np.max(np.abs(result["action"]))))
    positions = np.asarray(qpos_rows, dtype=np.float32)
    report = {
        "command": command.tolist(), "completed_steps": len(qpos_rows),
        "min_root_height_m": float(np.min(positions[:, 2])),
        "displacement_m": (positions[-1, :3] - positions[0, :3]).tolist(),
        "max_action_abs": max_action,
        "foot_contact_fraction": np.mean(contact_rows, axis=0).tolist(),
        "policy_sha256": _sha256(policy_path), "model_sha256": _sha256(scene_path),
        "official_simulator": "eval/sim.py", "mujoco_version": mujoco.__version__,
    }
    return RLRolloutRecording(qpos=positions, qvel=np.asarray(qvel_rows, np.float32),
                              fps=50.0, contacts=np.asarray(contact_rows, np.float32)), report
