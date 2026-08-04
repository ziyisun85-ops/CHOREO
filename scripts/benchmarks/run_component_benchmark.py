#!/usr/bin/env python3
"""Serial frozen-policy tracking benchmark on shared G1 reference clips."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from dataclasses import asdict

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MANIFEST = ROOT / "experiments/main_table/data/component_common_motion_manifest.json"
OUTPUTS = ROOT / "experiments/main_table/outputs/component_common"
RESULTS = ROOT / "experiments/main_table/results"
SOURCE_TRIALS = ROOT / "experiments/main_table/outputs/choreo/workers/formal-s000/raw_trials.jsonl"
METHODS = ("choreo_gmt", "uniact_policy", "sonic_tracker", "fromw1_hact")

COMMON_JOINTS = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
    "left_ankle_pitch", "left_ankle_roll", "right_hip_pitch", "right_hip_roll",
    "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch", "left_shoulder_pitch",
    "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
    "right_elbow",
]
MUJOCO_JOINTS = COMMON_JOINTS[:15] + [
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
    "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
    "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
]
BYD_JOINTS = [
    "left_hip_pitch", "right_hip_pitch", "waist_yaw", "left_hip_roll",
    "right_hip_roll", "waist_roll", "left_hip_yaw", "right_hip_yaw",
    "waist_pitch", "left_knee", "right_knee", "left_shoulder_pitch",
    "right_shoulder_pitch", "left_ankle_pitch", "right_ankle_pitch",
    "left_shoulder_roll", "right_shoulder_roll", "left_ankle_roll",
    "right_ankle_roll", "left_shoulder_yaw", "right_shoulder_yaw",
    "left_elbow", "right_elbow", "left_wrist_roll", "right_wrist_roll",
    "left_wrist_pitch", "right_wrist_pitch", "left_wrist_yaw",
    "right_wrist_yaw",
]
MJ_TO_BYD = [MUJOCO_JOINTS.index(name) for name in BYD_JOINTS]
BYD_TO_MJ = [BYD_JOINTS.index(name) for name in MUJOCO_JOINTS]
COMMON_IN_MJ = [MUJOCO_JOINTS.index(name) for name in COMMON_JOINTS]
SONIC_ISAAC_TO_MJ = [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28]
SONIC_MJ_TO_ISAAC = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]

UNIACT_SCALE = np.array([
    0.5475, 0.5475, 0.5475, 0.3507, 0.3507, 0.4386, 0.5475, 0.5475,
    0.4386, 0.3507, 0.3507, 0.4386, 0.4386, 0.4386, 0.4386, 0.4386,
    0.4386, 0.4386, 0.4386, 0.4386, 0.4386, 0.4386, 0.4386, 0.4386,
    0.4386, 0.0745, 0.0745, 0.0745, 0.0745,
], dtype=np.float32)
UNIACT_OFFSET = np.array([
    -0.31842, -0.31324, -0.0059036, -0.0031133, -0.0060440, 0.0060068,
    0.0043117, 0.0062525, -0.0046817, 0.67533, 0.66802, 0.20053,
    0.20622, -0.36718, -0.35930, 0.19924, -0.20916, -0.0040892,
    -0.0078090, 0.0034449, 0.0050150, 0.60501, 0.60436, -0.0011171,
    0.0065377, -0.0037684, -0.0056188, -0.00048534, -0.0084458,
], dtype=np.float32)
UNIACT_KP = np.array([
    40.1792, 99.0984, 40.1792, 99.0984, 28.5012, 28.5012,
    40.1792, 99.0984, 40.1792, 99.0984, 28.5012, 28.5012,
    40.1792, 28.5012, 28.5012, 14.2506, 14.2506, 14.2506, 14.2506,
    14.2506, 16.7783, 16.7783, 14.2506, 14.2506, 14.2506, 14.2506,
    14.2506, 16.7783, 16.7783,
], dtype=np.float64)
UNIACT_KD = np.array([
    2.5579, 6.3088, 2.5579, 6.3088, 1.8144, 1.8144,
    2.5579, 6.3088, 2.5579, 6.3088, 1.8144, 1.8144,
    2.5579, 1.8144, 1.8144, 0.9072, 0.9072, 0.9072, 0.9072,
    0.9072, 1.0681, 1.0681, 0.9072, 0.9072, 0.9072, 0.9072,
    0.9072, 1.0681, 1.0681,
], dtype=np.float64)

HACT_JOINTS = COMMON_JOINTS[:13] + COMMON_JOINTS[15:19] + COMMON_JOINTS[19:23]
HACT_IN_MJ = [MUJOCO_JOINTS.index(name) for name in HACT_JOINTS]
HACT_DEFAULT = np.array(
    [-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0] + [0] * 8,
    dtype=np.float32,
)

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest() -> dict:
    rows = [json.loads(line) for line in SOURCE_TRIALS.read_text(encoding="utf-8").splitlines() if line.strip()]
    assets: dict[str, dict] = {}
    eligible = 0
    for row in rows:
        if row.get("sequence_length") != 1 or not row.get("asset_ids"):
            continue
        asset_id = row["asset_ids"][0]
        asset_dir = ROOT / "assets/actions/skills" / asset_id
        qpos, qvel, metadata = asset_dir / "qpos.npy", asset_dir / "qvel.npy", asset_dir / "metadata.yaml"
        if not (qpos.is_file() and qvel.is_file() and metadata.is_file()):
            continue
        eligible += 1
        entry = assets.setdefault(asset_id, {"task_ids": [], "action_ids": []})
        entry["task_ids"].append(row["task_id"])
        entry["action_ids"].extend(row.get("gold_action_ids", []))
    clips = []
    for asset_id, source in sorted(assets.items()):
        asset_dir = ROOT / "assets/actions/skills" / asset_id
        qpos, qvel, metadata = asset_dir / "qpos.npy", asset_dir / "qvel.npy", asset_dir / "metadata.yaml"
        q, dq = np.load(qpos, mmap_mode="r"), np.load(qvel, mmap_mode="r")
        if q.ndim != 2 or q.shape[1] != 30 or dq.ndim != 2 or dq.shape[1] != 29 or len(q) < 2:
            raise ValueError(f"unsupported frozen asset shape: {asset_id} qpos={q.shape} qvel={dq.shape}")
        clips.append({
            "asset_id": asset_id,
            "task_ids": sorted(set(source["task_ids"])),
            "action_ids": sorted(set(source["action_ids"])),
            "fps": 30,
            "source_frames": int(len(q)),
            "effective_frames": int(min(len(q), 91)),
            "qpos_path": qpos.relative_to(ROOT).as_posix(),
            "qvel_path": qvel.relative_to(ROOT).as_posix(),
            "metadata_path": metadata.relative_to(ROOT).as_posix(),
            "sha256": {"qpos": sha256(qpos), "qvel": sha256(qvel), "metadata": sha256(metadata)},
        })
    manifest = {
        "schema_version": 1,
        "benchmark": "shared_g1_frozen_tracking_component",
        "source_trials": SOURCE_TRIALS.relative_to(ROOT).as_posix(),
        "source_trials_sha256": sha256(SOURCE_TRIALS),
        "seed": 20260728,
        "serial_only": True,
        "reference_fps": 30,
        "max_clip_seconds": 3.0,
        "fall_definition": "root_height<0.20m or body_tilt>120deg at any control frame",
        "error_definition": "mean absolute joint-angle error over the same 23 G1 joints (rad)",
        "wrist_fill_for_29dof_methods": "zero",
        "eligible_atomic_trial_records": eligible,
        "unique_clips": len(clips),
        "clips": clips,
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def load_reference(clip: dict) -> np.ndarray:
    qpos = np.load(ROOT / clip["qpos_path"])[: clip["effective_frames"]].astype(np.float32)
    qpos[:, :2] -= qpos[0, :2]
    quat_norm = np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
    qpos[:, 3:7] /= np.clip(quat_norm, 1e-8, None)
    return qpos


def common_to_mj(common: np.ndarray) -> np.ndarray:
    out = np.zeros((*common.shape[:-1], 29), dtype=np.float32)
    out[..., COMMON_IN_MJ] = common
    return out


def resample(values: np.ndarray, source_fps: float, target_dt: float) -> np.ndarray:
    duration = (len(values) - 1) / source_fps
    target_t = np.arange(math.ceil(duration / target_dt) + 1, dtype=np.float32) * target_dt
    target_t = np.minimum(target_t, duration)
    source_t = np.arange(len(values), dtype=np.float32) / source_fps
    return np.stack([np.interp(target_t, source_t, values[:, i]) for i in range(values.shape[1])], axis=1).astype(np.float32)


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def completed_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["trial_key"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def base_record(method: str, clip: dict) -> dict:
    return {
        "schema_version": 1,
        "method": method,
        "asset_id": clip["asset_id"],
        "trial_key": f"{method}|{clip['asset_id']}|20260728",
        "seed": 20260728,
        "reference_frames": clip["effective_frames"],
        "reference_fps": clip["fps"],
        "simulated_time_s": (clip["effective_frames"] - 1) / clip["fps"],
    }


def run_choreo(clips: list[dict], limit: int | None) -> None:
    from execution_runtime.robot_state import ReferenceFrames
    from execution_runtime.tracker.gmt_runner import GMTTrackingRunner

    runner = GMTTrackingRunner(
        gmt_root=Path(r"G:\Code\Python\Paper-Reproduction\GMT\humanoid-general-motion-tracking"),
        robot="g1",
        device="auto",
        model_path=ROOT / "assets/robots/g1/g1.xml",
        policy_path=ROOT / "assets/trackers/gmt_g1/pretrained.pt",
        tracker_spec_path=ROOT / "configs/trackers/gmt_g1.yaml",
        render=False,
    )
    runner.initialize()
    path = OUTPUTS / "choreo_gmt/raw_trials.jsonl"
    done = completed_keys(path)
    pending = [clip for clip in clips if f"choreo_gmt|{clip['asset_id']}|20260728" not in done]
    for clip in pending[:limit]:
        record = base_record("choreo_gmt", clip)
        started = time.perf_counter()
        try:
            qpos = load_reference(clip)
            reference = ReferenceFrames(clip["fps"], qpos[:, :3], qpos[:, 3:7], qpos[:, 7:30])
            runner.reset_to_reference_frame(reference)
            result = runner.track(reference)
            wall = time.perf_counter() - started
            record.update({
                "status": "complete",
                "physical_success": bool(result.success),
                "fall": result.failed_reason == "fell",
                "finite_state": bool(np.all(np.isfinite(runner.data.qpos)) and np.all(np.isfinite(runner.data.qvel))),
                "failure_reason": result.failed_reason,
                "executed_control_steps": result.num_frames,
                "joint_mae_rad": float(result.metrics.maje),
                "wall_time_s": wall,
                "controller_step_latency_ms": 1000.0 * wall / max(result.num_frames, 1),
                "control_rate_hz": result.num_frames / max(wall, 1e-9),
                "realtime_factor": record["simulated_time_s"] / max(wall, 1e-9),
            })
        except Exception as exc:
            record.update({"status": "failed", "physical_success": False, "fall": False, "finite_state": False, "failure_reason": f"{type(exc).__name__}: {exc}", "wall_time_s": time.perf_counter() - started})
        append_record(path, record)
        print(json.dumps(record, ensure_ascii=False), flush=True)


def projected_gravity_wxyz(quat: np.ndarray) -> np.ndarray:
    q = quat / max(float(np.linalg.norm(quat)), 1e-9)
    w, x, y, z = q
    return np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dtype=np.float32) * -1


def tilt_degrees_wxyz(quat: np.ndarray) -> float:
    q = quat / max(float(np.linalg.norm(quat)), 1e-9)
    return math.degrees(math.acos(float(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1))))


def quat_conjugate_wxyz(quat: np.ndarray) -> np.ndarray:
    return np.array([quat[0], -quat[1], -quat[2], -quat[3]], dtype=np.float32)


def quat_multiply_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float32)


def quat_6d_wxyz(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat / max(float(np.linalg.norm(quat)), 1e-9)
    matrix = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float32)
    return matrix[:, :2].reshape(-1)


def future(values: np.ndarray, index: int, count: int, step: int) -> np.ndarray:
    indices = np.minimum(index + np.arange(count) * step, len(values) - 1)
    return values[indices]


def heading_local_wxyz(quat: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    w, x, y, z = quat / max(float(np.linalg.norm(quat)), 1e-9)
    yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    c, s = math.cos(yaw), math.sin(yaw)
    out = vectors.copy()
    out[..., 0] = c*vectors[..., 0] + s*vectors[..., 1]
    out[..., 1] = -s*vectors[..., 0] + c*vectors[..., 1]
    return out


def hact_keypoints(model, data, body_ids: list[int]) -> np.ndarray:
    offsets = np.array([[0.0415, 0.003, 0], [0.0415, -0.003, 0], [0.0039635, 0, 0.4]])
    return np.stack([
        data.xpos[body_id] + data.xmat[body_id].reshape(3, 3) @ offset
        for body_id, offset in zip(body_ids, offsets)
    ]).astype(np.float32)


def run_fromw1(clips: list[dict], limit: int | None) -> None:
    import mujoco
    import torch

    checkpoint = ROOT / "external_baselines/from_w1/hact/g1/25_12_11_18-18-10_OmniH2O_STUDENT_FILTER/model_50000.pt"
    model_path = ROOT / "external_baselines/from_w1/H-ACT/RoboJuDo/assets/robots/g1/g1_29dof_rev_1_0.xml"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    actor = torch.nn.Sequential(
        torch.nn.Linear(1821, 512), torch.nn.ELU(),
        torch.nn.Linear(512, 256), torch.nn.ELU(),
        torch.nn.Linear(256, 128), torch.nn.ELU(),
        torch.nn.Linear(128, 21),
    )
    actor.load_state_dict({key.removeprefix("actor."): value for key, value in state.items() if key.startswith("actor.")})
    actor.eval()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model.opt.timestep = 0.001
    data, ref_data = mujoco.MjData(model), mujoco.MjData(model)
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name + "_joint") for name in MUJOCO_JOINTS]
    qpos_ids = np.array([model.jnt_qposadr[joint_id] for joint_id in joint_ids])
    qvel_ids = np.array([model.jnt_dofadr[joint_id] for joint_id in joint_ids])
    actuator_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name + "_joint") for name in MUJOCO_JOINTS])
    body_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in ("left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link")
    ]
    if np.any(qpos_ids < 0) or np.any(actuator_ids < 0) or min(body_ids) < 0:
        raise ValueError("FRoM-W1 H-ACT MuJoCo mapping failed")
    kp = np.array([100, 100, 100, 150, 40, 40] * 2 + [200, 200, 200] + [40, 40, 40, 40, 20, 20, 20] * 2)
    kd = np.array([5, 5, 5, 5, 2, 2] * 2 + [6, 6, 6] + [2] * 14)
    torque_limits = np.array([200, 200, 200, 300, 40, 40] * 2 + [200, 200, 200] + [40, 40, 18, 18, 10, 10, 10] * 2)

    path = OUTPUTS / "fromw1_hact/raw_trials.jsonl"
    done = completed_keys(path)
    pending = [clip for clip in clips if f"fromw1_hact|{clip['asset_id']}|20260728" not in done]
    for clip in pending[:limit]:
        record = base_record("fromw1_hact", clip)
        started = time.perf_counter()
        try:
            source = resample(load_reference(clip), clip["fps"], 0.02)
            source[:, 3:7] /= np.clip(np.linalg.norm(source[:, 3:7], axis=1, keepdims=True), 1e-8, None)
            ref_mj = common_to_mj(source[:, 7:30])
            ref_points = []
            for frame, joints in zip(source, ref_mj):
                mujoco.mj_resetData(model, ref_data)
                ref_data.qpos[:3] = frame[:3]
                ref_data.qpos[3:7] = frame[[6, 3, 4, 5]]
                ref_data.qpos[qpos_ids] = joints
                mujoco.mj_forward(model, ref_data)
                ref_points.append(hact_keypoints(model, ref_data, body_ids))
            ref_points = np.asarray(ref_points, dtype=np.float32)
            ref_vel = np.gradient(ref_points, 0.02, axis=0).astype(np.float32)

            mujoco.mj_resetData(model, data)
            data.qpos[:3] = source[0, :3]
            data.qpos[3:7] = source[0, [6, 3, 4, 5]]
            data.qpos[qpos_ids] = ref_mj[0]
            mujoco.mj_forward(model, data)
            history = np.zeros((25, 69), dtype=np.float32)
            last_action = np.zeros(21, dtype=np.float32)
            errors, inference_ms = [], []
            fallen = False
            executed = 0
            with torch.inference_mode():
                for index in range(len(source)):
                    dof_pos = data.qpos[qpos_ids][HACT_IN_MJ].astype(np.float32)
                    dof_vel = data.qvel[qvel_ids][HACT_IN_MJ].astype(np.float32)
                    quat = data.qpos[3:7].astype(np.float32)
                    current_points = hact_keypoints(model, data, body_ids)
                    task = np.concatenate([
                        heading_local_wxyz(quat, ref_points[index] - current_points).reshape(-1),
                        heading_local_wxyz(quat, ref_points[index] - data.qpos[:3]).reshape(-1),
                        heading_local_wxyz(quat, ref_vel[index]).reshape(-1),
                    ])
                    obs = np.concatenate([
                        dof_pos, dof_vel, data.qvel[3:6], projected_gravity_wxyz(quat),
                        task, last_action, history.reshape(-1),
                    ]).astype(np.float32)
                    if obs.shape != (1821,):
                        raise ValueError(f"FRoM-W1 H-ACT observation shape {obs.shape}")
                    infer_started = time.perf_counter()
                    raw = actor(torch.from_numpy(obs).unsqueeze(0)).numpy().reshape(-1)
                    inference_ms.append(1000 * (time.perf_counter() - infer_started))
                    if raw.shape != (21,) or not np.all(np.isfinite(raw)):
                        raise ValueError("invalid FRoM-W1 H-ACT action")
                    previous_action = last_action
                    last_action = (0.2*last_action + 0.8*raw).astype(np.float32)
                    target = np.zeros(29, dtype=np.float32)
                    target[HACT_IN_MJ] = HACT_DEFAULT + np.clip(last_action, -10, 10)*0.25
                    history = np.vstack([np.concatenate([
                        dof_pos, dof_vel, data.qvel[3:6], projected_gravity_wxyz(quat), previous_action,
                    ]), history[:-1]])
                    for _ in range(20):
                        torque = (target - data.qpos[qpos_ids])*kp - data.qvel[qvel_ids]*kd
                        data.ctrl[actuator_ids] = np.clip(torque, -torque_limits, torque_limits)
                        mujoco.mj_step(model, data)
                    executed = index + 1
                    errors.append(float(np.mean(np.abs(data.qpos[qpos_ids][COMMON_IN_MJ] - ref_mj[index, COMMON_IN_MJ]))))
                    if data.qpos[2] < 0.20 or tilt_degrees_wxyz(data.qpos[3:7]) > 120:
                        fallen = True
                        break
            wall = time.perf_counter() - started
            finite = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
            record.update({
                "status": "complete",
                "physical_success": bool(not fallen and finite and executed == len(source)),
                "fall": fallen,
                "finite_state": finite,
                "failure_reason": "fell" if fallen else (None if finite else "non_finite_state"),
                "executed_control_steps": executed,
                "joint_mae_rad": statistics.fmean(errors) if errors else None,
                "mean_policy_inference_ms": statistics.fmean(inference_ms) if inference_ms else None,
                "wall_time_s": wall,
                "controller_step_latency_ms": 1000*wall/max(executed, 1),
                "control_rate_hz": executed/max(wall, 1e-9),
                "realtime_factor": executed*0.02/max(wall, 1e-9),
                "policy_sha256": sha256(checkpoint),
                "model_sha256": sha256(model_path),
                "device": "cpu",
                "official_robojudo_commit": "806850e46f2fef7f15e48ff8da867d8cb6f7db71",
            })
        except Exception as exc:
            record.update({"status": "failed", "physical_success": False, "fall": False, "finite_state": False, "failure_reason": f"{type(exc).__name__}: {exc}", "wall_time_s": time.perf_counter() - started})
        append_record(path, record)
        print(json.dumps(record, ensure_ascii=False), flush=True)


def run_sonic(clips: list[dict], limit: int | None) -> None:
    import mujoco
    import onnxruntime as ort

    sonic = Path(r"\\wsl.localhost\Ubuntu-22.04\home\winersun\.local\share\humaskill-table1\src\GR00T-WholeBodyControl-4141c34280abb67c82e115342a8720f4a83d750d")
    encoder_path = sonic / "gear_sonic_deploy/policy/release/model_encoder.onnx"
    decoder_path = sonic / "gear_sonic_deploy/policy/release/model_decoder.onnx"
    model_path = sonic / "gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"
    encoder = ort.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])
    decoder = ort.InferenceSession(str(decoder_path), providers=["CPUExecutionProvider"])
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    if encoder.get_inputs()[0].shape != [1, 1762] or decoder.get_inputs()[0].shape != [1, 994]:
        raise ValueError("unexpected SONIC release model signatures")

    joint_names = [name + "_joint" for name in MUJOCO_JOINTS]
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
    qpos_ids = np.array([model.jnt_qposadr[joint_id] for joint_id in joint_ids])
    qvel_ids = np.array([model.jnt_dofadr[joint_id] for joint_id in joint_ids])
    actuator_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in MUJOCO_JOINTS])
    if np.any(qpos_ids < 0) or np.any(actuator_ids < 0):
        raise ValueError("SONIC MuJoCo joint mapping failed")

    natural = 10 * 2 * math.pi
    stiffness = {"5020": 0.003609725*natural**2, "7520_14": 0.010177520*natural**2, "7520_22": 0.025101925*natural**2, "4010": 0.00425*natural**2}
    damping = {"5020": 4*0.003609725*natural, "7520_14": 4*0.010177520*natural, "7520_22": 4*0.025101925*natural, "4010": 4*0.00425*natural}
    effort = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}
    motor = ["7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020"] * 2 + ["7520_14", "5020", "5020"] + ["5020"]*5 + ["4010"]*2 + ["5020"]*5 + ["4010"]*2
    scale = np.array([0.25*effort[k]/stiffness[k] for k in motor])
    kp = np.array([stiffness[k] for k in motor])
    kd = np.array([damping[k] for k in motor])
    for index in (4, 5, 10, 11, 13, 14):
        kp[index] *= 2
        kd[index] *= 2
    default = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0, 0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0], dtype=np.float32)
    lower_isaac = [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18]
    wrist_isaac = [23, 25, 27, 24, 26, 28]

    path = OUTPUTS / "sonic_tracker/raw_trials.jsonl"
    done = completed_keys(path)
    pending = [clip for clip in clips if f"sonic_tracker|{clip['asset_id']}|20260728" not in done]
    for clip in pending[:limit]:
        record = base_record("sonic_tracker", clip)
        started = time.perf_counter()
        try:
            source = resample(load_reference(clip), clip["fps"], 0.02)
            source[:, 3:7] /= np.clip(np.linalg.norm(source[:, 3:7], axis=1, keepdims=True), 1e-8, None)
            ref_mj = common_to_mj(source[:, 7:30])
            ref_isaac = ref_mj[:, SONIC_MJ_TO_ISAAC]
            ref_dq_isaac = np.gradient(ref_isaac, 0.02, axis=0).astype(np.float32)
            ref_quat_wxyz = source[:, [6, 3, 4, 5]]
            mujoco.mj_resetData(model, data)
            data.qpos[:3] = (0, 0, float(source[0, 2]))
            data.qpos[3:7] = ref_quat_wxyz[0]
            data.qpos[qpos_ids] = ref_mj[0]
            data.qvel[:] = 0
            data.ctrl[:] = 0
            mujoco.mj_forward(model, data)
            first_q_isaac = (ref_mj[0] - default)[SONIC_MJ_TO_ISAAC]
            history = [{
                "ang": np.zeros(3, dtype=np.float32),
                "q": first_q_isaac,
                "dq": np.zeros(29, dtype=np.float32),
                "action": np.zeros(29, dtype=np.float32),
                "gravity": projected_gravity_wxyz(ref_quat_wxyz[0]),
            } for _ in range(10)]
            errors, inference_ms = [], []
            fallen = False
            executed = 0
            for index in range(len(source)):
                current_mj = data.qpos[qpos_ids].astype(np.float32)
                current_dq_mj = data.qvel[qvel_ids].astype(np.float32)
                current_quat = data.qpos[3:7].astype(np.float32)
                history.append({
                    "ang": data.qvel[3:6].astype(np.float32),
                    "q": (current_mj - default)[SONIC_MJ_TO_ISAAC],
                    "dq": current_dq_mj[SONIC_MJ_TO_ISAAC],
                    "action": history[-1]["action"],
                    "gravity": projected_gravity_wxyz(current_quat),
                })
                history = history[-10:]
                orientations = np.concatenate([
                    quat_6d_wxyz(quat_multiply_wxyz(quat_conjugate_wxyz(current_quat), q))
                    for q in future(ref_quat_wxyz, index, 10, 5)
                ])
                encoder_obs = np.concatenate([
                    np.zeros(4, dtype=np.float32),
                    future(ref_isaac, index, 10, 5).reshape(-1),
                    future(ref_dq_isaac, index, 10, 5).reshape(-1),
                    source[index:index+1, 2],
                    future(source[:, 2:3], index, 10, 5).reshape(-1),
                    orientations[:6], orientations,
                    future(ref_isaac[:, lower_isaac], index, 10, 5).reshape(-1),
                    future(ref_dq_isaac[:, lower_isaac], index, 10, 5).reshape(-1),
                    np.zeros(9 + 12 + 720, dtype=np.float32),
                    np.concatenate([
                        quat_6d_wxyz(quat_multiply_wxyz(quat_conjugate_wxyz(current_quat), q))
                        for q in future(ref_quat_wxyz, index, 10, 1)
                    ]),
                    future(ref_isaac[:, wrist_isaac], index, 10, 1).reshape(-1),
                ]).astype(np.float32)
                if encoder_obs.shape != (1762,):
                    raise ValueError(f"SONIC encoder observation shape {encoder_obs.shape}")
                infer_started = time.perf_counter()
                token = encoder.run(["encoded_tokens"], {"obs_dict": encoder_obs[None]})[0].reshape(-1)
                decoder_obs = np.concatenate([
                    token,
                    np.concatenate([item["ang"] for item in history]),
                    np.concatenate([item["q"] for item in history]),
                    np.concatenate([item["dq"] for item in history]),
                    np.concatenate([item["action"] for item in history]),
                    np.concatenate([item["gravity"] for item in history]),
                ]).astype(np.float32)
                if decoder_obs.shape != (994,):
                    raise ValueError(f"SONIC decoder observation shape {decoder_obs.shape}")
                raw = decoder.run(["action"], {"obs_dict": decoder_obs[None]})[0].reshape(-1)
                inference_ms.append(1000 * (time.perf_counter() - infer_started))
                if raw.shape != (29,) or not np.all(np.isfinite(raw)):
                    raise ValueError("invalid SONIC action")
                history[-1]["action"] = raw.astype(np.float32)
                target_mj = default + raw[SONIC_ISAAC_TO_MJ] * scale
                for _ in range(10):
                    tau = (target_mj - data.qpos[qpos_ids]) * kp - data.qvel[qvel_ids] * kd
                    data.ctrl[actuator_ids] = tau
                    mujoco.mj_step(model, data)
                executed = index + 1
                errors.append(float(np.mean(np.abs(data.qpos[qpos_ids][COMMON_IN_MJ] - ref_mj[index, COMMON_IN_MJ]))))
                if data.qpos[2] < 0.20 or tilt_degrees_wxyz(data.qpos[3:7]) > 120:
                    fallen = True
                    break
            wall = time.perf_counter() - started
            finite = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
            record.update({
                "status": "complete",
                "physical_success": bool(not fallen and finite and executed == len(source)),
                "fall": fallen,
                "finite_state": finite,
                "failure_reason": "fell" if fallen else (None if finite else "non_finite_state"),
                "executed_control_steps": executed,
                "joint_mae_rad": statistics.fmean(errors) if errors else None,
                "mean_policy_inference_ms": statistics.fmean(inference_ms) if inference_ms else None,
                "wall_time_s": wall,
                "controller_step_latency_ms": 1000*wall/max(executed, 1),
                "control_rate_hz": executed/max(wall, 1e-9),
                "realtime_factor": record["simulated_time_s"]/max(wall, 1e-9),
                "encoder_sha256": sha256(encoder_path),
                "decoder_sha256": sha256(decoder_path),
                "model_sha256": sha256(model_path),
                "provider": "CPUExecutionProvider",
            })
        except Exception as exc:
            record.update({"status": "failed", "physical_success": False, "fall": False, "finite_state": False, "failure_reason": f"{type(exc).__name__}: {exc}", "wall_time_s": time.perf_counter() - started})
        append_record(path, record)
        print(json.dumps(record, ensure_ascii=False), flush=True)


def run_uniact(clips: list[dict], limit: int | None) -> None:
    import mujoco
    import torch

    policy_path = ROOT / "external_baselines/uniact/checkpoints/policy.pt"
    model_path = ROOT / "external_baselines/uniact/assets/robots/g1/g5_yes.xml"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = torch.jit.load(str(policy_path), map_location=device).eval()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    if (model.nq, model.nv, model.nu) != (36, 35, 29):
        raise ValueError(f"unexpected UniAct model dimensions: {(model.nq, model.nv, model.nu)}")
    model.opt.timestep = 0.001
    data = mujoco.MjData(model)
    path = OUTPUTS / "uniact_policy/raw_trials.jsonl"
    done = completed_keys(path)
    pending = [clip for clip in clips if f"uniact_policy|{clip['asset_id']}|20260728" not in done]
    offset = torch.from_numpy(UNIACT_OFFSET).to(device).unsqueeze(0)
    for clip in pending[:limit]:
        record = base_record("uniact_policy", clip)
        started = time.perf_counter()
        try:
            source = load_reference(clip)
            ref_mj = resample(common_to_mj(source[:, 7:30]), clip["fps"], 0.02)
            ref_dq = np.gradient(ref_mj, 0.02, axis=0).astype(np.float32)
            mujoco.mj_resetData(model, data)
            data.qpos[:3] = (0.0, 0.0, float(source[0, 2]))
            xyzw = source[0, 3:7]
            data.qpos[3:7] = (xyzw[3], xyzw[0], xyzw[1], xyzw[2])
            data.qpos[7:] = ref_mj[0]
            data.qvel[:] = 0
            mujoco.mj_forward(model, data)
            previous = np.zeros(29, dtype=np.float32)
            errors, inference_ms = [], []
            fallen = False
            executed = 0
            with torch.inference_mode():
                for index, (target_mj, target_dq_mj) in enumerate(zip(ref_mj, ref_dq)):
                    current_mj = data.qpos[7:].astype(np.float32)
                    current_dq_mj = data.qvel[6:].astype(np.float32)
                    obs = np.concatenate([
                        target_mj[MJ_TO_BYD], target_dq_mj[MJ_TO_BYD],
                        data.qvel[3:6].astype(np.float32),
                        current_mj[MJ_TO_BYD] - UNIACT_OFFSET,
                        current_dq_mj[MJ_TO_BYD],
                        projected_gravity_wxyz(data.qpos[3:7]),
                        previous,
                    ]).astype(np.float32)
                    if obs.shape != (151,):
                        raise ValueError(f"UniAct observation shape {obs.shape}")
                    tensor = torch.from_numpy(obs).to(device).unsqueeze(0)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    inference_started = time.perf_counter()
                    raw = policy(tensor).detach().cpu().numpy().reshape(-1)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    inference_ms.append(1000.0 * (time.perf_counter() - inference_started))
                    if raw.shape != (29,) or not np.all(np.isfinite(raw)):
                        raise ValueError(f"invalid UniAct policy action: shape={raw.shape}")
                    previous = raw.astype(np.float32)
                    target_action_mj = (previous * UNIACT_SCALE + UNIACT_OFFSET)[BYD_TO_MJ]
                    for _ in range(20):
                        data.ctrl[:] = (target_action_mj - data.qpos[7:]) * UNIACT_KP - data.qvel[6:] * UNIACT_KD
                        mujoco.mj_step(model, data)
                    executed = index + 1
                    errors.append(float(np.mean(np.abs(data.qpos[7:][COMMON_IN_MJ] - target_mj[COMMON_IN_MJ]))))
                    if data.qpos[2] < 0.20 or tilt_degrees_wxyz(data.qpos[3:7]) > 120.0:
                        fallen = True
                        break
            wall = time.perf_counter() - started
            finite = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
            record.update({
                "status": "complete",
                "physical_success": bool(not fallen and finite and executed == len(ref_mj)),
                "fall": fallen,
                "finite_state": finite,
                "failure_reason": "fell" if fallen else (None if finite else "non_finite_state"),
                "executed_control_steps": executed,
                "joint_mae_rad": statistics.fmean(errors) if errors else None,
                "mean_policy_inference_ms": statistics.fmean(inference_ms) if inference_ms else None,
                "wall_time_s": wall,
                "controller_step_latency_ms": 1000.0 * wall / max(executed, 1),
                "control_rate_hz": executed / max(wall, 1e-9),
                "realtime_factor": record["simulated_time_s"] / max(wall, 1e-9),
                "policy_sha256": sha256(policy_path),
                "model_sha256": sha256(model_path),
                "device": device,
            })
        except Exception as exc:
            record.update({"status": "failed", "physical_success": False, "fall": False, "finite_state": False, "failure_reason": f"{type(exc).__name__}: {exc}", "wall_time_s": time.perf_counter() - started})
        append_record(path, record)
        print(json.dumps(record, ensure_ascii=False), flush=True)


def aggregate() -> list[dict]:
    rows = []
    for method in METHODS:
        path = OUTPUTS / method / "raw_trials.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []
        valid = [row for row in records if row.get("status") == "complete"]
        metric = lambda key: statistics.fmean(row[key] for row in valid if row.get(key) is not None) if any(row.get(key) is not None for row in valid) else None
        speed = statistics.fmean(
            row["executed_control_steps"] * 0.02 / row["wall_time_s"]
            for row in valid if row.get("executed_control_steps") and row.get("wall_time_s")
        ) if valid else None
        rows.append({
            "method": method,
            "completed": len(valid),
            "target": load_manifest()["unique_clips"],
            "simulation_sr_pct": 100.0 * sum(bool(row.get("physical_success")) for row in valid) / len(valid) if valid else None,
            "fall_rate_pct": 100.0 * sum(bool(row.get("fall")) for row in valid) / len(valid) if valid else None,
            "joint_mae_rad": metric("joint_mae_rad"),
            "control_rate_hz": metric("control_rate_hz"),
            "realtime_factor": speed,
        })
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "component_common_results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with (RESULTS / "component_common_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    def cell(value, digits=2):
        return "--" if value is None else f"{value:.{digits}f}"
    lines = [
        "| Method | Clips | Simulation SR ↑ | Fall Rate ↓ | Joint MAE ↓ | Speed ↑ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "choreo_gmt": "CHOREO (GMT)",
        "uniact_policy": "UniAct (policy)",
        "sonic_tracker": "ARDY + SONIC (tracker)",
        "fromw1_hact": "FRoM-W1 (H-ACT)",
    }
    for row in rows:
        lines.append(f"| {labels[row['method']]} | {row['completed']}/{row['target']} | {cell(row['simulation_sr_pct'], 1)}% | {cell(row['fall_rate_pct'], 1)}% | {cell(row['joint_mae_rad'], 3)} rad | {cell(row['realtime_factor'], 2)}× |")
    lines += ["", "Component-only frozen-policy comparison on the same local G1 clips; it is not the full language-to-motion benchmark."]
    (RESULTS / "component_common_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tex = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Method & Clips & Sim. SR $\uparrow$ & Fall $\downarrow$ & Joint MAE $\downarrow$ & Speed $\uparrow$ \\",
        r"\midrule",
    ]
    for row in rows:
        tex.append(
            f"{labels[row['method']]} & {row['completed']}/{row['target']} & "
            f"{cell(row['simulation_sr_pct'], 1)}\\% & {cell(row['fall_rate_pct'], 1)}\\% & "
            f"{cell(row['joint_mae_rad'], 3)} rad & {cell(row['realtime_factor'], 2)}$\\times$ \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "component_common_results.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return rows


def self_check() -> None:
    manifest = build_manifest()
    assert manifest["unique_clips"] == 46, manifest["unique_clips"]
    assert len({clip["asset_id"] for clip in manifest["clips"]}) == 46
    assert all(2 <= clip["effective_frames"] <= 91 for clip in manifest["clips"])
    sample = np.arange(23, dtype=np.float32)
    converted = common_to_mj(sample)
    assert converted.shape == (29,) and np.array_equal(converted[COMMON_IN_MJ], sample)
    assert np.count_nonzero(converted[[i for i, name in enumerate(MUJOCO_JOINTS) if "wrist" in name]]) == 0
    assert len(MJ_TO_BYD) == len(set(MJ_TO_BYD)) == 29
    assert len(HACT_IN_MJ) == len(set(HACT_IN_MJ)) == 21
    assert 21 + 21 + 3 + 3 + 27 + 21 + 25*69 == 1821
    print(f"PASS component benchmark self-check: {manifest['unique_clips']} unique clips")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-manifest", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.self_check:
        self_check()
    elif args.build_manifest:
        print(json.dumps(build_manifest(), indent=2))
    elif args.aggregate:
        aggregate()
    elif args.method:
        clips = load_manifest()["clips"]
        if args.method == "choreo_gmt":
            run_choreo(clips, args.limit)
        elif args.method == "uniact_policy":
            run_uniact(clips, args.limit)
        elif args.method == "sonic_tracker":
            run_sonic(clips, args.limit)
        elif args.method == "fromw1_hact":
            run_fromw1(clips, args.limit)
        else:
            raise SystemExit(f"{args.method} integration is not runnable yet")
    else:
        parser.error("choose --self-check, --build-manifest, --aggregate, or --method")


if __name__ == "__main__":
    main()
