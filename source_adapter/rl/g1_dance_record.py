"""Record one frozen G1 Dance Pipeline ONNX policy in the existing G1 MuJoCo scene."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import yaml
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "external/policy_sources/g1_dance_pipeline/g1-dance-pipeline-f7d36808f8c7e02d51dfda29de87c3f5ee01c4f0"
SCENE = ROOT / "external/motion_sources/rl_models/holosoma/repo/src/holosoma/holosoma/data/robots/g1/scenes/scene_g1_29dof_wbt_plane.xml"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def yaw(rot):
    return Rotation.from_euler("z", rot.as_euler("xyz")[2])


def torso(root_rot, joints):
    return root_rot * Rotation.from_euler("z", joints[12]) * Rotation.from_euler("x", joints[13]) * Rotation.from_euler("y", joints[14])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--key", type=int, choices=(3, 4, 5), required=True)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    names = {3: "key_3_dance_102", 4: "key_4_gangnam_style", 5: "key_5_cmu_05_02"}
    example = UPSTREAM / "examples/dances" / names[args.key]
    bundle = example / "deploy_bundle"
    manifest = json.loads((bundle / "manifest.json").read_text())
    policy_path = bundle / "exported/policy.onnx"
    csv_path = bundle / "params/motion.csv"
    config = yaml.safe_load((bundle / "params/deploy.yaml").read_text())
    for file, expected in [(policy_path, manifest["bundle"]["policy_sha256"]),
                           (csv_path, manifest["bundle"]["motion_csv_sha256"])]:
        if sha(file) != expected:
            raise ValueError(f"official G1 dance asset SHA256 mismatch: {file}")
    motion = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    if motion.shape[1] != 36 or args.steps < 2 or args.steps > len(motion):
        raise ValueError("invalid official G1-29 reference length")
    mapping = np.asarray(config["joint_ids_map"], dtype=int)
    if sorted(mapping) != list(range(29)):
        raise ValueError("official BFS-to-SDK joint mapping is invalid")
    scale = np.asarray(config["actions"]["JointPositionAction"]["scale"], np.float32)
    offset = np.asarray(config["actions"]["JointPositionAction"]["offset"], np.float32)
    defaults = np.asarray(config["default_joint_pos"], np.float32)
    kp = np.asarray(config["stiffness"], np.float32)
    kd = np.asarray(config["damping"], np.float32)
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    if (model.nq, model.nv, model.nu) != (36, 35, 29) or not np.isclose(model.opt.timestep, 0.002):
        raise ValueError("CHOREO G1-29 MuJoCo scene contract changed")
    joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, 30)]
    expected_sdk = [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ]
    if joint_names != expected_sdk:
        raise ValueError("CHOREO MuJoCo joint order differs from the official SDK order")
    session = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
    if [(x.name, x.shape) for x in session.get_inputs()] != [("obs", [1, 154])]:
        raise ValueError("official policy observation contract changed")
    data = mujoco.MjData(model)
    data.qpos[:3] = motion[0, :3]
    data.qpos[3:7] = motion[0, 3:7][[3, 0, 1, 2]]
    data.qpos[7:] = motion[0, 7:]
    mujoco.mj_forward(model, data)
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    ref_root = Rotation.from_quat(motion[0, 3:7])
    actual_root = Rotation.from_quat(data.qpos[3:7][[1, 2, 3, 0]])
    align = yaw(torso(actual_root, data.qpos[7:])) * yaw(ref_root).inv()
    previous_action = np.zeros(29, np.float32)
    rows, velocity_rows, errors, max_actions = [], [], [], []
    for step in range(args.steps):
        ref = motion[step]
        ref_joint = ref[7:]
        ref_vel = (motion[min(step + 1, len(motion) - 1), 7:] - ref_joint) / 0.02
        joint = data.qpos[7:].copy()
        body_vel = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, pelvis_id, body_vel, 1)
        actual_torso = torso(Rotation.from_quat(data.qpos[3:7][[1, 2, 3, 0]]), joint)
        reference_torso = torso(Rotation.from_quat(ref[3:7]), ref_joint)
        relative = (align * reference_torso).inv() * actual_torso
        rot = relative.as_matrix().T
        anchor = np.asarray([rot[0, 0], rot[0, 1], rot[1, 0], rot[1, 1], rot[2, 0], rot[2, 1]])
        obs = np.concatenate([ref_joint[mapping], ref_vel[mapping], anchor, body_vel[:3],
                              joint[mapping] - defaults, data.qvel[6:][mapping], previous_action]).astype(np.float32)
        if obs.shape != (154,) or not np.isfinite(obs).all():
            raise RuntimeError(f"invalid policy observation at step {step}")
        action = session.run(None, {"obs": obs[None]})[0][0].astype(np.float32)
        if action.shape != (29,) or not np.isfinite(action).all():
            raise RuntimeError(f"invalid policy action at step {step}")
        target = np.empty(29, np.float32)
        target[mapping] = action * scale + offset
        max_actions.append(float(np.max(np.abs(action))))
        previous_action = action
        for _ in range(10):
            torque = kp * (target - data.qpos[7:]) - kd * data.qvel[6:]
            data.ctrl[:] = np.clip(torque, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            mujoco.mj_step(model, data)
        q = np.concatenate([data.qpos[:3], data.qpos[3:7][[1, 2, 3, 0]], data.qpos[7:]]).astype(np.float32)
        rows.append(q)
        velocity_rows.append(data.qvel.copy().astype(np.float32))
        errors.append(float(np.linalg.norm(data.qpos[7:] - ref_joint)))
        if not np.isfinite(q).all() or data.qpos[2] < 0.45:
            print(f"POLICY_PHYSICAL_FAILURE step={step} root_height={data.qpos[2]:.4f}", flush=True)
            break
        if (step + 1) % 50 == 0:
            print(f"POLICY_STEP {step + 1} height={data.qpos[2]:.4f} joint_error_norm={errors[-1]:.4f}", flush=True)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    qpos = np.asarray(rows)
    np.savez_compressed(out / "policy_episode_raw.npz", qpos=qpos, qvel=np.asarray(velocity_rows), joint_names=np.asarray(joint_names),
                        reference_qpos=motion[:len(qpos)], joint_error_norm=np.asarray(errors))
    report = {"key": args.key, "source_commit": "f7d36808f8c7e02d51dfda29de87c3f5ee01c4f0",
              "policy_sha256": sha(policy_path), "reference_sha256": sha(csv_path), "scene_sha256": sha(SCENE),
              "requested_steps": args.steps, "completed_steps": len(qpos), "fps": 50,
              "min_root_height_m": float(qpos[:, 2].min()), "mean_joint_error_norm": float(np.mean(errors)),
              "max_raw_action_abs": max(max_actions), "final_root_xy_m": qpos[-1, :2].tolist(),
              "failure_category": None if len(qpos) == args.steps else "physical",
              "simulator_note": "Existing Holosoma G1 29DoF MuJoCo scene; author used Isaac Lab and its own MuJoCo Sim2Sim"}
    (out / "policy_episode_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("POLICY_EPISODE_SUMMARY " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
