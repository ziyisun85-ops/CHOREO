"""Recording and diagnostics for real MuJoCo rollouts (no acceptance promotion)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class Trace:
    def __init__(self, model, output: Path, joint_ids=None):
        import mujoco
        self.model, self.output = model, output
        self.rows = []
        self.reference_data = mujoco.MjData(model)
        self.joint_ids = np.asarray(joint_ids if joint_ids is not None else
                                    np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE))

    def record(self, data, *, ref_qpos, action, observation, target, ref_index):
        import mujoco
        self.reference_data.qpos[:] = ref_qpos
        mujoco.mj_forward(self.model, self.reference_data)
        contact_force = np.zeros(self.model.nbody)
        force = np.zeros(6)
        for i in range(data.ncon):
            mujoco.mj_contactForce(self.model, data, i, force)
            for geom in [data.contact[i].geom1, data.contact[i].geom2]:
                contact_force[self.model.geom_bodyid[geom]] += np.linalg.norm(force[:3])
        # Copies must precede the next physics step: mjData views are mutable.
        self.rows.append({"qpos": data.qpos.copy(), "qvel": data.qvel.copy(),
                          "ctrl": data.ctrl.copy(), "time": float(data.time),
                          "reference_qpos": np.asarray(ref_qpos).copy(),
                          "action": np.asarray(action).copy(),
                          "observation": np.asarray(observation).reshape(-1).copy(),
                          "target": np.asarray(target).copy(), "reference_index": int(ref_index),
                          "contact_count": int(data.ncon), "body_contact_force_norm": contact_force,
                          "body_pos_w": data.xpos.copy(),
                          "reference_body_pos_w": self.reference_data.xpos.copy()})

    def begin(self, data):
        np.savez_compressed(self.output / "initial_state.npz", qpos=data.qpos.copy(),
                            qvel=data.qvel.copy(), ctrl=data.ctrl.copy(), time=float(data.time))

    def save(self, *, expected_steps: int, policy_dt: float, native_termination=None) -> dict:
        import mujoco
        arrays = {key: np.asarray([r[key] for r in self.rows]) for key in self.rows[0]} if self.rows else {}
        arrays["joint_names"] = np.array([mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, int(j))
                                          for j in self.joint_ids])
        arrays["joint_qpos_addresses"] = self.model.jnt_qposadr[self.joint_ids].copy()
        arrays["joint_ranges"] = self.model.jnt_range[self.joint_ids].copy()
        arrays["joint_limited"] = self.model.jnt_limited[self.joint_ids].copy()
        arrays["body_names"] = np.array([mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
                                         for i in range(self.model.nbody)])
        np.savez_compressed(self.output / "trace.npz", **arrays)
        n = len(self.rows)
        finite = bool(n and all(np.isfinite(v).all() for k, v in arrays.items() if v.dtype.kind in "fi"))
        result = {"executed_steps": n, "expected_steps": expected_steps,
                  "policy_dt": policy_dt, "completed": n == expected_steps,
                  "finite": finite, "native_termination": native_termination,
                  "normal_use": "not_proven", "contact_labels": "unknown",
                  "note": "native reference diagnostic; not arbitrary human-motion admission"}
        if finite:
            q, ref = arrays["qpos"], arrays["reference_qpos"]
            # Root quaternion is MuJoCo wxyz. Rotation of local z onto world z.
            tilt = np.arccos(np.clip(1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2), -1, 1))
            # Explicit diagnostic thresholds, not a tuned pass gate.
            low = q[:, 2] < .5 * ref[0, 2]
            tilted = tilt > np.deg2rad(60)
            longest = run = 0
            for value in low | tilted:
                run = run + 1 if value else 0
                longest = max(longest, run)
            adr = arrays["joint_qpos_addresses"]
            limits = arrays["joint_ranges"]
            excess = np.maximum(np.maximum(limits[:, 0] - q[:, adr], q[:, adr] - limits[:, 1]), 0)
            excess[:, ~arrays["joint_limited"].astype(bool)] = 0
            result.update({"duration_s": float(arrays["time"][-1]),
                           "persistent_fall": longest * policy_dt >= .5,
                           "longest_fall_s": longest * policy_dt,
                           "fall_definition": "root < 0.5 * initial reference height or root tilt > 60deg for >= 0.5s",
                           "root_min_height_m": float(q[:, 2].min()),
                           "root_path_rmse_m": float(np.sqrt(np.mean(np.sum((q[:, :2] - ref[:, :2]) ** 2, axis=1)))),
                           "root_xyz_rmse_m": float(np.sqrt(np.mean(np.sum((q[:, :3] - ref[:, :3]) ** 2, axis=1)))),
                           "joint_rmse_rad": float(np.sqrt(np.mean((q[:, adr] - ref[:, adr]) ** 2))),
                           "max_joint_limit_excess_rad": float(excess.max()),
                           "contact_steps": int(np.count_nonzero(arrays["contact_count"]))})
            names = arrays["body_names"]
            ends = [i for i, name in enumerate(names) if any(part in name.lower() for part in ["foot", "ankle", "hand", "elbow"]) ]
            result["end_effector_bodies"] = names[ends].tolist()
            result["end_effector_position_rmse_m"] = float(np.sqrt(np.mean(np.sum(
                (arrays["body_pos_w"][:, ends] - arrays["reference_body_pos_w"][:, ends]) ** 2, axis=-1)))) if ends else None
            result["joint_limits_satisfied"] = bool(excess.max() <= 1e-5)
            result["full_duration_no_fall"] = bool(n == expected_steps and longest * policy_dt < .5 and native_termination is None)
        dump(self.output / "metrics.json", result)
        return result
