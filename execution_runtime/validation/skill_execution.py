"""Single-skill world/body metrics and trajectory collection at the Tracker interface."""
from pathlib import Path

import numpy as np

from execution_runtime.validation.assignment_metrics import body_tracking


def expected_control_steps(reference, spec):
    if spec.adapter_type == "gmt":
        import math
        from execution_runtime.tracker.gmt_runner import _ReferenceSampler
        sampler = _ReferenceSampler(reference.with_joint_order("gmt_g1_23").to_reference_frames())
        return max(1, math.ceil(sampler.length / (1 / spec.control_frequency_hz)))
    from execution_runtime.tracker.external import reference_to_g1_29
    count = len(reference_to_g1_29(reference, spec.control_frequency_hz)["qpos"])
    # These native environments reset at frame zero and execute the N-1 intervals.
    return max(1, count-1) if spec.adapter_type in {"opentrack", "humanoid_gpt"} else count


def skill_metrics(actual, reference, dt):
    result = body_tracking(actual, reference, dt)
    actual, reference = np.asarray(actual), np.asarray(reference)
    result["global_mpjpe_m"] = float(np.linalg.norm(actual[:, 1:] - reference[:, 1:], axis=-1).mean())
    result["root_velocity_error_mps"] = (
        float(np.linalg.norm(np.diff(actual[:, 0], axis=0) / dt
                             - np.diff(reference[:, 0], axis=0) / dt, axis=-1).mean())
        if len(actual) > 1 else None)
    return result


class SkillTrajectory:
    """Collect one chosen controller's actual reference and native physical states.

    The body list is named from the canonical GMT G1 model, including its root.
    The 23 articulated links are shared across all native models; wrists are not
    silently counted for one controller and omitted for another.
    """
    def __init__(self, adapter, reference, repo_root, directory):
        import mujoco
        self.adapter, self.reference = adapter, reference
        self.directory = Path(directory)
        self.dt = 1 / adapter.spec.control_frequency_hz
        common = mujoco.MjModel.from_xml_path(str(Path(repo_root) / "assets/robots/g1/g1.xml"))
        self.names = [mujoco.mj_id2name(common, mujoco.mjtObj.mjOBJ_BODY, i)
                      for i in range(1, common.nbody) if i == 1 or common.body_dofnum[i] > 0]
        if adapter.spec.adapter_type == "gmt":
            self.model = adapter.runner.model
        elif adapter.spec.adapter_type == "protomotions_gtp":
            # The official model is a fragment; its loader adds the referenced floor.
            import sys
            sys.path.insert(0, str(Path(repo_root) / adapter.spec.upstream_root))
            from pipeline.deploy.mujoco_runner import load_mujoco_model
            self.model, _ = load_mujoco_model(
                str(Path(repo_root) / adapter.spec.robot_model), adapter.spec.stiffness,
                adapter.spec.damping, 1 / adapter.spec.simulation_frequency_hz,
                Path(adapter.spec.checkpoint).parent)
        else:
            self.model = mujoco.MjModel.from_xml_path(str(Path(repo_root) / adapter.spec.robot_model))
        self.ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in self.names]
        if any(i < 0 for i in self.ids):
            raise ValueError("Tracker model is missing canonical named G1 bodies")
        self.actual, self.target, self.qpos, self.ref_qpos, self.qvel = [], [], [], [], []
        self.ground_contacts = []
        self.torso_tilt_deg = []
        self.actual_data, self.ref_data = mujoco.MjData(self.model), mujoco.MjData(self.model)
        self.native_path = self.directory / "native.npz"

    def record(self, qpos, ref_qpos, qvel=None):
        import mujoco
        self.actual_data.qpos[:] = qpos
        self.ref_data.qpos[:] = ref_qpos
        mujoco.mj_forward(self.model, self.actual_data)
        mujoco.mj_forward(self.model, self.ref_data)
        torso = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if torso < 0:
            raise ValueError("Native model lacks torso_link for tilt measurement")
        self.torso_tilt_deg.append(float(np.degrees(np.arccos(np.clip(
            self.actual_data.xmat[torso].reshape(3, 3)[2, 2], -1, 1)))))
        self.actual.append(self.actual_data.xpos[self.ids].copy())
        self.target.append(self.ref_data.xpos[self.ids].copy())
        self.qpos.append(np.asarray(qpos).copy())
        self.ref_qpos.append(np.asarray(ref_qpos).copy())
        if qvel is not None:
            self.qvel.append(np.asarray(qvel).copy())
        contacts = set()
        for contact in self.actual_data.contact:
            a, b = (int(self.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
            if a == 0 or b == 0:
                contacts.add(b if a == 0 else a)
        self.ground_contacts.append([int(i in contacts) for i in self.ids])

    def kwargs(self):
        if self.adapter.spec.adapter_type != "gmt":
            return {"trajectory_output_path": str(self.native_path)}
        from execution_runtime.tracker.gmt_runner import _ReferenceSampler
        runner = self.adapter.runner
        sampler = _ReferenceSampler(self.reference.with_joint_order("gmt_g1_23").to_reference_frames())
        def sample(**event):
            pos, quat, joints, _ = runner._sample_reference_at_step(sampler, event["step"])
            qref = runner.data.qpos.copy()
            qref[:3], qref[3:7], qref[7:] = pos, quat[[3, 0, 1, 2]], joints
            self.record(runner.data.qpos, qref, runner.data.qvel)
        return {"step_callback": sample}

    def finish_external(self):
        if self.adapter.spec.adapter_type == "gmt" or not self.native_path.exists():
            return
        import mujoco
        from execution_runtime.tracker.external import reference_to_g1_29, G1_29_JOINT_NAMES
        with np.load(self.native_path, allow_pickle=False) as trace:
            canonical = "evaluation_qpos" in trace or self.adapter.spec.adapter_type == "sonic"
            native = trace["evaluation_qpos"] if "evaluation_qpos" in trace else trace["qpos"]
            refs = trace["reference_qpos"] if "reference_qpos" in trace else None
            velocities = trace["evaluation_qvel"] if "evaluation_qvel" in trace else None
            if "control_dt" in trace and not np.isclose(float(trace["control_dt"]), self.dt):
                raise ValueError("Native trace control interval differs from Tracker profile")
        if refs is None:
            refs = reference_to_g1_29(self.reference, self.adapter.spec.control_frequency_hz)["qpos"]
        if len(native) > len(refs):
            raise ValueError("Native trajectory exceeds time-aligned reference")
        joints = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in G1_29_JOINT_NAMES]
        if any(j < 0 for j in joints):
            raise ValueError("Native model lacks named G1 joints")
        addresses = [int(self.model.jnt_qposadr[j]) for j in joints]
        velocity_addresses = [int(self.model.jnt_dofadr[j]) for j in joints]
        for index, (qpos, ref) in enumerate(zip(native, refs)):
            qref = self.model.qpos0.copy()
            qref[:7], qref[addresses] = ref[:7], ref[7:]
            velocity = velocities[index] if velocities is not None else None
            if canonical:
                mapped = self.model.qpos0.copy()
                mapped[:7], mapped[addresses] = qpos[:7], qpos[7:]
                qpos = mapped
                if velocity is not None:
                    mapped_velocity = np.zeros(self.model.nv)
                    mapped_velocity[:6], mapped_velocity[velocity_addresses] = velocity[:6], velocity[6:]
                    velocity = mapped_velocity
            self.record(qpos, qref, velocity)

    def save(self):
        arrays = dict(executed_world_body_pos=np.asarray(self.actual, dtype=np.float32),
                      reference_world_body_pos=np.asarray(self.target, dtype=np.float32),
                      executed_qpos=np.asarray(self.qpos, dtype=np.float32),
                      reference_qpos=np.asarray(self.ref_qpos, dtype=np.float32),
                      executed_qvel=np.asarray(self.qvel, dtype=np.float32),
                      ground_contact_body=np.asarray(self.ground_contacts, dtype=np.uint8),
                      torso_tilt_deg=np.asarray(self.torso_tilt_deg),
                      reference_time_s=np.arange(len(self.actual)) * self.dt,
                      body_names=np.asarray(self.names), dt=self.dt)
        np.savez_compressed(self.directory / "trace.npz", **arrays)
        return skill_metrics(self.actual, self.target, self.dt) if self.actual else {}
