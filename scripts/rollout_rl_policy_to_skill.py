"""Export an RL policy rollout to a Skill library entry.

Modes (from the source config):
  placeholder  validate adapter wiring with a marked placeholder entry
               (named "<skill_name>_placeholder"); no policy assets needed.
  real         roll out the configured RL policy offline and record the
               simulated trajectory. Currently supported method:
               gmt_reference_tracking (GMT RL tracking policy driven by a
               reference skill in MuJoCo). A missing policy asset is an
               explicit, recorded skip (exit 0).

Rollouts always happen offline in this script; no RL policy is executed inside
the CHOREO runtime loop.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
from execution_runtime.gmt_motion_adapter import get_kinematic_frame
from execution_runtime.reference_ops import (
    interpolate_reference_frames,
    slice_motion_to_reference_frames,
)
from source_adapter.skill import load_skill, save_skill
from source_adapter.rl.rl_policy_rollout import (
    RLPolicyRolloutAdapter,
    RLRolloutRecording,
    RLRolloutSourceConfig,
    make_placeholder_recording,
)
from task_plan.skill_registry import SkillRegistry

EXIT_OK = 0
EXIT_ERROR = 1


class RecordingGMTRunner(GMTTrackingRunner):
    """GMT runner that records simulated states + contacts during track().

    track() calls _capture_runtime_diagnostics(state) exactly once per control
    step with the freshly read RobotState, so overriding it captures the
    rollout trajectory without modifying the runner's control loop.
    (get_robot_state() is not a safe hook: _has_fallen() also calls it.)
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recording_active = False
        self.recorded_states = []
        self.recorded_contacts = []

    def start_recording(self):
        self.recorded_states = []
        self.recorded_contacts = []
        self.recording_active = True

    def stop_recording(self):
        self.recording_active = False

    def _capture_runtime_diagnostics(self, state):
        diagnostics = super()._capture_runtime_diagnostics(state)
        if self.recording_active:
            self.recorded_states.append(state)
            contacts = diagnostics.get("foot_contacts") or {}
            self.recorded_contacts.append(
                [float(bool(contacts.get("left"))), float(bool(contacts.get("right")))]
            )
        return diagnostics


def recording_from_states(states, contacts, fps: float) -> RLRolloutRecording:
    """Pack recorded RobotStates into the Skill storage conventions."""
    qpos_rows = []
    qvel_rows = []
    for state in states:
        w, x, y, z = state.root_quat  # MuJoCo wxyz
        qpos_rows.append(
            np.concatenate([state.root_pos, [x, y, z, w], state.dof_pos])  # store xyzw
        )
        qvel_rows.append(
            np.concatenate([state.root_lin_vel, state.root_ang_vel, state.dof_vel])
        )
    n = len(qpos_rows)
    contact_rows = np.asarray(contacts[:n], dtype=np.float32) if contacts else None
    return RLRolloutRecording(
        qpos=np.asarray(qpos_rows, dtype=np.float32),
        qvel=np.asarray(qvel_rows, dtype=np.float32),
        fps=float(fps),
        contacts=contact_rows,
        placeholder=False,
    )


def run_real_gmt_rollout(
    config: RLRolloutSourceConfig,
    output_root: str,
    seed: int = 0,
    initial_noise_std: float = 0.0,
) -> int:
    harness = yaml.safe_load(
        (REPO_ROOT / "configs" / "harness.yaml").read_text(encoding="utf-8")
    )
    gmt_cfg = harness.get("gmt") or {}
    recording_fps = 1.0 / config.control_dt
    if abs(recording_fps - config.fps) > 1e-6:
        raise ValueError(
            f"RL rollout source config {config.config_path} key rollout.fps "
            f"({config.fps}) must equal 1/control_dt ({recording_fps}) because the "
            f"recording rate is the control rate"
        )

    registry = SkillRegistry.from_yaml(str(REPO_ROOT / "configs" / "skills.yaml"))
    reference_spec = registry.get(config.reference_skill)
    reference_entry = reference_spec.library_entry or reference_spec.name
    library_root = (harness.get("skill") or {}).get(
        "library_root", "assets/actions/skills"
    )
    reference_motion = load_skill(library_root, reference_entry).to_gmt_motion()
    start_frame = int(reference_spec.default_start_frame)
    if config.reference_mode == "hold_start_frame":
        hold_frame = get_kinematic_frame(reference_motion, start_frame)
        num_frames = max(2, int(round(config.duration_seconds * reference_motion.fps)))
        reference_frames = interpolate_reference_frames(
            hold_frame, hold_frame, num_frames=num_frames, fps=reference_motion.fps
        )
    else:
        duration_frames = min(
            reference_motion.num_frames,
            max(2, int(round(config.duration_seconds * reference_motion.fps))),
        )
        reference_frames = slice_motion_to_reference_frames(
            reference_motion, start_frame, duration_frames
        )

    runner = RecordingGMTRunner(
        gmt_root=gmt_cfg.get("root"),
        robot=config.robot,
        device=gmt_cfg.get("device", "auto"),
        model_path=config.model_path,
        policy_path=config.policy_path,
        fall_config=harness.get("fall_detection"),
    )
    runner.initialize()

    # Pre-roll (not recorded): reset to the reference start pose and let the
    # policy settle with an action ramp, mirroring initial_stabilization.
    stand_frame = get_kinematic_frame(
        reference_motion, int(reference_spec.default_start_frame)
    )
    preroll_frames = interpolate_reference_frames(
        stand_frame, stand_frame, num_frames=45, fps=reference_motion.fps
    )
    runner.reset_to_reference_frame(preroll_frames)
    preroll = runner.track(
        preroll_frames,
        action_ramp_steps=int(config.action_ramp_frames),
        segment_label="rl_rollout_preroll",
    )
    if not preroll.success:
        print(f"ERROR: rollout pre-roll failed: {preroll.failed_reason}")
        return EXIT_ERROR

    if initial_noise_std < 0.0 or not np.isfinite(initial_noise_std):
        raise ValueError("initial_noise_std must be finite and non-negative")
    if initial_noise_std:
        state = runner.get_robot_state()
        rng = np.random.default_rng(seed)
        state.dof_pos += rng.normal(0.0, initial_noise_std, state.dof_pos.shape)
        state.dof_vel += rng.normal(0.0, initial_noise_std, state.dof_vel.shape)
        state.root_lin_vel += rng.normal(0.0, initial_noise_std, 3)
        state.root_ang_vel += rng.normal(0.0, initial_noise_std, 3)
        runner.reset_to_robot_state(state)

    runner.start_recording()
    result = runner.track(reference_frames, segment_label=f"rl_rollout_{config.skill_name}")
    runner.stop_recording()
    if not result.success:
        print(f"ERROR: rollout failed ({result.failed_reason}); nothing exported.")
        return EXIT_ERROR

    recording = recording_from_states(
        runner.recorded_states, runner.recorded_contacts, recording_fps
    )
    conversion_started_ns = time.perf_counter_ns()
    adapter = RLPolicyRolloutAdapter(config)
    motion = adapter.convert(recording)
    motion.source.metadata.update(
        {
            "method": config.method,
            "generator": "gmt_tracking_policy",
            "reference_skill": config.reference_skill,
            "reference_mode": config.reference_mode,
            "reference_asset": f"skill:{reference_entry}",
            "preroll_frames": 45,
            "action_ramp_frames": int(config.action_ramp_frames),
            "qvel_source": "mujoco_qvel_direct",
        }
    )
    motion.tracker_audit["gmt_g1"] = {
        "status": "generated_by_gmt_g1_rollout",
        "source": "rl_policy_rollout_adapter",
        "rollout_success": bool(result.success),
        "rollout_frames": int(result.num_frames),
        "rollout_maje": float(result.metrics.maje) if result.metrics else None,
        "rollout_success_margin": (
            float(result.metrics.success_margin) if result.metrics else None
        ),
    }
    entry_dir = save_skill(motion, output_root)
    load_skill(output_root, entry_dir.name)
    conversion_ns = time.perf_counter_ns() - conversion_started_ns
    print("REAL ROLLOUT: exported simulated GMT policy trajectory.")
    print(f"entry: {motion.name}")
    print(f"frames: {motion.num_frames} @ {motion.fps:.1f} fps")
    print(f"source.type: {motion.source.type}  method: {config.method}")
    print(f"role: skill_type={motion.role.skill_type} "
          f"recovery_tag={motion.role.recovery_tag} "
          f"target_safe_state={motion.role.target_safe_state}")
    print(f"rollout metrics: maje={motion.tracker_audit['gmt_g1']['rollout_maje']:.4f} "
          f"success_margin={motion.tracker_audit['gmt_g1']['rollout_success_margin']:.4f}")
    print(f"written to: {entry_dir}")
    print(f"EXPORTED_SKILL_PATH={entry_dir}")
    print(f"CONVERSION_NS={conversion_ns}")
    return EXIT_OK


def run_unitree_velocity_rollout(
    config: RLRolloutSourceConfig,
    output_root: str,
    request: dict,
    *,
    seed: int = 0,
) -> int:
    """Headless recorder for Unitree RL Gym's official G1 deployment policy."""
    import mujoco
    import torch

    if config.dof != 12 or config.joint_order != "unitree_g1_12":
        raise ValueError("unitree_velocity_command requires dof=12 and joint_order=unitree_g1_12")
    rollout = dict(config.raw.get("rollout") or {})
    unitree = dict(rollout.get("unitree_deployment") or {})
    required = ["kps", "kds", "default_angles", "cmd_scale"]
    missing = [key for key in required if key not in unitree]
    if missing:
        raise ValueError(f"Unitree rollout config is missing unitree_deployment keys: {missing}")

    model_path = Path(config.model_path)
    policy_path = Path(config.policy_path)
    if not model_path.is_absolute():
        model_path = REPO_ROOT / model_path
    if not policy_path.is_absolute():
        policy_path = REPO_ROOT / policy_path
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    simulation_dt = float(unitree.get("simulation_dt", 0.002))
    control_decimation = int(unitree.get("control_decimation", 10))
    model.opt.timestep = simulation_dt
    control_dt = simulation_dt * control_decimation
    if abs(control_dt - config.control_dt) > 1e-9:
        raise ValueError(
            f"Unitree deployment control_dt={control_dt} does not match config {config.control_dt}"
        )

    conditions = dict(request.get("input_conditions") or {})
    command = np.asarray(
        [
            conditions.get("linear_velocity_x", 0.0),
            conditions.get("linear_velocity_y", 0.0),
            conditions.get("yaw_rate", 0.0),
        ],
        dtype=np.float32,
    )
    duration = request.get("requested_duration_s")
    cycles_requested = request.get("cycle_count")
    target_angle = request.get("target_angle_deg")
    modes = [duration is not None, cycles_requested is not None, target_angle is not None]
    if sum(modes) != 1:
        raise ValueError(
            "Unitree velocity request requires exactly one duration, cycle_count, or target_angle_deg"
        )
    if target_angle is not None and abs(float(command[2])) < 1e-6:
        command[2] = float(np.sign(float(target_angle)) or 1.0) * 0.6
    requested_command = command.copy()

    max_duration = request.get("max_duration_s")
    if duration is not None:
        max_steps = max(2, int(round(float(duration) / control_dt)))
    elif max_duration is not None:
        max_steps = max(2, int(round(float(max_duration) / control_dt)))
    elif cycles_requested is not None:
        max_steps = int(round((float(cycles_requested) * 1.6 + 2.0) / control_dt))
    else:
        max_steps = int(
            round((abs(float(target_angle)) / max(10.0, abs(float(command[2])) * 40.0) + 4.0) / control_dt)
        )

    kps = np.asarray(unitree["kps"], dtype=np.float32)
    kds = np.asarray(unitree["kds"], dtype=np.float32)
    default_angles = np.asarray(unitree["default_angles"], dtype=np.float32)
    cmd_scale = np.asarray(unitree["cmd_scale"], dtype=np.float32)
    if any(values.shape != (12,) for values in (kps, kds, default_angles)):
        raise ValueError("Unitree kps, kds, and default_angles must each contain 12 values")
    action_scale = float(unitree.get("action_scale", 0.25))
    policy = torch.jit.load(str(policy_path), map_location="cpu")
    policy.eval()
    action = np.zeros(12, dtype=np.float32)
    target_dof_pos = default_angles.copy()
    obs = np.zeros(47, dtype=np.float32)

    data.qpos[7:] = default_angles
    noise_std = float(rollout.get("initial_noise_std", 0.0) or 0.0)
    if noise_std:
        data.qpos[7:] += np.random.default_rng(seed).normal(0.0, noise_std, 12)
    mujoco.mj_forward(model, data)

    def gravity_orientation(quat_wxyz: np.ndarray) -> np.ndarray:
        w, x, y, z = quat_wxyz
        return np.asarray(
            [2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)],
            dtype=np.float32,
        )

    left_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    right_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    def contacts() -> tuple[bool, bool]:
        found = [False, False]
        for index in range(data.ncon):
            contact = data.contact[index]
            bodies = {
                int(model.geom_bodyid[contact.geom1]),
                int(model.geom_bodyid[contact.geom2]),
            }
            found[0] = found[0] or left_body in bodies
            found[1] = found[1] or right_body in bodies
        return bool(found[0]), bool(found[1])

    def yaw_deg() -> float:
        w, x, y, z = data.qpos[3:7]
        return float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))

    qpos_rows = []
    qvel_rows = []
    contact_rows = []
    cycles = 0
    previous_phase = 0.0
    previous_left = contacts()[0]
    initial_yaw = yaw_deg()
    yaw_unwrapped = initial_yaw
    previous_yaw = initial_yaw
    settling_steps = int(round(float(rollout.get("settling_seconds", 1.0)) / control_dt))
    settle_remaining = None

    for control_step in range(max_steps):
        for _ in range(control_decimation):
            data.ctrl[:] = (target_dof_pos - data.qpos[7:]) * kps - data.qvel[6:] * kds
            mujoco.mj_step(model, data)

        qj = (data.qpos[7:] - default_angles) * float(unitree.get("dof_pos_scale", 1.0))
        dqj = data.qvel[6:] * float(unitree.get("dof_vel_scale", 0.05))
        omega = data.qvel[3:6] * float(unitree.get("ang_vel_scale", 0.25))
        phase = ((control_step + 1) * control_dt) % float(unitree.get("period", 0.8))
        phase /= float(unitree.get("period", 0.8))
        if phase < previous_phase:
            cycles += 1
        previous_phase = phase
        obs[:3] = omega
        obs[3:6] = gravity_orientation(data.qpos[3:7])
        obs[6:9] = command * cmd_scale
        obs[9:21] = qj
        obs[21:33] = dqj
        obs[33:45] = action
        obs[45:47] = [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]
        with torch.no_grad():
            action = policy(torch.from_numpy(obs).unsqueeze(0)).numpy().squeeze().astype(np.float32)
        target_dof_pos = action * action_scale + default_angles

        left, right = contacts()
        previous_left = left
        current_yaw = yaw_deg()
        delta = (current_yaw - previous_yaw + 180.0) % 360.0 - 180.0
        yaw_unwrapped += delta
        previous_yaw = current_yaw

        w, x, y, z = data.qpos[3:7]
        qpos_rows.append(np.concatenate([data.qpos[:3], [x, y, z, w], data.qpos[7:]]))
        qvel_rows.append(np.asarray(data.qvel, dtype=np.float32).copy())
        contact_rows.append([float(left), float(right)])

        if cycles_requested is not None and cycles >= int(cycles_requested):
            break
        if target_angle is not None:
            reached = (
                yaw_unwrapped - initial_yaw >= float(target_angle)
                if float(target_angle) > 0
                else yaw_unwrapped - initial_yaw <= float(target_angle)
            )
            if reached and settle_remaining is None:
                command[:] = 0.0
                settle_remaining = settling_steps
            if settle_remaining is not None:
                settle_remaining -= 1
                if settle_remaining <= 0:
                    break

    if cycles_requested is not None and cycles < int(cycles_requested):
        print(f"ERROR: Unitree rollout reached only {cycles}/{cycles_requested} cycles")
        return EXIT_ERROR
    if target_angle is not None:
        achieved = yaw_unwrapped - initial_yaw
        tolerance = max(5.0, 0.05 * abs(float(target_angle)))
        if abs(achieved - float(target_angle)) > tolerance:
            print(f"ERROR: Unitree rollout yaw {achieved:.2f} missed {target_angle} by more than {tolerance:.2f}")
            return EXIT_ERROR

    recording = RLRolloutRecording(
        qpos=np.asarray(qpos_rows, dtype=np.float32),
        qvel=np.asarray(qvel_rows, dtype=np.float32),
        fps=1.0 / control_dt,
        contacts=np.asarray(contact_rows, dtype=np.float32),
    )
    conversion_started_ns = time.perf_counter_ns()
    motion = RLPolicyRolloutAdapter(config).convert(recording)
    motion.source.metadata.update(
        {
            "method": config.method,
            "generator": "unitree_rl_gym_g1_velocity",
            "generation_request": request,
            "command": requested_command.tolist(),
            "detected_cycles": cycles,
            "achieved_angle_deg": yaw_unwrapped - initial_yaw,
            "upstream_revision": config.raw.get("upstream_revision"),
        }
    )
    entry_dir = save_skill(motion, output_root)
    load_skill(output_root, entry_dir.name)
    conversion_ns = time.perf_counter_ns() - conversion_started_ns
    print(f"REAL ROLLOUT: exported Unitree command-policy trajectory to {entry_dir}")
    print(f"EXPORTED_SKILL_PATH={entry_dir}")
    print(f"CONVERSION_NS={conversion_ns}")
    return EXIT_OK


def run_sunny_g1_velocity_rollout(
    config: RLRolloutSourceConfig,
    output_root: str,
    request: dict,
) -> int:
    """Record the frozen official G1-29 ONNX command policy, then export its Skill."""
    from source_adapter.rl.sunny_g1_rollout import rollout

    recording, diagnostics = rollout(config, request, repo_root=REPO_ROOT)
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    motion = RLPolicyRolloutAdapter(config).convert(recording)
    motion.source.metadata.update({
        "method": config.method,
        "generator": "sunny_g1_visuomotor_ppo",
        "policy_repository": "https://github.com/SunnyDeshpande/visuomotor-rl-humanoid-locomotion",
        "policy_revision": config.raw.get("upstream_revision"),
        "source_policy_dof": 29,
        "policy_input_dimension": 242,
        "generation_request": request,
        "rollout_diagnostics": diagnostics,
        "native_recording": "native_policy_recording.npz",
    })
    entry = save_skill(motion, output_root)
    load_skill(output_root, entry.name, joint_order="gmt_g1_23")
    np.savez_compressed(entry / "native_policy_recording.npz",
                        qpos=recording.qpos, qvel=recording.qvel,
                        contacts=recording.contacts)
    (entry / "rollout_report.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"REAL ROLLOUT: exported Sunny G1-29 PPO trajectory to {entry}")
    print(f"EXPORTED_SKILL_PATH={entry}")
    return EXIT_OK


def run_tfg_risknav_g1_velocity_rollout(config: RLRolloutSourceConfig, output_root: str, request: dict) -> int:
    """Export a frozen G1 locomotion policy episode through the RL Skill adapter."""
    from source_adapter.rl.tfg_risknav_rollout import rollout

    recording, report = rollout(config, request, repo_root=REPO_ROOT)
    motion = RLPolicyRolloutAdapter(config).convert(recording)
    motion.source.metadata.update({
        "generator": "tfg_g1_risknav_ppo",
        "policy_repository": "https://github.com/TFGUnitreeG1/unitree-g1-risk-aware-navigation",
        "policy_revision": config.raw["upstream_revision"],
        "official_policy_sha256": config.raw["policy"]["sha256"],
        "generation_request": request,
        "rollout_diagnostics": report,
    })
    entry = save_skill(motion, output_root)
    load_skill(output_root, entry.name, joint_order="gmt_g1_23")
    np.savez_compressed(entry / "native_policy_recording.npz",
                        qpos=recording.qpos, qvel=recording.qvel, contacts=recording.contacts)
    (entry / "rollout_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"REAL ROLLOUT: exported frozen TFG G1 PPO trajectory to {entry}")
    print(f"EXPORTED_SKILL_PATH={entry}")
    return EXIT_OK


def run_pmt_g1_reference_rollout(config: RLRolloutSourceConfig, output_root: str, request: dict) -> int:
    """Record one frozen PMT Isaac Lab episode and export native G1-29 SkillMotion."""
    from source_adapter.rl.pmt_g1_rollout import rollout

    recording, report = rollout(config, request, repo_root=REPO_ROOT, output_root=Path(output_root))
    motion = RLPolicyRolloutAdapter(config).convert(recording)
    motion.source.metadata.update({
        "generator": "pmt_multimotionv2_flat_ppo",
        "policy_repository": "https://github.com/Mondo-Robotics/PMT",
        "policy_revision": config.raw["upstream_revision"],
        "reference_motion": config.raw["rollout"]["reference_motion_path"],
        "reference_motion_sha256": config.raw["rollout"]["reference_motion_sha256"],
        "seed": report["seed"], "official_task": report["task"],
        "original_isaaclab_recording": str(Path(output_root) / "policy_episode_raw.npz"),
        "official_tracking_diagnostics": {k: report[k] for k in (
            "done_count", "mean_joint_error_norm", "mean_anchor_error_m", "min_root_height_m")},
    })
    entry = save_skill(motion, output_root)
    load_skill(output_root, entry.name, joint_order="gmt_g1_23")
    print(f"REAL ROLLOUT: exported PMT G1-29 PPO trajectory to {entry}")
    print(f"EXPORTED_SKILL_PATH={entry}")
    return EXIT_OK


def run_g1_dance_key3_rollout(config: RLRolloutSourceConfig, output_root: str, request: dict) -> int:
    """Record the frozen key-3 dance policy, then export its actual G1-29 trajectory."""
    from source_adapter.rl.g1_dance_rollout import rollout

    recording, report = rollout(config, request, repo_root=REPO_ROOT, output_root=Path(output_root))
    motion = RLPolicyRolloutAdapter(config).convert(recording)
    motion.source.metadata.update({
        "generator": "g1_dance_pipeline_key3_ppo",
        "policy_repository": "https://github.com/guoshuhao066-code/g1-dance-pipeline",
        "policy_revision": config.raw["upstream_revision"],
        "official_policy_sha256": report["policy_sha256"],
        "reference_motion": config.raw["rollout"]["reference_motion_path"],
        "reference_motion_sha256": report["reference_sha256"],
        "recording": str(Path(output_root) / "policy_episode_raw.npz"),
        "simulator_note": report["simulator_note"],
        "policy_diagnostics": {key: report[key] for key in (
            "completed_steps", "min_root_height_m", "mean_joint_error_norm", "max_raw_action_abs")},
    })
    entry = save_skill(motion, output_root)
    load_skill(output_root, entry.name, joint_order="gmt_g1_23")
    print(f"REAL ROLLOUT: exported G1 Dance Pipeline key-3 PPO trajectory to {entry}")
    print(f"EXPORTED_SKILL_PATH={entry}")
    return EXIT_OK


def run_pushable_g1_velocity_rollout(config: RLRolloutSourceConfig, output_root: str, request: dict) -> int:
    """Record the official frozen G1 PPO command policy in its exact MuJoCo scene."""
    from source_adapter.rl.pushable_g1_rollout import rollout

    recording, report = rollout(config, request, repo_root=REPO_ROOT)
    motion = RLPolicyRolloutAdapter(config).convert(recording)
    motion.source.metadata.update({
        "generator": "pushable_g1_walk_ppo",
        "policy_repository": "https://github.com/mottopanikeiku/pushable",
        "policy_revision": config.raw["upstream_revision"],
        "official_policy_sha256": report["policy_sha256"],
        "generation_request": request,
        "rollout_diagnostics": report,
    })
    entry = save_skill(motion, output_root)
    load_skill(output_root, entry.name, joint_order="gmt_g1_23")
    np.savez_compressed(entry / "native_policy_recording.npz",
                        qpos=recording.qpos, qvel=recording.qvel, contacts=recording.contacts)
    (entry / "rollout_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"REAL ROLLOUT: exported Pushable G1-29 PPO trajectory to {entry}")
    print(f"EXPORTED_SKILL_PATH={entry}")
    return EXIT_OK


def run_falcon_g1_velocity_rollout(config: RLRolloutSourceConfig, output_root: str, request: dict) -> int:
    """Record frozen FALCON ONNX G1-29 policy in an isolated MuJoCo process."""
    from source_adapter.rl.falcon_g1_rollout import rollout

    recording, report = rollout(config, request, repo_root=REPO_ROOT, output_root=Path(output_root))
    motion = RLPolicyRolloutAdapter(config).convert(recording)
    motion.source.metadata.update({
        "generator": "falcon_g1_ppo",
        "policy_repository": "https://github.com/LeCAR-Lab/FALCON",
        "policy_revision": config.raw["upstream_revision"],
        "official_policy_sha256": report["policy_sha256"],
        "generation_request": request,
        "rollout_diagnostics": report,
    })
    entry = save_skill(motion, output_root)
    load_skill(output_root, entry.name, joint_order="gmt_g1_23")
    np.savez_compressed(entry / "native_policy_recording.npz",
                        qpos=recording.qpos, qvel=recording.qvel, contacts=recording.contacts)
    (entry / "rollout_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"REAL ROLLOUT: exported FALCON G1-29 PPO trajectory to {entry}")
    print(f"EXPORTED_SKILL_PATH={entry}")
    return EXIT_OK


def run_dribbleamp_g1_rollout(config: RLRolloutSourceConfig, output_root: str, request: dict) -> int:
    """Export a tested frozen DribbleAMP soccer episode as a robot-only G1 skill."""
    from source_adapter.rl.dribbleamp_g1_rollout import rollout

    recording, report, raw = rollout(config, request, repo_root=REPO_ROOT, output_root=Path(output_root))
    motion = RLPolicyRolloutAdapter(config).convert(recording)
    motion.source.metadata.update({
        "generator": "dribbleamp_g1_amp_ppo",
        "policy_repository": "https://github.com/ErykHalicki/DribbleAMP",
        "policy_revision": config.raw["upstream_revision"],
        "official_policy_sha256": report["policy_sha256"],
        "generation_request": request,
        "rollout_diagnostics": report,
        "ball_trajectory_scope": "official_source_environment_only; CHOREO replay has no ball",
    })
    entry = save_skill(motion, output_root)
    load_skill(output_root, entry.name, joint_order="gmt_g1_23")
    with np.load(raw, allow_pickle=False) as source:
        start, end = report["source_window_frames"]
        np.savez_compressed(entry / "source_ball_recording.npz",
                            pos=source["ball_pos"][start:end],
                            vel=source["ball_vel"][start:end],
                            target_velocity=source["target_velocity"][start:end])
    (entry / "rollout_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"REAL ROLLOUT: exported DribbleAMP G1-29 soccer-conditioned trajectory to {entry}")
    print(f"EXPORTED_SKILL_PATH={entry}")
    return EXIT_OK


def run_unitree_rl_mjlab_peru_rollout(config: RLRolloutSourceConfig, output_root: str, request: dict) -> int:
    """Export a frozen Caporal reference-tracking policy episode."""
    from source_adapter.rl.unitree_rl_mjlab_peru_rollout import rollout

    recording, report = rollout(config, request, repo_root=REPO_ROOT, output_root=Path(output_root))
    motion = RLPolicyRolloutAdapter(config).convert(recording)
    motion.source.metadata.update({
        "generator": "unitree_rl_mjlab_peru_caporal_ppo",
        "policy_repository": "https://github.com/josue99999/unitree_rl_mjlab_peru",
        "policy_revision": report["source_commit"],
        "policy_sha256": report["checkpoint_sha256"],
        "reference_sha256": report["reference_sha256"],
        "reference_segment": report["case"],
        "native_rollout_trial_key": report["trial_key"],
        "native_rollout_raw": report["raw_path"],
        "native_rollout_steps": report["steps_completed"],
    })
    motion.semantic_metadata["description"] = (
        f"Frozen Caporal G1 PPO policy execution, {report['case']} dance segment."
    )
    entry = save_skill(motion, output_root)
    load_skill(output_root, entry.name, joint_order="gmt_g1_23")
    print(f"REAL ROLLOUT: exported frozen Caporal G1-29 trajectory to {entry}")
    print(f"EXPORTED_SKILL_PATH={entry}")
    return EXIT_OK


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True,
                        help="repo-relative rl_rollout source config yaml")
    parser.add_argument("--output", default=None,
                        help="override output library root (default: config output.library_root)")
    parser.add_argument("--seed", type=int, default=0,
                        help="fixed rollout seed used for paired initial-state noise")
    parser.add_argument("--initial-noise-std", type=float, default=0.0,
                        help="standard deviation of the paired initial-state perturbation")
    parser.add_argument("--request-json", default=None,
                        help="GenerationRequest JSON for a command-conditioned rollout")
    args = parser.parse_args()

    config = RLRolloutSourceConfig.from_yaml(args.config)
    output_root = args.output or config.library_root

    if config.mode == "real":
        policy_path = REPO_ROOT / config.policy_path
        if not policy_path.exists():
            print(f"SKIP: real RL rollout requested but policy asset is unavailable: "
                  f"{config.policy_path}")
            print("Record this asset gap in the source config; placeholder mode remains "
                  "available for contract validation.")
            return EXIT_OK
        if config.method == "unitree_velocity_command":
            if not args.request_json:
                raise ValueError("--request-json is required for unitree_velocity_command")
            request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
            return run_unitree_velocity_rollout(config, output_root, request, seed=args.seed)
        if config.method == "sunny_g1_velocity_command":
            if not args.request_json:
                raise ValueError("--request-json is required for sunny_g1_velocity_command")
            request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
            return run_sunny_g1_velocity_rollout(config, output_root, request)
        if config.method == "tfg_risknav_g1_velocity_command":
            if not args.request_json:
                raise ValueError("--request-json is required for tfg_risknav_g1_velocity_command")
            request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
            return run_tfg_risknav_g1_velocity_rollout(config, output_root, request)
        if config.method == "pmt_g1_reference_tracking":
            if not args.request_json:
                raise ValueError("--request-json is required for pmt_g1_reference_tracking")
            request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
            return run_pmt_g1_reference_rollout(config, output_root, request)
        if config.method == "g1_dance_key3_tracking":
            if not args.request_json:
                raise ValueError("--request-json is required for g1_dance_key3_tracking")
            request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
            return run_g1_dance_key3_rollout(config, output_root, request)
        if config.method == "pushable_g1_velocity_command":
            if not args.request_json:
                raise ValueError("--request-json is required for pushable_g1_velocity_command")
            request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
            return run_pushable_g1_velocity_rollout(config, output_root, request)
        if config.method == "falcon_g1_velocity_command":
            if not args.request_json:
                raise ValueError("--request-json is required for falcon_g1_velocity_command")
            request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
            return run_falcon_g1_velocity_rollout(config, output_root, request)
        if config.method == "dribbleamp_g1_fixed_soccer_command":
            if not args.request_json:
                raise ValueError("--request-json is required for dribbleamp_g1_fixed_soccer_command")
            request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
            return run_dribbleamp_g1_rollout(config, output_root, request)
        if config.method == "unitree_rl_mjlab_peru_caporal_tracking":
            if not args.request_json:
                raise ValueError("--request-json is required for unitree_rl_mjlab_peru_caporal_tracking")
            request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
            return run_unitree_rl_mjlab_peru_rollout(config, output_root, request)
        return run_real_gmt_rollout(
            config,
            output_root,
            seed=args.seed,
            initial_noise_std=args.initial_noise_std,
        )

    recording = make_placeholder_recording(config)
    adapter = RLPolicyRolloutAdapter(config)
    motion = adapter.convert(recording)
    entry_dir = save_skill(motion, output_root)
    print("PLACEHOLDER MODE: exported a contract-validation fixture, "
          "not a real rollout.")
    print(f"entry: {motion.name}")
    print(f"source.type: {motion.source.type}  placeholder: "
          f"{motion.source.metadata.get('placeholder')}")
    print(f"role: skill_type={motion.role.skill_type} "
          f"recovery_tag={motion.role.recovery_tag} "
          f"target_safe_state={motion.role.target_safe_state}")
    print(f"written to: {entry_dir}")
    print(f"EXPORTED_SKILL_PATH={entry_dir}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
