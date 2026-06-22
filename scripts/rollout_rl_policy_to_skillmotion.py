"""Export an RL policy rollout to a SkillMotion library entry.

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
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from low_level_execution.gmt_tracking_runner import GMTTrackingRunner
from middle_architecture.gmt_motion_adapter import get_kinematic_frame
from middle_architecture.reference_ops import (
    interpolate_reference_frames,
    slice_motion_to_reference_frames,
)
from middle_architecture.skill_motion import load_skillmotion, save_skillmotion
from middle_architecture.source_adapters.rl_policy_rollout import (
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
    """Pack recorded RobotStates into the SkillMotion storage conventions."""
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


def run_real_gmt_rollout(config: RLRolloutSourceConfig, output_root: str) -> int:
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
    library_root = (harness.get("skillmotion") or {}).get(
        "library_root", "skillmotion_library"
    )
    reference_motion = load_skillmotion(library_root, reference_entry).to_gmt_motion()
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

    runner.start_recording()
    result = runner.track(reference_frames, segment_label=f"rl_rollout_{config.skill_name}")
    runner.stop_recording()
    if not result.success:
        print(f"ERROR: rollout failed ({result.failed_reason}); nothing exported.")
        return EXIT_ERROR

    recording = recording_from_states(
        runner.recorded_states, runner.recorded_contacts, recording_fps
    )
    adapter = RLPolicyRolloutAdapter(config)
    motion = adapter.convert(recording)
    motion.source.metadata.update(
        {
            "method": config.method,
            "generator": "gmt_tracking_policy",
            "reference_skill": config.reference_skill,
            "reference_mode": config.reference_mode,
            "reference_asset": f"skillmotion:{reference_entry}",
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
    entry_dir = save_skillmotion(motion, output_root)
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
    return EXIT_OK


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True,
                        help="repo-relative rl_rollout source config yaml")
    parser.add_argument("--output", default=None,
                        help="override output library root (default: config output.library_root)")
    args = parser.parse_args()

    config = RLRolloutSourceConfig.from_yaml(args.config)
    output_root = args.output or config.library_root

    if config.mode == "real":
        policy_path = REPO_ROOT / config.policy_path
        if not policy_path.exists():
            print(f"SKIP: real RL rollout requested but policy asset is unavailable: "
                  f"{config.policy_path}")
            print("Record this asset gap in Documentation.md; placeholder mode remains "
                  "available for contract validation.")
            return EXIT_OK
        return run_real_gmt_rollout(config, output_root)

    recording = make_placeholder_recording(config)
    adapter = RLPolicyRolloutAdapter(config)
    motion = adapter.convert(recording)
    entry_dir = save_skillmotion(motion, output_root)
    print("PLACEHOLDER MODE: exported a contract-validation fixture, "
          "not a real rollout.")
    print(f"entry: {motion.name}")
    print(f"source.type: {motion.source.type}  placeholder: "
          f"{motion.source.metadata.get('placeholder')}")
    print(f"role: skill_type={motion.role.skill_type} "
          f"recovery_tag={motion.role.recovery_tag} "
          f"target_safe_state={motion.role.target_safe_state}")
    print(f"written to: {entry_dir}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
