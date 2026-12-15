"""RLPolicyRolloutAdapter: RL policy rollout recordings -> Skill (N4 design).

The adapter converts an *offline* rollout recording into a Skill entry.
It never executes a policy inside the CHOREO runtime loop: rollouts happen in
`scripts/rollout_rl_policy_to_skill.py` (real mode lands in N5), and the
runtime only ever consumes the exported library entry.

Placeholder mode validates the adapter contract without real policy assets:
the recording holds the entry pose of an existing library entry, and the
exported Skill is explicitly marked placeholder in its source metadata,
semantics, and tracker audit. Placeholder entries are named
``<skill_name>_placeholder`` so they can never shadow a real rollout export.
"""
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

from source_adapter.feature_extraction import populate_skill_features
from source_adapter.skill import (
    Skill,
    SkillBoundaries,
    SkillRecoveryMeta,
    SkillRole,
    SkillSource,
    SkillTrackingMeta,
    load_skill,
)
from source_adapter.base import SourceAdapter
from execution_runtime.robot_state import ReferenceFrames
from execution_runtime.tracker.gmt_runner import _ReferenceSampler
from source_adapter.diffusion.humanml3d_retarget import (
    G1_DOF_INDICES,
    load_joint_limits,
)
from source_adapter.trajectory_smoothing import (
    JointSmoothingConfig,
    smooth_dof_trajectory,
)

SUPPORTED_MODES = {"placeholder", "real"}
SUPPORTED_CONTACT_SOURCES = {"simulator", "kinematic_heuristic", "none"}
SUPPORTED_JOINT_ORDERS = {"gmt_g1_23", "g1_29", "unitree_g1_12"}
SUPPORTED_ROBOTS = {"g1"}
# Real-rollout methods. gmt_reference_tracking rolls out the GMT RL tracking
# policy against a reference skill in MuJoCo and records the simulated states.
SUPPORTED_ROLLOUT_METHODS = {
    "gmt_reference_tracking",
    "external_command",
    "unitree_velocity_command",
    "sunny_g1_velocity_command",
    "tfg_risknav_g1_velocity_command",
    "pmt_g1_reference_tracking",
    "g1_dance_key3_tracking",
    "pushable_g1_velocity_command",
    "falcon_g1_velocity_command",
    "dribbleamp_g1_fixed_soccer_command",
    "unitree_rl_mjlab_peru_caporal_tracking",
}
# clip: track the reference skill's clip frames; hold_start_frame: track a
# static hold of the reference skill's start frame (policy-controlled hold).
SUPPORTED_REFERENCE_MODES = {"clip", "hold_start_frame"}


def _require(mapping: Dict[str, Any], key: str, config_path: str) -> Any:
    if not isinstance(mapping, dict) or key not in mapping or mapping[key] is None:
        raise ValueError(f"RL rollout source config {config_path} is missing required key: {key}")
    return mapping[key]


def _expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, str):
        return os.path.expandvars(value)
    return value


@dataclass
class RLRolloutSourceConfig:
    """Validated view of a configs/sources/rl_rollout_*.yaml file."""

    config_path: str
    mode: str
    skill_name: str
    library_root: str
    policy_path: str
    policy_format: str
    simulator: str
    model_path: str
    robot: str
    dof: int
    joint_order: str
    fps: float
    control_dt: float
    duration_seconds: float
    termination: Dict[str, Any]
    initial_state: str
    contacts: str
    root_quat_order: str
    role: SkillRole
    placeholder_num_frames: int
    placeholder_base_skill: str
    method: str = "gmt_reference_tracking"
    reference_skill: Optional[str] = None
    reference_mode: str = "clip"
    action_ramp_frames: int = 0
    base_pose_skill: str = "stable_stand_bridge"
    base_library_root: str = "assets/actions/skills"
    trajectory_smoothing: Dict[str, Any] = field(default_factory=dict)
    entry_control: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_yaml(config_path: str) -> "RLRolloutSourceConfig":
        path = Path(config_path)
        if not path.exists():
            raise ValueError(f"RL rollout source config not found: {config_path}")
        data = _expand_env(yaml.safe_load(path.read_text(encoding="utf-8")))
        if not isinstance(data, dict):
            raise ValueError(f"RL rollout source config {config_path} must be a mapping")

        mode = str(_require(data, "mode", config_path))
        if mode not in SUPPORTED_MODES:
            raise ValueError(
                f"RL rollout source config {config_path} key mode must be one of "
                f"{sorted(SUPPORTED_MODES)}, got: {mode}"
            )
        output = _require(data, "output", config_path)
        policy = _require(data, "policy", config_path)
        rollout = _require(data, "rollout", config_path)
        recording = _require(data, "recording", config_path)
        role_block = _require(data, "role", config_path)
        placeholder = (
            _require(data, "placeholder", config_path)
            if mode == "placeholder"
            else dict(data.get("placeholder") or {})
        )

        contacts = str(_require(recording, "contacts", config_path))
        if contacts not in SUPPORTED_CONTACT_SOURCES:
            raise ValueError(
                f"RL rollout source config {config_path} key recording.contacts must be "
                f"one of {sorted(SUPPORTED_CONTACT_SOURCES)}, got: {contacts}"
            )
        root_quat_order = str(_require(recording, "root_quat_order", config_path))
        if root_quat_order != "xyzw":
            raise ValueError(
                f"RL rollout source config {config_path} key recording.root_quat_order "
                f"must be xyzw (Skill storage convention), got: {root_quat_order}"
            )

        role = SkillRole(
            skill_type=str(_require(role_block, "skill_type", config_path)),
            recovery_tag=str(_require(role_block, "recovery_tag", config_path)),
            target_safe_state=role_block.get("target_safe_state"),
        )

        method = str(rollout.get("method", "gmt_reference_tracking"))
        if method not in SUPPORTED_ROLLOUT_METHODS:
            raise ValueError(
                f"RL rollout source config {config_path} key rollout.method must be one "
                f"of {sorted(SUPPORTED_ROLLOUT_METHODS)}, got: {method}"
            )
        reference_skill = rollout.get("reference_skill")
        if mode == "real" and method == "gmt_reference_tracking" and not reference_skill:
            raise ValueError(
                f"RL rollout source config {config_path} is missing required key: "
                f"rollout.reference_skill (required for mode=real with "
                f"method=gmt_reference_tracking)"
            )
        reference_mode = str(rollout.get("reference_mode", "clip"))
        if reference_mode not in SUPPORTED_REFERENCE_MODES:
            raise ValueError(
                f"RL rollout source config {config_path} key rollout.reference_mode "
                f"must be one of {sorted(SUPPORTED_REFERENCE_MODES)}, got: {reference_mode}"
            )

        return RLRolloutSourceConfig(
            config_path=str(config_path),
            mode=mode,
            skill_name=str(_require(output, "skill_name", config_path)),
            library_root=str(_require(output, "library_root", config_path)),
            policy_path=str(_require(policy, "path", config_path)),
            policy_format=str(policy.get("format", "torchscript")),
            simulator=str(_require(rollout, "simulator", config_path)),
            model_path=str(_require(rollout, "model_path", config_path)),
            robot=str(_require(rollout, "robot", config_path)),
            dof=int(_require(rollout, "dof", config_path)),
            joint_order=str(_require(rollout, "joint_order", config_path)),
            fps=float(_require(rollout, "fps", config_path)),
            control_dt=float(rollout.get("control_dt", 0.02)),
            duration_seconds=float(rollout.get("duration_seconds", 4.0)),
            termination=dict(rollout.get("termination") or {}),
            initial_state=str(rollout.get("initial_state", "stand_ready")),
            contacts=contacts,
            root_quat_order=root_quat_order,
            role=role,
            placeholder_num_frames=int(placeholder.get("num_frames", 120)),
            placeholder_base_skill=(
                str(_require(placeholder, "base_skill", config_path))
                if mode == "placeholder"
                else str(placeholder.get("base_skill", ""))
            ),
            method=method,
            reference_skill=str(reference_skill) if reference_skill else None,
            reference_mode=reference_mode,
            action_ramp_frames=int(rollout.get("action_ramp_frames", 0)),
            base_pose_skill=str(rollout.get("base_pose_skill", "stable_stand_bridge")),
            base_library_root=str(rollout.get("base_library_root", "assets/actions/skills")),
            trajectory_smoothing=dict(rollout.get("trajectory_smoothing") or {}),
            entry_control=dict(rollout.get("entry_control") or {}),
            raw=data,
        )


@dataclass
class RLRolloutRecording:
    """Offline rollout recording in Skill storage conventions.

    qpos: (N, 7 + dof) root_pos + root_quat (xyzw) + dof_pos
    qvel: (N, 6 + dof) world root linear velocity + root angular velocity + dof velocity
    contacts: optional (N, 2) left/right foot contact from the simulator
    local_body_pos: optional (N, bodies, 3) for the kinematic contact heuristic
    """

    qpos: np.ndarray
    qvel: np.ndarray
    fps: float
    root_quat_order: str = "xyzw"
    contacts: Optional[np.ndarray] = None
    local_body_pos: Optional[np.ndarray] = None
    placeholder: bool = False
    placeholder_basis: Optional[str] = None


def make_placeholder_recording(
    config: RLRolloutSourceConfig, library_root: Optional[str] = None
) -> RLRolloutRecording:
    """Hold an existing library entry's entry-window pose for num_frames.

    Explicitly a wiring/contract fixture: zero velocity, repeated pose, marked
    placeholder. It validates schema, command flow, and metadata -- not rollout
    quality.
    """
    root = Path(library_root or config.library_root)
    base_id = config.placeholder_base_skill
    if not (root / base_id / "metadata.yaml").is_file():
        from task_plan.skill_registry import SkillRegistry

        registry = SkillRegistry.from_yaml("configs/skills.yaml")
        resolved = registry.get(base_id).asset_id
        if not resolved:
            raise ValueError(f"placeholder action has no formal asset: {base_id}")
        base_id = resolved
    base = load_skill(str(root), base_id)
    if base.dof != config.dof:
        raise ValueError(
            f"RL rollout source config {config.config_path}: placeholder base skill "
            f"{config.placeholder_base_skill} has dof={base.dof}, config expects dof={config.dof}"
        )
    entry_frame = int(base.boundaries.entry_window_start or 0)
    num_frames = max(2, int(config.placeholder_num_frames))
    qpos = np.tile(base.qpos[entry_frame], (num_frames, 1)).astype(np.float32)
    qvel = np.zeros((num_frames, 6 + config.dof), dtype=np.float32)
    local_body_pos = None
    if base.local_body_pos is not None:
        local_body_pos = np.tile(
            base.local_body_pos[entry_frame], (num_frames, 1, 1)
        ).astype(np.float32)
    return RLRolloutRecording(
        qpos=qpos,
        qvel=qvel,
        fps=float(config.fps),
        contacts=None,
        local_body_pos=local_body_pos,
        placeholder=True,
        placeholder_basis=config.placeholder_base_skill,
    )


class RLPolicyRolloutAdapter(SourceAdapter):
    """Convert an offline RL rollout recording into a Skill entry."""

    def __init__(self, config: RLRolloutSourceConfig) -> None:
        self.config = config

    def _check_compatibility(self, recording: RLRolloutRecording) -> None:
        cfg = self.config
        if cfg.robot not in SUPPORTED_ROBOTS:
            raise ValueError(
                f"RL rollout source config {cfg.config_path} key rollout.robot must be "
                f"one of {sorted(SUPPORTED_ROBOTS)}, got: {cfg.robot}"
            )
        if cfg.joint_order not in SUPPORTED_JOINT_ORDERS:
            raise ValueError(
                f"RL rollout source config {cfg.config_path} key rollout.joint_order must "
                f"be one of {sorted(SUPPORTED_JOINT_ORDERS)}, got: {cfg.joint_order}"
            )
        if recording.root_quat_order != "xyzw":
            raise ValueError(
                f"RL rollout recording for {cfg.config_path} must store root_quat_order "
                f"xyzw, got: {recording.root_quat_order}"
            )
        qpos = np.asarray(recording.qpos)
        qvel = np.asarray(recording.qvel)
        if qpos.ndim != 2 or qpos.shape[1] != 7 + cfg.dof:
            raise ValueError(
                f"RL rollout recording for {cfg.config_path} qpos shape {qpos.shape} is "
                f"incompatible with dof={cfg.dof} (expected (N, {7 + cfg.dof}))"
            )
        if qvel.ndim != 2 or qvel.shape != (qpos.shape[0], 6 + cfg.dof):
            raise ValueError(
                f"RL rollout recording for {cfg.config_path} qvel shape {qvel.shape} is "
                f"incompatible with dof={cfg.dof} (expected ({qpos.shape[0]}, {6 + cfg.dof}))"
            )
        if recording.contacts is not None:
            contacts = np.asarray(recording.contacts)
            if contacts.shape != (qpos.shape[0], 2):
                raise ValueError(
                    f"RL rollout recording for {cfg.config_path} contacts shape "
                    f"{contacts.shape} must be (N, 2)"
                )

    def convert(self, recording: RLRolloutRecording) -> Skill:
        self._check_compatibility(recording)
        cfg = self.config
        source_dof = cfg.dof
        if cfg.joint_order == "unitree_g1_12":
            recording = expand_unitree_g1_12_recording(
                recording,
                base_library_root=cfg.base_library_root,
                base_pose_skill=cfg.base_pose_skill,
            )
        smoothing_diagnostics = None
        if not recording.placeholder and cfg.trajectory_smoothing:
            qpos = np.asarray(recording.qpos, dtype=np.float32).copy()
            joint_names = list(G1_DOF_INDICES)
            limits = load_joint_limits("assets/robots/g1/g1.xml", joint_names)
            qpos[:, 7:], smoothing_diagnostics = smooth_dof_trajectory(
                qpos[:, 7:],
                fps=float(recording.fps),
                config=JointSmoothingConfig(
                    cutoff_hz=float(cfg.trajectory_smoothing.get("cutoff_hz", 4.0)),
                    filter_order=int(cfg.trajectory_smoothing.get("filter_order", 4)),
                    entry_ease_s=float(
                        cfg.trajectory_smoothing.get("entry_ease_s", 0.40)
                    ),
                    terminal_ease_s=float(
                        cfg.trajectory_smoothing.get("terminal_ease_s", 0.0)
                    ),
                    joint_margin_rad=float(
                        cfg.trajectory_smoothing.get("joint_margin_rad", 0.05)
                    ),
                ),
                joint_names=joint_names,
                joint_limits=limits,
            )
            reference = ReferenceFrames(
                fps=float(recording.fps),
                root_pos=qpos[:, :3],
                root_rot=qpos[:, 3:7],
                dof_pos=qpos[:, 7:],
            )
            sampler = _ReferenceSampler(reference)
            qvel = np.concatenate(
                [sampler.root_vel, sampler.root_ang_vel, sampler.dof_vel], axis=1
            ).astype(np.float32)
            recording = RLRolloutRecording(
                qpos=qpos,
                qvel=qvel,
                fps=float(recording.fps),
                root_quat_order=recording.root_quat_order,
                contacts=recording.contacts,
                local_body_pos=recording.local_body_pos,
                placeholder=False,
                placeholder_basis=recording.placeholder_basis,
            )
        target_dof = int(recording.qpos.shape[1] - 7)
        name = cfg.skill_name + ("_placeholder" if recording.placeholder else "")
        source_metadata: Dict[str, Any] = {
            "config_path": cfg.config_path,
            "simulator": cfg.simulator,
            "initial_state": cfg.initial_state,
            "contacts_source": cfg.contacts if recording.contacts is not None else "none",
            "placeholder": bool(recording.placeholder),
            "source_dof": int(source_dof),
            "source_joint_order": cfg.joint_order,
            "target_dof": target_dof,
            "target_joint_order": "gmt_g1_23" if cfg.joint_order == "unitree_g1_12" else cfg.joint_order,
        }
        if smoothing_diagnostics is not None:
            source_metadata["trajectory_smoothing"] = smoothing_diagnostics
        if recording.placeholder:
            source_metadata["placeholder_basis"] = recording.placeholder_basis

        description = (
            f"PLACEHOLDER RL rollout contract fixture derived from "
            f"{recording.placeholder_basis}; validates schema/wiring only, "
            f"not rollout quality."
            if recording.placeholder
            else f"RL policy rollout export from {cfg.policy_path}."
        )
        audit_status = (
            "placeholder_not_playable" if recording.placeholder else "not_run"
        )

        motion = Skill(
            name=name,
            action_id=cfg.skill_name,
            fps=float(recording.fps),
            dof=target_dof,
            dof_order="gmt_g1_23" if cfg.joint_order == "unitree_g1_12" else cfg.joint_order,
            qpos=np.asarray(recording.qpos, dtype=np.float32),
            qvel=np.asarray(recording.qvel, dtype=np.float32),
            source=SkillSource(
                type="rl_rollout",
                original_asset=cfg.policy_path,
                adapter="RLPolicyRolloutAdapter",
                metadata=source_metadata,
            ),
            role=SkillRole(
                skill_type=cfg.role.skill_type,
                recovery_tag=cfg.role.recovery_tag,
                target_safe_state=cfg.role.target_safe_state,
            ),
            boundaries=SkillBoundaries(),
            local_body_pos=recording.local_body_pos,
            semantic_metadata={
                "description": description,
                "rl_rollout_config": cfg.config_path,
                "placeholder": bool(recording.placeholder),
            },
            tracking=SkillTrackingMeta(
                primary_tracker="gmt_g1",
                recommended_tracker="gmt_g1",
                tracker_spec="configs/trackers/gmt_g1.yaml",
                playability={
                    "entry_control": {
                        "entry_transition_frames": int(
                            cfg.entry_control.get("entry_transition_frames", 18)
                        ),
                        "action_ramp_steps": int(
                            cfg.entry_control.get("action_ramp_steps", 20)
                        ),
                        "pd_target_slew_rate_rad_s": float(
                            cfg.entry_control.get("pd_target_slew_rate_rad_s", 4.0)
                        ),
                    },
                    "reference_sampling": {"terminal_mode": "hold"},
                },
            ),
            recovery=SkillRecoveryMeta(
                enabled=cfg.role.recovery_tag in {"safe_reentry", "high_risk"},
                recommended_reentry_skill=(
                    cfg.role.target_safe_state
                    if cfg.role.recovery_tag == "safe_reentry"
                    else None
                ),
                notes=(
                    f"target_safe_state={cfg.role.target_safe_state}"
                    if cfg.role.target_safe_state
                    else ""
                ),
            ),
            tracker_audit={
                "gmt_g1": {"status": audit_status, "source": "rl_policy_rollout_adapter"}
            },
        )
        # Reuse the shared CHOREO feature extraction (qvel, heading, contacts
        # heuristic, entry/exit windows) exactly as QposClipAdapter does.
        motion = populate_skill_features(motion)
        if recording.contacts is not None:
            contacts = np.asarray(recording.contacts, dtype=np.float32)
            motion.features["left_foot_contact"] = contacts[:, 0]
            motion.features["right_foot_contact"] = contacts[:, 1]
            motion.features["foot_contact_confidence"] = np.ones_like(contacts)
            semantic = dict(motion.semantic_metadata)
            extraction = dict(semantic.get("feature_extraction") or {})
            extraction["contacts_source"] = "simulator"
            semantic["feature_extraction"] = extraction
            motion.semantic_metadata = semantic
        return motion


def expand_unitree_g1_12_recording(
    recording: RLRolloutRecording,
    *,
    base_library_root: str = "assets/actions/skills",
    base_pose_skill: str = "stable_stand_bridge",
) -> RLRolloutRecording:
    """Insert Unitree's 12 actuated leg joints into the runtime G1-23 order."""
    source_qpos = np.asarray(recording.qpos, dtype=np.float32)
    source_qvel = np.asarray(recording.qvel, dtype=np.float32)
    if source_qpos.ndim != 2 or source_qpos.shape[1] != 19:
        raise ValueError(f"Unitree G1-12 qpos must have shape (N, 19), got {source_qpos.shape}")
    if source_qvel.shape != (source_qpos.shape[0], 18):
        raise ValueError(
            f"Unitree G1-12 qvel must have shape ({source_qpos.shape[0]}, 18), got {source_qvel.shape}"
        )
    root = Path(base_library_root)
    entry = base_pose_skill
    if not (root / entry / "metadata.yaml").is_file():
        from task_plan.skill_registry import SkillRegistry

        entry = SkillRegistry.from_yaml("configs/skills.yaml").get(base_pose_skill).asset_id or ""
    base = load_skill(str(root), entry)
    if base.dof != 23:
        raise ValueError(f"base pose {base_pose_skill} must have 23 DoF, got {base.dof}")
    frames = source_qpos.shape[0]
    target_qpos = np.empty((frames, 30), dtype=np.float32)
    target_qpos[:, :7] = source_qpos[:, :7]
    target_qpos[:, 7:] = base.qpos[0, 7:]
    target_qvel = np.zeros((frames, 29), dtype=np.float32)
    target_qvel[:, :6] = source_qvel[:, :6]
    for index, joint_name in enumerate(list(G1_DOF_INDICES)[:12]):
        target_index = G1_DOF_INDICES[joint_name]
        target_qpos[:, 7 + target_index] = source_qpos[:, 7 + index]
        target_qvel[:, 6 + target_index] = source_qvel[:, 6 + index]
    return RLRolloutRecording(
        qpos=target_qpos,
        qvel=target_qvel,
        fps=recording.fps,
        root_quat_order=recording.root_quat_order,
        contacts=recording.contacts,
        local_body_pos=None,
        placeholder=recording.placeholder,
        placeholder_basis=recording.placeholder_basis,
    )
