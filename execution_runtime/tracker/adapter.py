from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from execution_runtime.canonical import CanonicalReference, CanonicalRobotState


@dataclass
class TrackerSpec:
    name: str
    tracker_type: str
    robot: str
    dof: int
    control_frequency_hz: float
    reference_type: str
    observation_type: str
    action_type: str
    action_dimension: int
    reference_joint_dimension: int
    observation_dimension: Optional[int]
    policy_output_dimension: int
    controlled_joint_dimension: int
    actuator_dimension: Optional[int]
    action_scale: float
    joint_order: str
    stiffness: List[float]
    damping: List[float]
    normalization: Dict[str, float]
    entry_conditions: Dict[str, Any]
    exit_conditions: Dict[str, Any]
    fallback_tracker: Optional[str] = None
    fallback_skill: Optional[str] = None
    enabled: bool = True
    status: str = "supported"
    adapter_type: str = "gmt"
    checkpoint: str = ""
    checkpoint_sha256: str = ""
    secondary_checkpoint: str = ""
    secondary_checkpoint_sha256: str = ""
    robot_model: str = ""
    upstream_root: str = ""
    upstream_revision: str = ""
    license: str = "unknown"
    supported_action_categories: List[str] = field(default_factory=list)
    priority: int = 0
    reference_frequency_hz: Optional[float] = None
    simulation_frequency_hz: Optional[float] = None
    runtime_python: str = ""
    input_name: str = ""
    output_name: str = ""
    native_joint_names: List[str] = field(default_factory=list)
    root_quaternion_order: str = "wxyz"
    root_position_convention: str = "world"
    profile_path: str = ""


def _require(mapping: Dict[str, Any], key: str, yaml_path: Path) -> Any:
    if key not in mapping:
        raise ValueError(f"{yaml_path}: missing required key '{key}'")
    return mapping[key]


def load_tracker_spec(yaml_path: str) -> TrackerSpec:
    path = Path(yaml_path)
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: tracker spec must be a mapping")

    pd_gains = _require(data, "pd_gains", path)
    if not isinstance(pd_gains, dict):
        raise ValueError(f"{path}: pd_gains must be a mapping")
    normalization = _require(data, "normalization", path)
    if not isinstance(normalization, dict):
        raise ValueError(f"{path}: normalization must be a mapping")
    fallback = data.get("fallback", {}) or {}
    if not isinstance(fallback, dict):
        raise ValueError(f"{path}: fallback must be a mapping")

    spec = TrackerSpec(
        name=str(_require(data, "name", path)),
        tracker_type=str(_require(data, "tracker_type", path)),
        robot=str(_require(data, "robot", path)),
        dof=int(_require(data, "dof", path)),
        control_frequency_hz=float(_require(data, "control_frequency_hz", path)),
        reference_type=str(_require(data, "reference_type", path)),
        observation_type=str(_require(data, "observation_type", path)),
        action_type=str(_require(data, "action_type", path)),
        action_dimension=int(_require(data, "action_dimension", path)),
        reference_joint_dimension=int(data.get("reference_joint_dimension", data["dof"])),
        observation_dimension=(
            int(data["observation_dimension"])
            if data.get("observation_dimension") not in {None, "auto"}
            else None
        ),
        policy_output_dimension=int(data.get("policy_output_dimension", data["action_dimension"])),
        controlled_joint_dimension=int(data.get("controlled_joint_dimension", data["dof"])),
        actuator_dimension=(
            int(data["actuator_dimension"])
            if data.get("actuator_dimension") not in {None, "auto"}
            else None
        ),
        action_scale=float(_require(data, "action_scale", path)),
        joint_order=str(_require(data, "joint_order", path)),
        stiffness=[float(v) for v in _require(pd_gains, "stiffness", path)],
        damping=[float(v) for v in _require(pd_gains, "damping", path)],
        normalization={str(k): float(v) for k, v in normalization.items()},
        entry_conditions=dict(_require(data, "entry_conditions", path)),
        exit_conditions=dict(_require(data, "exit_conditions", path)),
        fallback_tracker=fallback.get("tracker"),
        fallback_skill=fallback.get("skill"),
        enabled=bool(data.get("enabled", True)),
        status=str(data.get("status", "supported")),
        adapter_type=str(data.get("adapter_type") or data.get("tracker_type") or "gmt"),
        checkpoint=str(data.get("checkpoint") or ""),
        checkpoint_sha256=str(data.get("checkpoint_sha256") or "").lower(),
        secondary_checkpoint=str(data.get("secondary_checkpoint") or ""),
        secondary_checkpoint_sha256=str(data.get("secondary_checkpoint_sha256") or "").lower(),
        robot_model=str(data.get("robot_model") or ""),
        upstream_root=str(data.get("upstream_root") or ""),
        upstream_revision=str(data.get("upstream_revision") or ""),
        license=str(data.get("license") or "unknown"),
        supported_action_categories=[
            str(value) for value in data.get("supported_action_categories") or []
        ],
        priority=int(data.get("priority", 0)),
        reference_frequency_hz=(
            float(data["reference_frequency_hz"])
            if data.get("reference_frequency_hz") is not None
            else float(data["control_frequency_hz"])
        ),
        simulation_frequency_hz=(
            float(data["simulation_frequency_hz"])
            if data.get("simulation_frequency_hz") is not None
            else None
        ),
        runtime_python=str(data.get("runtime_python") or ""),
        input_name=str(data.get("input_name") or ""),
        output_name=str(data.get("output_name") or ""),
        native_joint_names=[str(value) for value in data.get("native_joint_names") or []],
        root_quaternion_order=str(data.get("root_quaternion_order") or "wxyz"),
        root_position_convention=str(data.get("root_position_convention") or "world"),
        profile_path=str(path),
    )
    validate_tracker_spec(spec, path)
    return spec


def validate_tracker_spec(spec: TrackerSpec, yaml_path: Path) -> None:
    if spec.dof <= 0:
        raise ValueError(f"{yaml_path}: dof must be positive")
    dimensions = {
        "reference_joint_dimension": spec.reference_joint_dimension,
        "policy_output_dimension": spec.policy_output_dimension,
        "controlled_joint_dimension": spec.controlled_joint_dimension,
    }
    for name, value in dimensions.items():
        if value <= 0:
            raise ValueError(f"{yaml_path}: {name} must be positive")
    if spec.dof != spec.reference_joint_dimension:
        raise ValueError(f"{yaml_path}: legacy dof must equal reference_joint_dimension")
    if spec.action_dimension != spec.policy_output_dimension:
        raise ValueError(f"{yaml_path}: legacy action_dimension must equal policy_output_dimension")
    if spec.observation_dimension is not None and spec.observation_dimension <= 0:
        raise ValueError(f"{yaml_path}: observation_dimension must be positive or auto")
    if spec.actuator_dimension is not None and spec.actuator_dimension <= 0:
        raise ValueError(f"{yaml_path}: actuator_dimension must be positive or auto")
    if spec.status not in {"candidate", "supported", "blocked"}:
        raise ValueError(f"{yaml_path}: status must be candidate, supported, or blocked")
    for name, value in (
        ("checkpoint_sha256", spec.checkpoint_sha256),
        ("secondary_checkpoint_sha256", spec.secondary_checkpoint_sha256),
    ):
        if value and len(value) != 64:
            raise ValueError(f"{yaml_path}: {name} must contain 64 hex characters")
    if spec.native_joint_names and len(spec.native_joint_names) != spec.controlled_joint_dimension:
        raise ValueError(
            f"{yaml_path}: native_joint_names length must equal controlled_joint_dimension"
        )
    if spec.root_quaternion_order != "wxyz":
        raise ValueError(f"{yaml_path}: tracker root_quaternion_order must be wxyz")
    if spec.root_position_convention != "world":
        raise ValueError(f"{yaml_path}: tracker root_position_convention must be world")
    if len(spec.stiffness) != spec.controlled_joint_dimension:
        raise ValueError(f"{yaml_path}: pd_gains.stiffness length must equal controlled_joint_dimension")
    if len(spec.damping) != spec.controlled_joint_dimension:
        raise ValueError(f"{yaml_path}: pd_gains.damping length must equal controlled_joint_dimension")
    if spec.reference_type != "kinematic_reference_frames":
        raise ValueError(f"{yaml_path}: unsupported reference_type {spec.reference_type}")
    if spec.action_type != "joint_position_target":
        raise ValueError(f"{yaml_path}: unsupported action_type {spec.action_type}")
    for key in ["ang_vel_scale", "dof_pos_scale", "dof_vel_scale"]:
        if key not in spec.normalization:
            raise ValueError(f"{yaml_path}: normalization missing {key}")


class TrackerAdapter(ABC):
    @abstractmethod
    def initialize(self):
        raise NotImplementedError

    def reset(self, state: CanonicalRobotState) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_state(self) -> CanonicalRobotState:
        raise NotImplementedError

    @abstractmethod
    def track(self, reference: CanonicalReference, **kwargs: Any):
        raise NotImplementedError


class GMTTrackerAdapter(TrackerAdapter):
    def __init__(self, runner, spec: TrackerSpec) -> None:
        self.runner = runner
        self.spec = spec

    def initialize(self):
        self.runner.initialize()
        actual = {
            "reference_joint_dimension": getattr(self.runner, "num_dofs", None),
            "policy_output_dimension": getattr(self.runner, "num_actions", None),
            "controlled_joint_dimension": getattr(self.runner, "num_dofs", None),
            "actuator_dimension": getattr(getattr(self.runner, "model", None), "nu", None),
        }
        model = getattr(self.runner, "model", None)
        import mujoco
        if isinstance(model, mujoco.MjModel):
            actual["joint_names"] = [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
                for index in range(1, model.njnt)
            ]
        expected = {
            "reference_joint_dimension": self.spec.reference_joint_dimension,
            "policy_output_dimension": self.spec.policy_output_dimension,
            "controlled_joint_dimension": self.spec.controlled_joint_dimension,
            "actuator_dimension": self.spec.actuator_dimension,
        }
        normalizer = getattr(getattr(self.runner, "policy_jit", None), "normalizer", None)
        mean = getattr(normalizer, "_mean", None)
        if mean is not None:
            actual["observation_dimension"] = int(mean.numel())
            expected["observation_dimension"] = self.spec.observation_dimension
        mismatches = [
            f"{name}: config={expected[name]} runtime={value}"
            for name, value in actual.items()
            if value is not None and expected.get(name) is not None and int(value) != int(expected[name])
        ]
        if mismatches:
            raise ValueError("Tracker dimension mismatch: " + "; ".join(mismatches))
        if (
            self.spec.native_joint_names
            and "joint_names" in actual
            and actual["joint_names"] != self.spec.native_joint_names
        ):
            raise ValueError("Tracker joint-order mismatch between profile and MuJoCo model")
        contract_verified = all(
            actual.get(name) is not None
            for name in (
                "observation_dimension",
                "reference_joint_dimension",
                "policy_output_dimension",
                "controlled_joint_dimension",
                "actuator_dimension",
            )
        )
        return {
            "initialized": True,
            "contract_verified": contract_verified,
            "tracker_id": self.spec.name,
            "checkpoint": self.spec.checkpoint,
            "actual_dimensions": actual,
            "expected_dimensions": expected,
        }

    def reset(self, state: CanonicalRobotState) -> None:
        reset_state = getattr(self.runner, "reset_to_robot_state", None)
        if callable(reset_state):
            reset_state(state.to_robot_state())
            return
        # Compatibility for existing lightweight runners that predate full-state reset.
        from execution_runtime.robot_state import ReferenceFrames
        import numpy as np

        root = np.asarray(state.root_quat, dtype=np.float32)
        self.runner.reset_to_reference_frame(
            ReferenceFrames(
                fps=float(self.spec.reference_frequency_hz or self.spec.control_frequency_hz),
                root_pos=np.asarray(state.root_pos, dtype=np.float32)[None, :],
                root_rot=root[[1, 2, 3, 0]][None, :],
                dof_pos=np.asarray(state.dof_pos, dtype=np.float32)[None, :],
            )
        )

    def get_state(self) -> CanonicalRobotState:
        return CanonicalRobotState.from_robot_state(self.runner.get_robot_state())

    def track(self, reference: CanonicalReference, **kwargs: Any):
        future = kwargs.pop("future_reference", None)
        future_reference_frames = kwargs.pop("future_reference_frames", None)
        kwargs.pop("trajectory_output_path", None)
        if future is not None:
            if future_reference_frames is not None:
                raise ValueError("Pass only one of future_reference or future_reference_frames")
            future_reference_frames = future.to_reference_frames()
        return self.runner.track(
            reference.to_reference_frames(),
            future_reference_frames=future_reference_frames,
            **kwargs,
        )

    def reset_to_reference_frame(self, reference_frames) -> None:
        self.runner.reset_to_reference_frame(reference_frames)

    def apply_perturbation(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        return self.runner.apply_perturbation(spec)

    def get_runtime_diagnostics(self) -> Dict[str, Any]:
        return self.runner.get_runtime_diagnostics()
