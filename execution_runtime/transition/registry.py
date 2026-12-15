from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import yaml


@dataclass
class TransitionSpec:
    from_skill: str
    to_skill: str
    mode: str
    num_frames: Optional[int] = None
    bridge_skill: Optional[str] = None
    pre_bridge_interp_frames: Optional[int] = None
    post_bridge_interp_frames: Optional[int] = None
    reason: str = ""
    interpolation_mode: str = "linear"
    hermite_tension: float = 1.0
    route: Optional[Dict] = None
    diagnostics: Optional[Dict] = None
    preflight: Optional[Dict] = None
    selected_exit_frame: Optional[int] = None
    selected_entry_frame: Optional[int] = None
    selected_exit_motion_frame: Optional[int] = None
    selected_entry_motion_frame: Optional[int] = None
    rejection_reason: str = ""


class TransitionRegistry:
    def __init__(self, specs: Dict[Tuple[str, str], TransitionSpec], default_spec: Optional[TransitionSpec] = None):
        self.specs = dict(specs)
        self.default_spec = default_spec

    @staticmethod
    def from_yaml(yaml_path: str) -> "TransitionRegistry":
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        raw_specs = data.get("transitions") if isinstance(data, dict) else None
        if not isinstance(raw_specs, list):
            raise ValueError(f"Transition YAML must contain a transitions list: {yaml_path}")

        specs = {}
        for raw in raw_specs:
            from_skill = raw.get("from_skill", raw.get("source_skill"))
            to_skill = raw.get("to_skill", raw.get("target_skill"))
            spec = TransitionSpec(
                from_skill=str(from_skill),
                to_skill=str(to_skill),
                mode=str(raw["mode"]),
                num_frames=raw.get("num_frames"),
                bridge_skill=raw.get("bridge_skill"),
                pre_bridge_interp_frames=raw.get("pre_bridge_interp_frames"),
                post_bridge_interp_frames=raw.get("post_bridge_interp_frames"),
                reason=str(raw.get("reason", "")),
                interpolation_mode=str(raw.get("interpolation_mode", "linear")),
                hermite_tension=float(raw.get("hermite_tension", 1.0)),
                route=dict(raw.get("route") or {}),
                diagnostics={
                    "source_contact": raw.get("source_contact"),
                    "target_contact": raw.get("target_contact"),
                    "pose_error": raw.get("pose_error"),
                    "velocity_error": raw.get("velocity_error"),
                    "root_height_error": raw.get("root_height_error"),
                    "yaw_error": raw.get("yaw_error"),
                    "raw_yaw_error": raw.get("raw_yaw_error"),
                    "foot_slip_speed_mps": raw.get("foot_slip_speed_mps", raw.get("foot_slip_risk")),
                },
                preflight=dict(raw.get("preflight") or {}),
                selected_exit_frame=raw.get("selected_exit_frame"),
                selected_entry_frame=raw.get("selected_entry_frame"),
                selected_exit_motion_frame=raw.get("selected_exit_motion_frame"),
                selected_entry_motion_frame=raw.get("selected_entry_motion_frame"),
                rejection_reason=str(raw.get("rejection_reason", "")),
            )
            for attr in ["num_frames", "pre_bridge_interp_frames", "post_bridge_interp_frames"]:
                value = getattr(spec, attr)
                if value is not None:
                    setattr(spec, attr, int(value))
            for attr in [
                "selected_exit_frame",
                "selected_entry_frame",
                "selected_exit_motion_frame",
                "selected_entry_motion_frame",
            ]:
                value = getattr(spec, attr)
                if value is not None:
                    setattr(spec, attr, int(value))
            specs[(spec.from_skill, spec.to_skill)] = spec
        default = data.get("default")
        if default is not None and (not isinstance(default, dict) or "mode" not in default):
            raise ValueError("Transition default must be a mapping with a mode")
        return TransitionRegistry(specs, TransitionSpec(from_skill="", to_skill="", **default)
                                  if default is not None else None)

    def get(self, from_skill: str, to_skill: str) -> TransitionSpec:
        key = (from_skill, to_skill)
        if key not in self.specs:
            if self.default_spec is not None:
                return replace(self.default_spec, from_skill=from_skill, to_skill=to_skill)
            raise KeyError(
                f"Missing transition spec from {from_skill} to {to_skill}. "
                "Please add it to configs/transitions.yaml."
            )
        return self.specs[key]
