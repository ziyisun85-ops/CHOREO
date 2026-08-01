from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional

import numpy as np

from execution_runtime.transition.registry import TransitionSpec
from execution_runtime.transition_candidate_pool import get_active_candidates


@dataclass
class TransitionPlan:
    spec: TransitionSpec
    decision: str
    reason: str
    diagnostics: Dict[str, Any] = field(default_factory=dict)


class TransitionPlanner:
    """Choose direct Hermite interpolation, a validated bridge chain, or reject."""

    def __init__(
        self,
        skill_registry,
        motion_adapter,
        config: dict,
        transition_candidates: Optional[Iterable[str]] = None,
    ):
        self.skill_registry = skill_registry
        self.motion_adapter = motion_adapter
        self.config = config or {}
        configured = self.config.get("transition_library")
        self.transition_candidates = list(
            transition_candidates
            if transition_candidates is not None
            else configured or dict.fromkeys(c.action_id for c in get_active_candidates())
        )

    @property
    def enabled(self) -> bool:
        return bool(self.config.get("enabled", True))

    def _thresholds(self) -> Dict[str, float]:
        configured = self.config.get("compatibility", {})
        defaults = {
            "joint_pose": 0.18,
            "joint_velocity": 0.25,
            "root_position": 0.50,
            "root_height": 0.18,
            "root_orientation": 0.25,
            "root_linear_velocity": 0.40,
            "root_angular_velocity": 0.50,
            "foot_contact": 0.0,
        }
        return {
            name: float(configured.get(f"max_{name}_error", value))
            for name, value in defaults.items()
        }

    def _weights(self) -> Dict[str, float]:
        configured = self.config.get("weights", {})
        defaults = {
            "joint_pose": 1.0,
            "joint_velocity": 0.35,
            "root_position": 0.25,
            "root_height": 0.8,
            "root_orientation": 0.5,
            "root_linear_velocity": 0.35,
            "root_angular_velocity": 0.25,
            "foot_contact": 1.25,
        }
        return {name: float(configured.get(name, value)) for name, value in defaults.items()}

    @staticmethod
    def _quat_error(a: np.ndarray, b: np.ndarray) -> float:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        a /= max(float(np.linalg.norm(a)), 1e-12)
        b /= max(float(np.linalg.norm(b)), 1e-12)
        def up(q):
            x, y, z, w = q
            return np.array(
                [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)]
            )
        return float(np.arccos(np.clip(float(np.dot(up(a), up(b))), -1.0, 1.0)))

    @staticmethod
    def _contact(skill, frame: int) -> tuple[Optional[bool], Optional[bool]]:
        features = skill.features or {}
        left = features.get("left_foot_contact")
        right = features.get("right_foot_contact")
        confidence = features.get("foot_contact_confidence")
        known = (
            np.asarray(confidence)[frame] > 0
            if confidence is not None
            else np.ones(2, dtype=bool)
        )
        return (
            bool(np.asarray(left)[frame]) if left is not None and known[0] else None,
            bool(np.asarray(right)[frame]) if right is not None and known[1] else None,
        )

    @staticmethod
    def _contact_error(source, source_frame: int, target, target_frame: int) -> float:
        pairs = zip(
            TransitionPlanner._contact(source, source_frame),
            TransitionPlanner._contact(target, target_frame),
        )
        # ponytail: unknown contact is not a mismatch; confidence-aware contact
        # estimation is the upgrade path when zero-confidence assets are rebuilt.
        return float(any(a != b for a, b in pairs if a is not None and b is not None))

    @staticmethod
    def _relative_root_xy(skill, frame: int, side: str) -> np.ndarray:
        origin = getattr(skill.boundaries, f"{side}_window_start")
        origin = int(origin) if origin is not None else (0 if side == "entry" else skill.num_frames - 1)
        return np.asarray(skill.qpos[frame, :2] - skill.qpos[origin, :2], dtype=np.float32)

    @staticmethod
    def _velocity(skill, frame: int, key: str, qvel_slice: slice) -> np.ndarray:
        values = (skill.features or {}).get(key)
        if values is not None:
            return np.asarray(values[frame], dtype=np.float32)
        return np.asarray(skill.qvel[frame, qvel_slice], dtype=np.float32)

    def _components(self, source, source_frame: int, target, target_frame: int) -> Dict[str, float]:
        source_pos = np.asarray(source.qpos[source_frame], dtype=np.float32)
        target_pos = np.asarray(target.qpos[target_frame], dtype=np.float32)
        source_vel = np.asarray(source.qvel[source_frame], dtype=np.float32)
        target_vel = np.asarray(target.qvel[target_frame], dtype=np.float32)
        return {
            "joint_pose": float(np.mean(np.abs(source_pos[7:] - target_pos[7:]))),
            "joint_velocity": float(np.mean(np.abs(source_vel[6:] - target_vel[6:]))),
            "root_position": float(
                np.linalg.norm(
                    self._relative_root_xy(source, source_frame, "exit")
                    - self._relative_root_xy(target, target_frame, "entry")
                )
            ),
            "root_height": abs(float(source_pos[2] - target_pos[2])),
            "root_orientation": self._quat_error(source_pos[3:7], target_pos[3:7]),
            "root_linear_velocity": float(
                np.linalg.norm(
                    self._velocity(source, source_frame, "root_linear_velocity_world", slice(0, 3))
                    - self._velocity(target, target_frame, "root_linear_velocity_world", slice(0, 3))
                )
            ),
            "root_angular_velocity": float(
                np.linalg.norm(
                    self._velocity(source, source_frame, "root_angular_velocity", slice(3, 6))
                    - self._velocity(target, target_frame, "root_angular_velocity", slice(3, 6))
                )
            ),
            "foot_contact": self._contact_error(source, source_frame, target, target_frame),
        }

    def _window(self, skill, side: str) -> range:
        boundaries = skill.boundaries
        start = getattr(boundaries, f"{side}_window_start")
        end = getattr(boundaries, f"{side}_window_end")
        fallback = int(self.config.get(f"{side}_window_frames", 60))
        if start is None or end is None or int(end) <= int(start):
            start, end = ((max(0, skill.num_frames - fallback), skill.num_frames) if side == "exit" else (0, min(skill.num_frames, fallback)))
        return range(max(0, int(start)), min(skill.num_frames, int(end)))

    def _best_match(self, source, target) -> Dict[str, Any]:
        thresholds = self._thresholds()
        weights = self._weights()
        best = None
        for source_frame in self._window(source, "exit"):
            for target_frame in self._window(target, "entry"):
                components = self._components(source, source_frame, target, target_frame)
                failed = [name for name, value in components.items() if value > thresholds[name]]
                match = {
                    "source_frame": int(source_frame),
                    "target_frame": int(target_frame),
                    "component_costs": components,
                    "total_cost": float(sum(weights[name] * value for name, value in components.items())),
                    "failed_thresholds": failed,
                    "thresholds": thresholds,
                    "compatible": not failed,
                }
                if best is None or match["total_cost"] < best["total_cost"]:
                    best = match
        if best is None:
            raise ValueError("SkillMotion boundary window is empty")
        return best

    def _validated_motion(self, action_id: str):
        if action_id not in getattr(self.skill_registry, "skills", {}):
            return None
        spec = self.skill_registry.get(action_id)
        if hasattr(spec, "source_candidates"):
            valid = False
            for source in spec.source_candidates():
                validation = dict(source.get("validation") or {})
                if (
                    source.get("source_type") == "skill"
                    and str((validation.get("single_skill") or {}).get("status", "")).lower() == "passed"
                    and str((validation.get("stand_transition") or {}).get("status", "")).lower() == "passed"
                ):
                    valid = True
                    break
            if not valid:
                return None
        try:
            return self.motion_adapter.load_skill(action_id)
        except (KeyError, OSError, ValueError):
            return None

    def _interpolation_spec(self, from_skill: str, to_skill: str, match: Dict[str, Any]) -> TransitionSpec:
        return TransitionSpec(
            from_skill=from_skill,
            to_skill=to_skill,
            mode="interpolation",
            num_frames=int(self.config.get("interpolation_frames", 24)),
            interpolation_mode="hermite",
            hermite_tension=1.0,
            selected_exit_motion_frame=int(match["source_frame"]),
            selected_entry_motion_frame=int(match["target_frame"]),
            reason="compatible_boundary_pair",
        )

    def plan_pair(self, from_skill: str, to_skill: str) -> TransitionPlan:
        if not self.enabled:
            spec = TransitionSpec(from_skill, to_skill, mode="reject", reason="transition_planner_disabled")
            return TransitionPlan(spec, "reject", spec.reason, {"selected_transitions": []})

        source = self.motion_adapter.load_skill(from_skill)
        target = self.motion_adapter.load_skill(to_skill)
        direct = self._best_match(source, target)
        diagnostics: Dict[str, Any] = {
            "direct_match": direct,
            "selected_transitions": [],
            "searches": [],
        }
        if direct["compatible"]:
            return TransitionPlan(
                self._interpolation_spec(from_skill, to_skill, direct),
                "interpolation",
                "best_boundary_pair_within_thresholds",
                diagnostics,
            )

        candidates = {
            action_id: motion
            for action_id in self.transition_candidates
            if action_id not in {from_skill, to_skill}
            for motion in [self._validated_motion(action_id)]
            if motion is not None
        }
        used: set[str] = set()
        current_name, current = from_skill, source
        duration_weight = float(self.config.get("duration_penalty", 0.05))
        max_inserted = min(5, max(0, int(self.config.get("max_inserted_transitions", 5))))

        for search_index in range(max_inserted):
            ranked = []
            for action_id, candidate in candidates.items():
                if action_id in used:
                    continue
                entry = self._best_match(current, candidate)
                exit_match = self._best_match(candidate, target)
                duration_penalty = duration_weight * float(candidate.num_frames) / float(candidate.fps)
                ranked.append(
                    {
                        "action_id": action_id,
                        "asset_id": candidate.asset_id,
                        "entry": entry,
                        "exit": exit_match,
                        "entry_cost": float(entry["total_cost"]),
                        "exit_cost": float(exit_match["total_cost"]),
                        "duration_penalty": duration_penalty,
                        "score": float(entry["total_cost"] + exit_match["total_cost"] + duration_penalty),
                        # A bridge body must contain at least one forward frame.
                        # Independent entry/exit searches used to admit [119, 25).
                        "valid": bool(
                            entry["compatible"]
                            and int(entry["target_frame"]) < int(exit_match["source_frame"])
                        ),
                    }
                )
            ranked.sort(key=lambda item: item["score"])
            diagnostics["searches"].append({
                "search": search_index + 1,
                "current_skill": current_name,
                "candidates": ranked,
            })
            selected = next((item for item in ranked if item["valid"]), None)
            if selected is None:
                break

            action_id = str(selected["action_id"])
            used.add(action_id)
            if diagnostics["selected_transitions"]:
                prior = diagnostics["selected_transitions"][-1]
                new_exit = int(selected["entry"]["source_frame"])
                if new_exit <= int(prior["entry_frame"]):
                    break
                prior["exit_frame"] = new_exit
            record = {
                "action_id": action_id,
                "asset_id": selected["asset_id"],
                "entry_cost": selected["entry_cost"],
                "exit_cost": selected["exit_cost"],
                "duration_penalty": selected["duration_penalty"],
                "score": selected["score"],
                "entry_component_costs": dict(selected["entry"]["component_costs"]),
                "exit_component_costs": dict(selected["exit"]["component_costs"]),
                "source_exit_frame": int(selected["entry"]["source_frame"]),
                "entry_frame": int(selected["entry"]["target_frame"]),
                "exit_frame": int(selected["exit"]["source_frame"]),
                "target_entry_frame": int(selected["exit"]["target_frame"]),
                "entry_failed_thresholds": list(selected["entry"]["failed_thresholds"]),
                "failed_thresholds": list(selected["exit"]["failed_thresholds"]),
            }
            diagnostics["selected_transitions"].append(record)
            if selected["exit"]["compatible"]:
                spec = TransitionSpec(
                    from_skill=from_skill,
                    to_skill=to_skill,
                    mode="bridge",
                    bridge_skill=diagnostics["selected_transitions"][0]["action_id"],
                    pre_bridge_interp_frames=int(self.config.get("interpolation_frames", 24)),
                    post_bridge_interp_frames=int(self.config.get("interpolation_frames", 24)),
                    interpolation_mode="hermite",
                    hermite_tension=1.0,
                    selected_exit_motion_frame=int(direct["source_frame"]),
                    selected_entry_motion_frame=int(selected["exit"]["target_frame"]),
                    reason="validated_transition_motion_chain",
                )
                return TransitionPlan(spec, "bridge", "target_reached_through_transition_library", diagnostics)
            current_name, current = action_id, candidates[action_id]

        spec = TransitionSpec(
            from_skill=from_skill,
            to_skill=to_skill,
            mode="reject",
            reason="no_valid_transition_path",
            rejection_reason="target_unreachable_within_five_transition_motions",
        )
        diagnostics["failed_thresholds"] = list(
            (diagnostics["selected_transitions"][-1]["failed_thresholds"] if diagnostics["selected_transitions"] else direct["failed_thresholds"])
        )
        diagnostics["selected_action_ids"] = [item["action_id"] for item in diagnostics["selected_transitions"]]
        return TransitionPlan(spec, "reject", spec.rejection_reason, diagnostics)

    def plan(self, fallback_spec, robot_state, next_skill_spec, next_motion, match) -> TransitionPlan:
        return self.plan_pair(fallback_spec.from_skill, fallback_spec.to_skill)

    def plan_with_retrieval(self, fallback_spec, robot_state, next_skill_spec, next_motion, match) -> TransitionPlan:
        return self.plan(fallback_spec, robot_state, next_skill_spec, next_motion, match)
