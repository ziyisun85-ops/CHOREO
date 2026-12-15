from __future__ import annotations

import copy
import time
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
        component_switches = dict(
            self.config.get("ablation_component_switches") or {}
        )
        self.motion_continuity_score_enabled = bool(
            component_switches.get("motion_continuity_score", True)
        )
        self.bridge_validation_enabled = bool(
            component_switches.get("bridge_validation", True)
        )
        self.force_first_entry_frame = bool(self.config.get("force_first_entry_frame", False))
        self.bridge_search_enabled = bool(self.config.get("bridge_search_enabled", True))
        self.runtime_adaptation_enabled = bool(self.config.get("runtime_adaptation_enabled", True))
        # B1 switches.  Defaults reproduce the production adaptive_v1 planner.
        self.nominal_state_transition = bool(
            self.config.get("nominal_state_transition", False)
        )
        self.adaptive_decision_enabled = bool(
            self.config.get("adaptive_decision_enabled", True)
        )
        self.stand_fallback_enabled = bool(
            self.config.get("stand_fallback_enabled", True)
        )
        self.rejected_transition_candidates = {
            str(action_id)
            for action_id in self.config.get("rejected_transition_candidates", []) or []
        }
        configured = self.config.get("transition_library")
        self.transition_candidates = list(
            transition_candidates
            if transition_candidates is not None
            else configured if configured is not None
            else dict.fromkeys(c.action_id for c in get_active_candidates())
        )
        self._pair_cache: dict[tuple[str, str, str, str], TransitionPlan] = {}
        self._motion_cache: dict[str, Any] = {}
        self._runtime_diagnostics: Dict[str, Any] = {}
        self.pair_contracts: dict[tuple[str, str], dict[str, Any]] = {}
        for raw_contract in self.config.get("pair_contracts", []) or []:
            contract = dict(raw_contract or {})
            source = str(contract.get("from_action_id") or "")
            target = str(contract.get("to_action_id") or "")
            mode = str(contract.get("mode") or "")
            if not source or not target:
                raise ValueError("transition pair contract requires from/to action IDs")
            if mode not in {
                "safe_stand_bridge",
                "hermite_interpolation",
                "quintic_interpolation",
            }:
                raise ValueError(f"unsupported transition pair contract mode: {mode}")
            if "interpolation_frames" in contract:
                frames = int(contract["interpolation_frames"])
                if mode not in {
                    "hermite_interpolation",
                    "quintic_interpolation",
                } or frames < 3:
                    raise ValueError(
                        "pair interpolation_frames requires an interpolation "
                        "mode and at least three frames"
                    )
                contract["interpolation_frames"] = frames
            if "stand_bridge_body_frames" in contract:
                body_frames = int(contract["stand_bridge_body_frames"])
                if mode != "safe_stand_bridge" or body_frames < 2:
                    raise ValueError(
                        "pair stand_bridge_body_frames requires safe_stand_bridge "
                        "mode and at least two frames"
                    )
                contract["stand_bridge_body_frames"] = body_frames
            key = (source, target)
            if key in self.pair_contracts:
                raise ValueError(f"duplicate transition pair contract: {source}->{target}")
            self.pair_contracts[key] = contract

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
        first_compatible = None
        for source_frame in self._window(source, "exit"):
            for target_frame in ([0] if self.force_first_entry_frame else self._window(target, "entry")):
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
                    "motion_continuity_score_enabled": (
                        self.motion_continuity_score_enabled
                    ),
                }
                if not failed and first_compatible is None:
                    first_compatible = match
                if best is None or (
                    self.motion_continuity_score_enabled
                    and match["total_cost"] < best["total_cost"]
                ):
                    best = match
        if best is None:
            raise ValueError("SkillMotion boundary window is empty")
        if not self.motion_continuity_score_enabled and first_compatible is not None:
            best = first_compatible
        best["selection_basis"] = (
            "minimum_weighted_motion_continuity_cost"
            if self.motion_continuity_score_enabled
            else "first_threshold_compatible_boundary_in_frozen_window_order"
        )
        return best

    def set_live_context(self, diagnostics: Optional[Dict[str, Any]]) -> None:
        """Attach diagnostics for the next boundary without changing the public plan API."""
        self._runtime_diagnostics = dict(diagnostics or {})

    def _match_record(
        self,
        components: Dict[str, float],
        *,
        source_frame: int,
        target_frame: int,
        selection_basis: str,
    ) -> Dict[str, Any]:
        thresholds = self._thresholds()
        weights = self._weights()
        failed = [name for name, value in components.items() if value > thresholds[name]]
        return {
            "source_frame": int(source_frame),
            "target_frame": int(target_frame),
            "component_costs": components,
            "total_cost": float(
                sum(weights[name] * value for name, value in components.items())
            ),
            "failed_thresholds": failed,
            "thresholds": thresholds,
            "compatible": not failed,
            "selection_basis": selection_basis,
            "motion_continuity_score_enabled": (
                self.motion_continuity_score_enabled
            ),
        }

    def _live_components(self, robot_state, target, target_frame: int) -> Dict[str, float]:
        target_pos = np.asarray(target.qpos[target_frame], dtype=np.float32)
        target_vel = np.asarray(target.qvel[target_frame], dtype=np.float32)
        state_quat = np.asarray(robot_state.root_quat, dtype=np.float32)
        state_quat_xyzw = np.array(
            [state_quat[1], state_quat[2], state_quat[3], state_quat[0]],
            dtype=np.float32,
        )
        live_contacts = dict(self._runtime_diagnostics.get("foot_contacts") or {})
        target_contacts = self._contact(target, target_frame)
        known_contact_pairs = [
            (target_contacts[index], live_contacts.get(name))
            for index, name in enumerate(("left", "right"))
            if target_contacts[index] is not None and name in live_contacts
        ]
        contact_error = float(
            any(bool(target_contact) != bool(live_contact)
                for target_contact, live_contact in known_contact_pairs)
        )
        return {
            "joint_pose": float(
                np.mean(np.abs(np.asarray(robot_state.dof_pos) - target_pos[7:]))
            ),
            "joint_velocity": float(
                np.mean(np.abs(np.asarray(robot_state.dof_vel) - target_vel[6:]))
            ),
            # Target clips are reanchored to the current root XY before execution.
            "root_position": 0.0,
            "root_height": abs(float(robot_state.root_pos[2] - target_pos[2])),
            "root_orientation": self._quat_error(state_quat_xyzw, target_pos[3:7]),
            "root_linear_velocity": float(
                np.linalg.norm(
                    np.asarray(robot_state.root_lin_vel)
                    - self._velocity(
                        target,
                        target_frame,
                        "root_linear_velocity_world",
                        slice(0, 3),
                    )
                )
            ),
            "root_angular_velocity": float(
                np.linalg.norm(
                    np.asarray(robot_state.root_ang_vel)
                    - self._velocity(
                        target,
                        target_frame,
                        "root_angular_velocity",
                        slice(3, 6),
                    )
                )
            ),
            "foot_contact": contact_error,
        }

    def _best_live_match(
        self,
        robot_state,
        target,
        *,
        preferred_frame: Optional[int] = None,
    ) -> Dict[str, Any]:
        frames = [0] if self.force_first_entry_frame else list(self._window(target, "entry"))
        if preferred_frame is not None and not self.force_first_entry_frame:
            preferred = max(0, min(int(preferred_frame), target.num_frames - 1))
            if preferred not in frames:
                frames.append(preferred)
        best = None
        first_compatible = None
        for target_frame in frames:
            record = self._match_record(
                self._live_components(robot_state, target, target_frame),
                source_frame=-1,
                target_frame=target_frame,
                selection_basis="live_robot_state",
            )
            if record["compatible"] and first_compatible is None:
                first_compatible = record
            if best is None or (
                self.motion_continuity_score_enabled
                and record["total_cost"] < best["total_cost"]
            ):
                best = record
        if best is None:
            raise ValueError("SkillMotion entry window is empty")
        if not self.motion_continuity_score_enabled and first_compatible is not None:
            best = first_compatible
        best["selection_basis"] = (
            "live_robot_state_minimum_weighted_motion_continuity_cost"
            if self.motion_continuity_score_enabled
            else "live_robot_state_first_threshold_compatible_frame_in_frozen_order"
        )
        return best

    def _validated_motion(self, action_id: str):
        if action_id in self._motion_cache:
            return self._motion_cache[action_id]
        if action_id not in getattr(self.skill_registry, "skills", {}):
            return None
        if (
            self.bridge_validation_enabled
            and action_id in self.rejected_transition_candidates
        ):
            return None
        spec = self.skill_registry.get(action_id)
        if self.bridge_validation_enabled and hasattr(spec, "source_candidates"):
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
            motion = self.motion_adapter.load_skill(action_id)
            self._motion_cache[action_id] = motion
            return motion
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
            selected_exit_motion_frame=max(0, int(match["source_frame"])),
            selected_entry_motion_frame=int(match["target_frame"]),
            reason="compatible_boundary_pair",
        )

    def _plan_route(
        self,
        from_skill: str,
        to_skill: str,
        *,
        robot_state=None,
        preferred_entry_frame: Optional[int] = None,
    ) -> TransitionPlan:
        if not self.enabled:
            spec = TransitionSpec(from_skill, to_skill, mode="reject", reason="transition_planner_disabled")
            return TransitionPlan(spec, "reject", spec.reason, {"selected_transitions": []})

        source = self.motion_adapter.load_skill(from_skill)
        target = self.motion_adapter.load_skill(to_skill)
        direct = (
            self._best_live_match(
                robot_state,
                target,
                preferred_frame=preferred_entry_frame,
            )
            if robot_state is not None
            else self._best_match(source, target)
        )
        diagnostics: Dict[str, Any] = {
            "direct_match": direct,
            "selected_transitions": [],
            "searches": [],
            "route_selection_basis": (
                "live_robot_state" if robot_state is not None else "asset_boundary_geometry"
            ),
            "ablation_component_switches": {
                "motion_continuity_score": self.motion_continuity_score_enabled,
                "bridge_validation": self.bridge_validation_enabled,
            },
            "transition_candidate_ids": list(self.transition_candidates),
            "bridge_validation_rejected_candidate_ids": sorted(
                self.rejected_transition_candidates
            ),
        }
        if direct["compatible"]:
            return TransitionPlan(
                self._interpolation_spec(from_skill, to_skill, direct),
                "interpolation",
                "best_boundary_pair_within_thresholds",
                diagnostics,
            )

        retrieval_started = time.perf_counter()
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
                entry = (
                    self._best_live_match(robot_state, candidate)
                    if robot_state is not None and search_index == 0
                    else self._best_match(current, candidate)
                )
                exit_match = self._best_match(candidate, target)
                duration_penalty = duration_weight * float(candidate.num_frames) / float(candidate.fps)
                continuity_cost = float(
                    entry["total_cost"] + exit_match["total_cost"]
                )
                selection_score = (
                    continuity_cost + duration_penalty
                    if self.motion_continuity_score_enabled
                    else duration_penalty
                )
                ranked.append(
                    {
                        "action_id": action_id,
                        "asset_id": candidate.asset_id,
                        "entry": entry,
                        "exit": exit_match,
                        "entry_cost": float(entry["total_cost"]),
                        "exit_cost": float(exit_match["total_cost"]),
                        "duration_penalty": duration_penalty,
                        "motion_continuity_cost": continuity_cost,
                        "score": float(selection_score),
                        "score_selection_basis": (
                            "motion_continuity_plus_duration"
                            if self.motion_continuity_score_enabled
                            else "duration_only_frozen_candidate_order_tiebreak"
                        ),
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
                    selected_exit_motion_frame=max(0, int(direct["source_frame"])),
                    selected_entry_motion_frame=int(selected["exit"]["target_frame"]),
                    reason="validated_transition_motion_chain",
                )
                diagnostics["retrieval_wall_s"] = time.perf_counter() - retrieval_started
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
        diagnostics["retrieval_wall_s"] = time.perf_counter() - retrieval_started
        return TransitionPlan(spec, "reject", spec.rejection_reason, diagnostics)

    def plan_pair(self, from_skill: str, to_skill: str) -> TransitionPlan:
        source = self.motion_adapter.load_skill(from_skill)
        target = self.motion_adapter.load_skill(to_skill)
        key = (
            from_skill,
            str(getattr(source, "asset_id", "")),
            to_skill,
            str(getattr(target, "asset_id", "")),
        )
        if key not in self._pair_cache:
            self._pair_cache[key] = self._plan_route(from_skill, to_skill)
        return copy.deepcopy(self._pair_cache[key])

    def _hermite_fallback(
        self,
        fallback_spec: TransitionSpec,
        planned: TransitionPlan,
        target_frame: int,
        reason: str,
    ) -> TransitionPlan:
        spec = TransitionSpec(
            from_skill=fallback_spec.from_skill,
            to_skill=fallback_spec.to_skill,
            mode="interpolation",
            num_frames=int(self.config.get("interpolation_frames", 24)),
            interpolation_mode="hermite",
            hermite_tension=1.0,
            selected_entry_motion_frame=int(target_frame),
            reason=reason,
        )
        diagnostics = dict(planned.diagnostics or {})
        diagnostics["fallback"] = "actual_state_to_live_matched_target_hermite"
        return TransitionPlan(spec, "interpolation", reason, diagnostics)

    def _quintic_fallback(
        self,
        fallback_spec: TransitionSpec,
        planned: TransitionPlan,
        target_frame: int,
        reason: str,
        num_frames: int | None = None,
    ) -> TransitionPlan:
        spec = TransitionSpec(
            from_skill=fallback_spec.from_skill,
            to_skill=fallback_spec.to_skill,
            mode="interpolation",
            num_frames=int(
                num_frames
                if num_frames is not None
                else self.config.get("interpolation_frames", 24)
            ),
            interpolation_mode="quintic",
            route={"zero_endpoint_acceleration": True},
            selected_entry_motion_frame=int(target_frame),
            reason=reason,
        )
        diagnostics = dict(planned.diagnostics or {})
        diagnostics["fallback"] = "actual_state_to_live_matched_target_quintic"
        return TransitionPlan(spec, "interpolation", reason, diagnostics)

    def _safe_stand_fallback(
        self,
        fallback_spec: TransitionSpec,
        planned: TransitionPlan,
        target_frame: int,
        body_frames_override: int | None = None,
    ) -> TransitionPlan:
        adaptive = dict(self.config.get("adaptive") or {})
        bridge_skill = str(adaptive.get("stand_bridge_skill", "stable_stand_bridge"))
        bridge = self.motion_adapter.load_skill(bridge_skill)
        bridge_end = int(bridge.boundaries.default_end_frame or bridge.num_frames) - 1
        body_frames = max(
            2,
            int(
                body_frames_override
                if body_frames_override is not None
                else adaptive.get("stand_bridge_body_frames", 120)
            ),
        )
        frame_policy = str(
            adaptive.get("stand_bridge_frame_policy", "terminal_stable_tail")
        )
        if frame_policy == "leading_window":
            bridge_start = int(bridge.boundaries.default_start_frame or 0)
            bridge_end = min(bridge_end, bridge_start + body_frames - 1)
        elif frame_policy == "terminal_stable_tail":
            bridge_start = max(
                int(bridge.boundaries.default_start_frame or 0),
                bridge_end - body_frames + 1,
            )
        else:
            raise ValueError(
                f"unsupported stand bridge frame policy: {frame_policy}"
            )
        selected = {
            "action_id": bridge_skill,
            "asset_id": bridge.asset_id,
            "entry_frame": bridge_start,
            "exit_frame": bridge_end,
            "source_exit_frame": -1,
            "target_entry_frame": int(target_frame),
            "entry_cost": 0.0,
            "exit_cost": 0.0,
            "duration_penalty": 0.0,
            "score": 0.0,
            "entry_component_costs": {},
            "exit_component_costs": {},
            "entry_failed_thresholds": [],
            "failed_thresholds": [],
        }
        frames = int(self.config.get("interpolation_frames", 24))
        spec = TransitionSpec(
            from_skill=fallback_spec.from_skill,
            to_skill=fallback_spec.to_skill,
            mode="bridge",
            bridge_skill=bridge_skill,
            pre_bridge_interp_frames=frames,
            post_bridge_interp_frames=frames,
            interpolation_mode="quintic",
            route={"zero_endpoint_acceleration": True},
            selected_entry_motion_frame=int(target_frame),
            reason="adaptive_safe_stand_fallback",
        )
        diagnostics = dict(planned.diagnostics or {})
        diagnostics["base_search"] = copy.deepcopy(planned.diagnostics or {})
        diagnostics["selected_transitions"] = [selected]
        diagnostics["safe_stand_fallback"] = {
            "bridge_skill": bridge_skill,
            "bridge_asset_id": bridge.asset_id,
            "bridge_frame_range": [bridge_start, bridge_end + 1],
            "frame_policy": frame_policy,
        }
        return TransitionPlan(spec, "bridge", spec.reason, diagnostics)

    def _stand_or_forced_hermite(
        self,
        fallback_spec: TransitionSpec,
        planned: TransitionPlan,
        target_frame: int,
        *,
        reason: str = "forced_hermite_stand_fallback_disabled",
    ) -> TransitionPlan:
        """B1(d): replace every stand fallback with a direct Hermite seam."""
        if self.stand_fallback_enabled:
            return self._safe_stand_fallback(fallback_spec, planned, target_frame)
        result = self._hermite_fallback(
            fallback_spec,
            planned,
            target_frame,
            reason,
        )
        result.diagnostics["stand_fallback_enabled"] = False
        return result

    def _plan_final_93p8(
        self,
        fallback_spec: TransitionSpec,
        match,
    ) -> TransitionPlan:
        """Reproduce the frozen route policy used by the 93.8% development run.

        The historical policy first planned from frozen asset-pair geometry,
        then replaced a low-risk bridge/reject with a live-entry Hermite seam.
        Higher-risk rejects used the leading 120-frame stand bridge.  Keeping
        this path explicit prevents later fair-protocol refactors from silently
        changing the final full-system candidate.
        """
        planned = self.plan_pair(fallback_spec.from_skill, fallback_spec.to_skill)
        direct = dict((planned.diagnostics or {}).get("direct_match") or {})
        direct_total = float(direct.get("total_cost", 0.0))
        components = dict(direct.get("component_costs") or {})
        joint_pose_gap = float(components.get("joint_pose", 0.0))
        adaptive = dict(self.config.get("adaptive") or {})
        bridge_override = float(adaptive.get("bridge_override_max_cost", 0.70))
        reject_threshold = float(adaptive.get("reject_hermite_max_cost", 0.60))
        posture_threshold = float(adaptive.get("posture_hermite_max_cost", 0.70))
        posture_min = float(adaptive.get("posture_joint_pose_min_rad", 0.40))
        target_frame = int(match.start_frame)
        pair_contract = self.pair_contracts.get(
            (fallback_spec.from_skill, fallback_spec.to_skill)
        )
        if pair_contract is not None:
            if pair_contract["mode"] == "hermite_interpolation":
                result = self._hermite_fallback(
                    fallback_spec,
                    planned,
                    target_frame,
                    "validated_pair_hermite_interpolation",
                )
                if pair_contract.get("interpolation_frames") is not None:
                    result.spec.num_frames = int(pair_contract["interpolation_frames"])
            elif pair_contract["mode"] == "quintic_interpolation":
                result = self._quintic_fallback(
                    fallback_spec,
                    planned,
                    target_frame,
                    "candidate_pair_quintic_interpolation",
                    num_frames=pair_contract.get("interpolation_frames"),
                )
            else:
                result = self._safe_stand_fallback(
                    fallback_spec,
                    planned,
                    target_frame,
                    body_frames_override=pair_contract.get(
                        "stand_bridge_body_frames"
                    ),
                )
                result.reason = "validated_pair_safe_stand_bridge"
                result.spec.reason = result.reason
            result.diagnostics["pair_contract"] = {
                **pair_contract,
                "selection_basis": "validated_transition_pair_contract",
                "target_entry_frame": target_frame,
            }
            return result

        if not self.motion_continuity_score_enabled:
            if planned.decision != "reject":
                planned.diagnostics["final_93p8_v1"] = {
                    "base_decision": planned.decision,
                    "motion_continuity_score_enabled": False,
                    "selection_basis": "hard_compatibility_and_frozen_candidate_order_only",
                }
                return planned
            result = self._stand_or_forced_hermite(
                fallback_spec,
                planned,
                target_frame,
            )
            result.reason = "safe_stand_without_motion_continuity_score"
            result.spec.reason = result.reason
            result.diagnostics["final_93p8_v1"] = {
                "base_decision": planned.decision,
                "motion_continuity_score_enabled": False,
                "selection_basis": "score_free_reject_fallback",
            }
            return result

        if planned.decision != "reject":
            if planned.decision == "bridge" and direct_total < bridge_override:
                result = self._hermite_fallback(
                    fallback_spec,
                    planned,
                    target_frame,
                    "five_search_hermite_fallback",
                )
                result.diagnostics["final_93p8_v1"] = {
                    "base_decision": planned.decision,
                    "direct_total_cost": direct_total,
                    "override_threshold": bridge_override,
                    "selection_basis": "frozen_pair_geometry",
                }
                return result
            return planned

        posture_override = (
            direct_total < posture_threshold and joint_pose_gap >= posture_min
        )
        if direct_total < reject_threshold or posture_override:
            result = self._hermite_fallback(
                fallback_spec,
                planned,
                target_frame,
                "five_search_hermite_fallback",
            )
            result.diagnostics["final_93p8_v1"] = {
                "base_decision": planned.decision,
                "direct_total_cost": direct_total,
                "joint_pose_gap_rad": joint_pose_gap,
                "base_threshold": reject_threshold,
                "posture_blend_cost_threshold": posture_threshold,
                "posture_blend_joint_pose_min_rad": posture_min,
                "posture_blend_override": posture_override,
                "selection_basis": "rejected_frozen_pair_geometry",
            }
            return result

        result = self._stand_or_forced_hermite(
            fallback_spec,
            planned,
            target_frame,
        )
        result.reason = "safe_stand_after_transition_search_reject"
        result.spec.reason = result.reason
        selected = (result.diagnostics.get("selected_transitions") or [{}])[0]
        result.diagnostics["final_93p8_v1"] = {
            "base_decision": planned.decision,
            "target_entry_frame": target_frame,
            "seam_frames": int(result.spec.pre_bridge_interp_frames or 0),
            "bridge_entry_frame": int(selected.get("entry_frame", -1)),
            "bridge_exit_frame": int(selected.get("exit_frame", -1)),
        }
        return result

    def plan(self, fallback_spec, robot_state, next_skill_spec, next_motion, match) -> TransitionPlan:
        if not self.enabled:
            # Planner off: execute the statically registered transition, if any.
            if fallback_spec is not None and str(getattr(fallback_spec, "mode", "")) not in ("", "reject"):
                return TransitionPlan(fallback_spec, str(fallback_spec.mode), "static_transition_registry",
                                      {"selected_transitions": [], "planner_enabled": False})
            return self._plan_route(fallback_spec.from_skill, fallback_spec.to_skill)
        profile = str(self.config.get("profile", "strict"))
        if profile == "strict" or (robot_state is None and self.runtime_adaptation_enabled):
            return self.plan_pair(fallback_spec.from_skill, fallback_spec.to_skill)
        if profile == "final_93p8_v1":
            return self._plan_final_93p8(fallback_spec, match)
        if profile != "adaptive_v1":
            raise ValueError(f"unsupported transition planner profile: {profile}")

        planner_state = robot_state if self.runtime_adaptation_enabled else None
        if not self.bridge_search_enabled:
            source = self.motion_adapter.load_skill(fallback_spec.from_skill)
            target = self.motion_adapter.load_skill(fallback_spec.to_skill)
            direct = (self._best_live_match(planner_state, target, preferred_frame=int(match.start_frame))
                      if planner_state is not None else self._best_match(source, target))
            diagnostics = {"direct_match": direct, "selected_transitions": [],
                           "searches": [], "retrieval_wall_s": 0.0,
                           "fallback_policy": "fixed_stand_bridge"}
            if direct["compatible"]:
                return TransitionPlan(self._interpolation_spec(fallback_spec.from_skill, fallback_spec.to_skill, direct),
                                      "interpolation", "compatible_boundary_pair", diagnostics)
            rejected = TransitionPlan(TransitionSpec(fallback_spec.from_skill, fallback_spec.to_skill, mode="reject"),
                                      "reject", "bridge_search_disabled", diagnostics)
            return self._stand_or_forced_hermite(fallback_spec, rejected, int(match.start_frame))
        planned = self._plan_route(
            fallback_spec.from_skill,
            fallback_spec.to_skill,
            robot_state=planner_state,
            preferred_entry_frame=int(match.start_frame),
        )
        direct = dict((planned.diagnostics or {}).get("direct_match") or {})
        components = dict(direct.get("component_costs") or {})
        total = float(direct.get("total_cost", float("inf")))
        target_frame = int(direct.get("target_frame", match.start_frame))
        adaptive = dict(self.config.get("adaptive") or {})

        if not self.adaptive_decision_enabled:
            # B1(c): keep the base search decision; only rejects are rescued.
            if planned.decision != "reject":
                planned.diagnostics["adaptive_decision_enabled"] = False
                return planned
            plan = self._stand_or_forced_hermite(
                fallback_spec,
                planned,
                target_frame,
            )
            plan.diagnostics["adaptive_decision_enabled"] = False
            plan.diagnostics["base_decision"] = planned.decision
            return plan

        if (
            planned.decision == "bridge"
            and total < float(adaptive.get("bridge_override_max_cost", 0.70))
        ):
            return self._hermite_fallback(
                fallback_spec,
                planned,
                target_frame,
                "adaptive_live_low_risk_hermite",
            )
        if planned.decision != "reject":
            return planned

        direct_max = float(adaptive.get("reject_hermite_max_cost", 0.60))
        posture_max = float(adaptive.get("posture_hermite_max_cost", 0.70))
        posture_min = float(adaptive.get("posture_joint_pose_min_rad", 0.40))
        posture_override = (
            total < posture_max
            and float(components.get("joint_pose", 0.0)) >= posture_min
        )
        if total < direct_max or posture_override:
            plan = self._hermite_fallback(
                fallback_spec,
                planned,
                target_frame,
                "adaptive_live_reject_hermite_fallback",
            )
            plan.diagnostics["risk_gate"] = {
                "live_total_cost": total,
                "direct_max_cost": direct_max,
                "posture_override": posture_override,
            }
            return plan
        return self._stand_or_forced_hermite(
            fallback_spec,
            planned,
            target_frame,
        )

    def plan_with_retrieval(self, fallback_spec, robot_state, next_skill_spec, next_motion, match) -> TransitionPlan:
        return self.plan(fallback_spec, robot_state, next_skill_spec, next_motion, match)
