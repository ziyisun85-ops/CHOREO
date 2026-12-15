"""Frozen transition baselines using the normal Runtime and SkillMotion library."""
from __future__ import annotations

import numpy as np

from execution_runtime.transition.planner import TransitionPlan
from execution_runtime.transition.registry import TransitionSpec


class BaselineTransitionPlanner:
    def __init__(self, method, motion_adapter, candidates=(), frames=24,
                 stand_skill="stable_stand_bridge", windows=None):
        if method not in {"direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching"}:
            raise ValueError(method)
        self.method = method
        self.motion_adapter = motion_adapter
        self.candidates = tuple(candidates)
        self.frames = int(frames)
        self.stand_skill = stand_skill
        self.windows = windows or {}

    def plan(self, fallback_spec, robot_state, next_skill_spec, next_motion, match):
        source, target = fallback_spec.from_skill, fallback_spec.to_skill
        entry = int(match.start_frame)
        spec = TransitionSpec(source, target, mode="interpolation", num_frames=self.frames,
                              interpolation_mode="hermite", selected_entry_motion_frame=entry,
                              reason=self.method)
        diagnostics = {"selected_transitions": []}
        if self.method == "direct":
            spec.mode = "direct"
            return TransitionPlan(spec, "direct", spec.reason, diagnostics)
        if self.method == "fixed_hermite":
            return TransitionPlan(spec, "interpolation", spec.reason, diagnostics)

        choices = [self.stand_skill] if self.method == "fixed_stand_bridge" else self.candidates
        ranked = []
        for action in choices:
            if self.method == "motion_matching" and action in {source, target}:
                continue
            motion = self.motion_adapter.load_skill(action)
            start = int(motion.boundaries.default_start_frame)
            end = int(motion.boundaries.default_end_frame or motion.num_frames) - 1
            if self.method == "fixed_stand_bridge":
                start = max(start, end - 119)
            if self.method == "motion_matching":
                window = self.windows.get(action, {})
                entries = np.asarray(window.get("entry", [start]), dtype=int)
                exits = np.asarray(window.get("exit", [end]), dtype=int)
                entry_cost = np.abs(motion.qpos[entries, 7:] - robot_state.dof_pos).mean(axis=1)
                exit_cost = np.abs(motion.qpos[exits, 7:] - next_motion.dof_pos[entry]).mean(axis=1)
                scores = entry_cost[:, None] + exit_cost[None, :]
                scores[entries[:, None] >= exits[None, :]] = np.inf
                if not np.isfinite(scores).any():
                    continue
                a, b = np.unravel_index(np.argmin(scores), scores.shape)
                start, end, score = int(entries[a]), int(exits[b]), float(scores[a,b])
            else:
                score = 0.
            ranked.append((score, action, motion, start, end))
        if not ranked:
            spec.rejection_reason = "empty_shared_bridge_pool"
            return TransitionPlan(spec, "reject", spec.rejection_reason, diagnostics)
        score, action, motion, start, end = min(ranked, key=lambda x: (x[0], x[1]))
        selected = dict(action_id=action, asset_id=motion.asset_id, entry_frame=start,
                        exit_frame=end, source_exit_frame=-1, target_entry_frame=entry,
                        entry_cost=score, exit_cost=0., duration_penalty=0., score=score,
                        entry_component_costs={}, exit_component_costs={},
                        entry_failed_thresholds=[], failed_thresholds=[])
        diagnostics.update(selected_transitions=[selected],
                           candidate_ids=list(choices), selection_basis="fixed_boundary_window_joint_pose_l1")
        spec.mode = "bridge"
        spec.bridge_skill = action
        spec.pre_bridge_interp_frames = spec.post_bridge_interp_frames = self.frames
        return TransitionPlan(spec, "bridge", spec.reason, diagnostics)
