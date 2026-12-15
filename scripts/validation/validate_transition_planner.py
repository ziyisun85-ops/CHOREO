"""Validate CHOREO's boundary interpolation and bounded transition-library search."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from execution_runtime.matcher import MotionMatcher
from execution_runtime.reference_ops import concat_reference_frames, slice_motion_to_reference_frames
from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.robot_state import MatchConfig, ReferenceFrames, ReferenceSegment, RobotState
from execution_runtime.transition.builder import TransitionBuilder
from execution_runtime.transition.planner import TransitionPlanner
from execution_runtime.transition.registry import TransitionSpec
from source_adapter.skill import (
    Skill,
    SkillBoundaries,
    SkillRole,
    SkillSource,
    SkillLibraryAdapter,
)
from task_plan.skill_registry import SkillRegistry


def motion(name: str, start: float, end: float, *, frames: int = 8, velocity: float = 0.0) -> Skill:
    joint = np.linspace(start, end, frames, dtype=np.float32)
    qpos = np.zeros((frames, 8), dtype=np.float32)
    qpos[:, 2] = 0.8
    qpos[:, 6] = 1.0
    qpos[:, 7] = joint
    qvel = np.zeros((frames, 7), dtype=np.float32)
    qvel[:, 6] = velocity
    contacts = np.ones(frames, dtype=bool)
    return Skill(
        name=name,
        action_id=name,
        asset_id=f"sm_{name}",
        fps=30.0,
        dof=1,
        qpos=qpos,
        qvel=qvel,
        source=SkillSource(type="manual_clip", original_asset=name),
        role=SkillRole(skill_type="transition"),
        boundaries=SkillBoundaries(
            entry_window_start=0,
            entry_window_end=2,
            exit_window_start=frames - 2,
            exit_window_end=frames,
        ),
        features={
            "left_foot_contact": contacts,
            "right_foot_contact": contacts,
            "root_linear_velocity_world": qvel[:, :3],
            "root_angular_velocity": qvel[:, 3:6],
        },
    )


class Registry:
    def __init__(self, motions):
        self.skills = {
            name: SimpleNamespace(
                name=name,
                action_id=name,
                default_start_frame=0,
                default_end_frame=None,
                source_candidates=lambda: [{
                    "source_type": "skill",
                    "validation": {
                        "single_skill": {"status": "passed"},
                        "stand_transition": {"status": "passed"},
                    },
                }],
            )
            for name in motions
        }

    def get(self, name):
        return self.skills[name]


class Adapter:
    def __init__(self, motions):
        self.motions = motions

    def load_skill(self, name):
        return self.motions[name]

    def load_for_skill(self, name):
        return self.load_skill(name).to_gmt_motion()


CONFIG = {
    "enabled": True,
    "interpolation_frames": 24,
    "max_inserted_transitions": 5,
    "duration_penalty": 0.01,
    "compatibility": {
        "max_joint_pose_error": 0.20,
        "max_joint_velocity_error": 0.20,
        "max_root_position_error": 0.20,
        "max_root_height_error": 0.05,
        "max_root_orientation_error": 0.10,
        "max_root_linear_velocity_error": 0.10,
        "max_root_angular_velocity_error": 0.10,
        "max_foot_contact_error": 0.0,
    },
}


def planner_for(motions, candidates=()):
    registry = Registry(motions)
    adapter = Adapter(motions)
    return TransitionPlanner(registry, adapter, CONFIG, candidates), registry, adapter


def state_at(skill: Skill, frame: int) -> RobotState:
    quat = skill.qpos[frame, 3:7]
    vel = skill.qvel[frame]
    return RobotState(
        root_pos=skill.qpos[frame, :3].copy(),
        root_quat=np.array([quat[3], quat[0], quat[1], quat[2]], dtype=np.float32),
        dof_pos=skill.qpos[frame, 7:].copy(),
        root_lin_vel=vel[:3].copy(),
        root_ang_vel=vel[3:6].copy(),
        dof_vel=vel[6:].copy(),
    )


def cubic_endpoint_velocity(values: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    start = fps * (-11.0 * values[0] + 18.0 * values[1] - 9.0 * values[2] + 2.0 * values[3]) / 6.0
    end = fps * (11.0 * values[-1] - 18.0 * values[-2] + 9.0 * values[-3] - 2.0 * values[-4]) / 6.0
    return start, end


# 1-3. Direct selection, exact endpoints, and endpoint derivative preservation.
source = motion("source", 0.0, 0.0, velocity=0.03)
target = motion("target", 0.1, 0.1, velocity=-0.02)
planner, registry, adapter = planner_for({"source": source, "target": target})
direct = planner.plan_pair("source", "target")
assert direct.decision == "interpolation", direct
match = direct.diagnostics["direct_match"]
builder = TransitionBuilder(registry, adapter, reference_fps=30.0)
segment = builder.build_transition(
    direct.spec,
    state_at(source, match["source_frame"]),
    registry.get("target"),
)
frames = segment.reference_frames
assert np.array_equal(frames.root_pos[0], source.qpos[match["source_frame"], :3])
assert np.array_equal(frames.root_pos[-1], target.qpos[match["target_frame"], :3])
assert np.array_equal(frames.dof_pos[0], source.qpos[match["source_frame"], 7:])
assert np.array_equal(frames.dof_pos[-1], target.qpos[match["target_frame"], 7:])
root_start_vel, root_end_vel = cubic_endpoint_velocity(frames.root_pos, frames.fps)
joint_start_vel, joint_end_vel = cubic_endpoint_velocity(frames.dof_pos, frames.fps)
assert np.allclose(root_start_vel, source.qvel[match["source_frame"], :3], atol=2e-5)
assert np.allclose(root_end_vel, target.qvel[match["target_frame"], :3], atol=2e-5)
assert np.allclose(joint_start_vel, source.qvel[match["source_frame"], 6:], atol=2e-5)
assert np.allclose(joint_end_vel, target.qvel[match["target_frame"], 6:], atol=2e-5)
assert np.all(np.sum(frames.root_rot[:-1] * frames.root_rot[1:], axis=1) >= 0.0)
print("1-3. compatible pair interpolates with exact endpoints and endpoint velocity error < 2e-5")


# 4. One transition motion closes a large gap.
motions = {
    "source": motion("source", 0.0, 0.0),
    "target": motion("target", 3.0, 3.0),
    "bridge_one": motion("bridge_one", 0.0, 3.0),
}
planner, _, _ = planner_for(motions, ["bridge_one"])
one_bridge = planner.plan_pair("source", "target")
assert one_bridge.decision == "bridge", one_bridge
assert [item["action_id"] for item in one_bridge.diagnostics["selected_transitions"]] == ["bridge_one"]
print("4. large gap reaches target through one validated transition motion")

# A bridge whose independently matched exit precedes its entry is never executable.
reverse = motion("bridge_reverse", 3.0, 0.0)
reverse.boundaries.entry_window_start = 6
reverse.boundaries.entry_window_end = 8
reverse.boundaries.exit_window_start = 0
reverse.boundaries.exit_window_end = 2
planner, _, _ = planner_for(
    {
        "source": motion("source", 0.0, 0.0),
        "target": motion("target", 3.0, 3.0),
        "bridge_reverse": reverse,
    },
    ["bridge_reverse"],
)
assert planner.plan_pair("source", "target").decision == "reject"
print("4b. reversed bridge frame ranges are rejected before execution")


# 5-6. Two-stage search chains motions and never reuses one.
motions = {
    "source": motion("source", 0.0, 0.0),
    "target": motion("target", 3.0, 3.0),
    "bridge_a": motion("bridge_a", 0.0, 1.0),
    "bridge_b": motion("bridge_b", 1.0, 3.0),
}
planner, _, _ = planner_for(motions, ["bridge_a", "bridge_b"])
multi = planner.plan_pair("source", "target")
selected = [item["action_id"] for item in multi.diagnostics["selected_transitions"]]
assert multi.decision == "bridge", multi
assert selected == ["bridge_a", "bridge_b"], selected
assert len(selected) == len(set(selected))
print("5-6. multi-motion search succeeds with bridge_a -> bridge_b and no reuse")


# 7. Five unsuccessful insertions terminate in reject.
motions = {"source": motion("source", 0.0, 0.0), "target": motion("target", 6.0, 6.0)}
for index in range(1, 6):
    motions[f"step_{index}"] = motion(f"step_{index}", float(index - 1), float(index))
planner, _, _ = planner_for(motions, [f"step_{index}" for index in range(1, 6)])
rejected = planner.plan_pair("source", "target")
assert rejected.decision == "reject", rejected
assert rejected.reason == "target_unreachable_within_five_transition_motions"
assert rejected.diagnostics["selected_action_ids"] == [f"step_{index}" for index in range(1, 6)]
assert len(rejected.diagnostics["searches"]) == 5
print("7. unreachable target rejects after exactly five selected transition motions")


# 8. A configured fixed stand route is ignored by the formal decision path.
fixed = TransitionSpec(
    "source",
    "target",
    mode="bridge",
    bridge_skill="stable_stand_bridge",
    route={"kind": "library_bridge", "bridge_skill": "stable_stand_bridge"},
)
formal = planner.plan(fixed, None, None, None, None)
assert formal.decision == "reject"
assert "stable_stand_bridge" not in formal.diagnostics["selected_action_ids"]
print("8. fixed stand fallback is ignored; no valid path returns reject")


# 9. Production adaptive routing uses the current robot state, not the source clip tail.
motions = {
    "source": motion("source", 0.0, 0.0),
    "target": motion("target", 3.0, 3.0),
    "stable_stand_bridge": motion(
        "stable_stand_bridge", 0.0, 0.0, frames=223
    ),
}
adaptive_config = {
    **CONFIG,
    "profile": "adaptive_v1",
    "adaptive": {"stand_bridge_body_frames": 120},
}
registry = Registry(motions)
adapter = Adapter(motions)
adaptive = TransitionPlanner(registry, adapter, adaptive_config, [])
adaptive.set_live_context({"foot_contacts": {"left": True, "right": True}})
live_direct = adaptive.plan(
    TransitionSpec("source", "target", mode="interpolation"),
    state_at(motions["target"], 0),
    registry.get("target"),
    adapter.load_for_skill("target"),
    SimpleNamespace(start_frame=0),
)
assert live_direct.decision == "interpolation", live_direct
assert live_direct.diagnostics["route_selection_basis"] == "live_robot_state"
assert live_direct.spec.selected_entry_motion_frame == 0
print("9. live target state selects direct interpolation despite incompatible nominal tails")

# 10. A high-risk live rejection uses the terminal stable tail and quintic seams.
live_fallback = adaptive.plan(
    TransitionSpec("source", "target", mode="interpolation"),
    state_at(motions["source"], 0),
    registry.get("target"),
    adapter.load_for_skill("target"),
    SimpleNamespace(start_frame=0),
)
selected_fallback = live_fallback.diagnostics["selected_transitions"][0]
assert live_fallback.decision == "bridge", live_fallback
assert live_fallback.spec.interpolation_mode == "quintic"
assert selected_fallback["entry_frame"] == 103
assert selected_fallback["exit_frame"] == 222
print("10. high-risk rejection uses the final 120-frame stable tail with quintic seams")

# A pair-specific quintic contract preserves the configured 24-frame latency
# and does not insert a stand bridge.
pair_config = {
    **adaptive_config,
    "profile": "final_93p8_v1",
    "pair_contracts": [
        {
            "from_action_id": "source",
            "to_action_id": "target",
            "mode": "quintic_interpolation",
            "interpolation_frames": 30,
        }
    ],
}
pair_quintic = TransitionPlanner(registry, adapter, pair_config, [])
pair_plan = pair_quintic.plan(
    TransitionSpec("source", "target", mode="interpolation"),
    state_at(motions["source"], 0),
    registry.get("target"),
    adapter.load_for_skill("target"),
    SimpleNamespace(start_frame=0),
)
assert pair_plan.decision == "interpolation"
assert pair_plan.spec.interpolation_mode == "quintic"
assert pair_plan.spec.num_frames == 30
assert not pair_plan.spec.bridge_skill
print("10b. pair-specific quintic uses its bounded frame count and no stand bridge")

short_bridge_config = {
    **adaptive_config,
    "profile": "final_93p8_v1",
    "adaptive": {
        **adaptive_config["adaptive"],
        "stand_bridge_frame_policy": "leading_window",
    },
    "pair_contracts": [
        {
            "from_action_id": "source",
            "to_action_id": "target",
            "mode": "safe_stand_bridge",
            "stand_bridge_body_frames": 24,
        }
    ],
}
short_bridge = TransitionPlanner(registry, adapter, short_bridge_config, [])
short_bridge_plan = short_bridge.plan(
    TransitionSpec("source", "target", mode="interpolation"),
    state_at(motions["source"], 0),
    registry.get("target"),
    adapter.load_for_skill("target"),
    SimpleNamespace(start_frame=0),
)
short_selected = short_bridge_plan.diagnostics["selected_transitions"][0]
assert short_bridge_plan.decision == "bridge"
assert short_bridge_plan.spec.interpolation_mode == "quintic"
assert short_selected["entry_frame"] == 0
assert short_selected["exit_frame"] == 23
print("10c. pair-specific stand bridge honors its bounded 24-frame body")


# Preserve the fixed 30 Hz SkillMotion trajectory contract on real assets.
real_registry = SkillRegistry.from_yaml("configs/skills.yaml")
real_adapter = SkillLibraryAdapter("assets/actions/skills", real_registry)
long_sequence = [
    "walk_forward", "kick_leg", "crouch_down", "diffusion_wave_right_hand",
    "stable_stand_bridge", "dance", "turn_right_90", "fighting_ready_stance",
    "jolt_then_stand_tall",
]
parts = []
for action_id in long_sequence:
    real_motion = real_adapter.load_for_skill(action_id)
    assert real_motion.fps == 30.0, (action_id, real_motion.fps)
    parts.append(slice_motion_to_reference_frames(real_motion, 0, real_motion.num_frames))
combined = concat_reference_frames(parts)
assert combined.fps == 30.0
assert combined.root_pos.shape[0] == sum(part.root_pos.shape[0] for part in parts)
print("11. real SkillMotion assets retain the canonical 30 Hz trajectory contract")

# Zero-confidence contact labels are unknown, not airborne.
known_contact = motion("known_contact", 0.0, 0.0)
unknown_contact = motion("unknown_contact", 0.0, 0.0)
unknown_contact.features["left_foot_contact"][:] = False
unknown_contact.features["right_foot_contact"][:] = False
unknown_contact.features["foot_contact_confidence"] = np.zeros((8, 2), dtype=np.float32)
planner, _, _ = planner_for(
    {"known_contact": known_contact, "unknown_contact": unknown_contact}
)
assert planner.plan_pair("known_contact", "unknown_contact").decision == "interpolation"
print("12. zero-confidence contact labels do not create false transition mismatches")

# Reference lookahead behavior is source-aware in the formal runtime. Legacy
# assets retain the GMT loop-phase contract used for their tracker admission,
# while finite generated clips hold their terminal frame.
orchestrator_probe = object.__new__(HarnessOrchestrator)
orchestrator_probe.reference_contract = {
    "future_reference_end_behavior": "auto"
}
probe_frames = ReferenceFrames(
    fps=30.0,
    root_pos=np.zeros((2, 3), dtype=np.float32),
    root_rot=np.tile(
        np.asarray([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (2, 1)
    ),
    dof_pos=np.zeros((2, 1), dtype=np.float32),
)
legacy_segment = ReferenceSegment(
    "legacy",
    "skill",
    "legacy_action",
    probe_frames,
    metadata={"motion_source": {"source_type": "teleop_demo"}},
)
generated_segment = ReferenceSegment(
    "generated",
    "skill",
    "generated_action",
    probe_frames,
    metadata={"motion_source": {"source_type": "diffusion_generated"}},
)
explicit_segment = ReferenceSegment(
    "explicit",
    "skill",
    "legacy_action",
    probe_frames,
    metadata={
        "motion_source": {"source_type": "teleop_demo"},
        "future_reference_end_behavior": "hold",
    },
)
assert orchestrator_probe._future_reference_end_behavior(legacy_segment) == "wrap"
assert orchestrator_probe._future_reference_end_behavior(generated_segment) == "hold"
assert orchestrator_probe._future_reference_end_behavior(explicit_segment) == "hold"
print("13. GMT future lookahead wraps legacy assets and holds finite generated clips")

# Exact-minimum phase matching is discontinuous when two candidates have almost
# equal scores. An admitted margin must choose the earliest candidate inside the
# near-optimal set, while the zero-margin default preserves the old behavior.
class ScoreProbeMatcher(MotionMatcher):
    def _pose_score(self, robot_state, motion, frame_idx, weights):
        return (1.001, 1.0, 1.1)[frame_idx]


score_probe_motion = SimpleNamespace(num_frames=4)
score_probe_skill = SimpleNamespace(
    default_start_frame=0,
    default_end_frame=None,
    library_entry="score_probe",
    matching_mode="pose_search",
)
exact_match = ScoreProbeMatcher(
    MatchConfig(mode="pose_search", search_window=2)
).select(None, score_probe_skill, score_probe_motion)
robust_match = ScoreProbeMatcher(
    MatchConfig(
        mode="pose_search",
        search_window=2,
        near_optimal_score_margin=0.002,
    )
).select(None, score_probe_skill, score_probe_motion)
assert exact_match.start_frame == 1
assert robust_match.start_frame == 0
assert robust_match.score == 1.001
assert robust_match.reason.endswith("earliest_near_optimal")
print("14. near-tied pose phases choose the earliest admitted entry deterministically")

contract_match = ScoreProbeMatcher(
    MatchConfig(mode="pose_search", search_window=2)
).select(
    None,
    score_probe_skill,
    score_probe_motion,
    entry_matching_contract={
        "near_optimal_score_margin": 0.002,
        "max_search_frame_offset": 1,
    },
    selected_asset_id="asset_selected_by_runtime",
)
assert contract_match.start_frame == 0
assert contract_match.diagnostics["asset_id"] == "asset_selected_by_runtime"
assert contract_match.diagnostics["selection_basis"] == "validated_asset_entry_contract"
assert contract_match.diagnostics["search_frame_range"] == [0, 1]
print("15. runtime-selected asset contracts override inferred candidate ordering")

print("\nAll assertions passed.")
