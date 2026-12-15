"""Curated transition candidate pool for bridge retrieval.

Each entry describes an action that can serve as a single-segment
bridge between two main skills. The pool is the authoritative source for
bridge retrieval — only motions listed here are considered.

Execution Runtime resolves each action_id to a validated concrete asset_id
before retrieval. Unregistered or generative-only actions are ignored.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class BridgeCandidate:
    """One candidate motion that can bridge skills."""

    name: str
    action_id: str
    # default frame window inside the motion asset
    start_frame: int
    end_frame_exclusive: int
    fps: float
    skill_type: str  # stabilization, locomotion, full_body, etc.
    recovery_tag: str  # normal, dynamic, high_risk, safe_reentry

    # entry-side characteristics (start of bridge)
    entry_root_height_min: float = 0.65
    entry_root_height_max: float = 1.05
    entry_support_mode: str = "double_support"  # double_support, right_support, left_support
    entry_root_velocity_max: float = 0.5
    entry_torso_tilt_max: float = 0.35

    # exit-side characteristics (end of bridge)
    exit_root_height_min: float = 0.65
    exit_root_height_max: float = 1.05
    exit_support_mode: str = "double_support"
    exit_root_velocity_max: float = 0.3
    exit_torso_tilt_max: float = 0.25

    # quality metadata
    quality_factor: float = 0.8  # 0..1, derived from tracker_audit
    description: str = ""
    rejection_reason: Optional[str] = None  # if rejected from pool


# ── curated pool ──────────────────────────────────────────────────────────
# Each entry hand-reviewed for bridge suitability.
# Rejected entries are kept with rejection_reason for audit trail.

CURATED_BRIDGE_POOL: List[BridgeCandidate] = [
    BridgeCandidate(
        name="stable_stand_bridge",
        action_id="stable_stand_bridge",
        start_frame=0,
        end_frame_exclusive=222,
        fps=29.932279909706544,
        skill_type="stabilization",
        recovery_tag="safe_reentry",
        entry_root_height_min=0.72,
        entry_root_height_max=0.98,
        entry_support_mode="double_support",
        entry_root_velocity_max=0.25,
        entry_torso_tilt_max=0.20,
        exit_root_height_min=0.72,
        exit_root_height_max=0.95,
        exit_support_mode="double_support",
        exit_root_velocity_max=0.10,
        exit_torso_tilt_max=0.15,
        quality_factor=0.85,
        description="Walk-to-stand deceleration clip; double-support entry and exit. "
                    "Used by all three existing bridge aliases (different slices).",
    ),
    BridgeCandidate(
        name="crouchwalk_bridge",
        action_id="crouchwalk_bridge",
        start_frame=0,
        end_frame_exclusive=227,
        fps=29.933774834437088,
        skill_type="stabilization",
        recovery_tag="normal",
        entry_root_height_min=0.45,
        entry_root_height_max=0.86,
        entry_support_mode="double_support",
        entry_root_velocity_max=0.25,
        entry_torso_tilt_max=0.40,
        exit_root_height_min=0.72,
        exit_root_height_max=0.95,
        exit_support_mode="double_support",
        exit_root_velocity_max=0.12,
        exit_torso_tilt_max=0.18,
        quality_factor=0.75,
        description="Crouch-walk-to-stand transition. Good exit to stand-ready; "
                    "entry requires crouched state.",
    ),
    BridgeCandidate(
        name="rl_stabilize_stand",
        action_id="rl_stabilize_stand",
        start_frame=0,
        end_frame_exclusive=199,
        fps=50.0,
        skill_type="stabilization",
        recovery_tag="safe_reentry",
        entry_root_height_min=0.40,
        entry_root_height_max=1.00,
        entry_support_mode="any",
        entry_root_velocity_max=1.0,
        entry_torso_tilt_max=0.5,
        exit_root_height_min=0.72,
        exit_root_height_max=0.95,
        exit_support_mode="double_support",
        exit_root_velocity_max=0.1,
        exit_torso_tilt_max=0.2,
        quality_factor=0.90,
        description="RL-rollout recovery hold targeting stand-ready. Very flexible "
                    "entry but should be reserved for recovery scenarios.",
    ),
    BridgeCandidate(
        name="idle_stand_sway",
        action_id="idle_stand_sway",
        start_frame=0,
        end_frame_exclusive=79,
        fps=29.98,  # ~30fps LAFAN1 import
        skill_type="full_body",
        recovery_tag="normal",
        entry_root_height_min=0.72,
        entry_root_height_max=1.00,
        entry_support_mode="double_support",
        entry_root_velocity_max=0.20,
        entry_torso_tilt_max=0.20,
        exit_root_height_min=0.72,
        exit_root_height_max=1.00,
        exit_support_mode="double_support",
        exit_root_velocity_max=0.15,
        exit_torso_tilt_max=0.15,
        quality_factor=0.65,
        description="Gentle idle sway with subtle weight shifts. Short clip; "
                    "suitable as a soft bridge between low-motion skills.",
    ),
    BridgeCandidate(
        name="at_ease_then_step_back",
        action_id="at_ease_then_step_back",
        start_frame=0,
        end_frame_exclusive=101,
        fps=29.98,
        skill_type="locomotion",
        recovery_tag="normal",
        entry_root_height_min=0.72,
        entry_root_height_max=0.98,
        entry_support_mode="double_support",
        entry_root_velocity_max=0.15,
        entry_torso_tilt_max=0.20,
        exit_root_height_min=0.72,
        exit_root_height_max=0.98,
        exit_support_mode="left_support",
        exit_root_velocity_max=0.40,
        exit_torso_tilt_max=0.25,
        quality_factor=0.60,
        description="At-ease pause then step back. Locomotion bridge for changing stance.",
    ),
    BridgeCandidate(
        name="step_back_right_face_right_diagonal",
        action_id="step_back_right_face_right_diagonal",
        start_frame=0,
        end_frame_exclusive=134,
        fps=29.98,
        skill_type="locomotion",
        recovery_tag="normal",
        entry_root_height_min=0.72,
        entry_root_height_max=0.98,
        entry_support_mode="double_support",
        entry_root_velocity_max=0.25,
        entry_torso_tilt_max=0.25,
        exit_root_height_min=0.72,
        exit_root_height_max=0.98,
        exit_support_mode="right_support",
        exit_root_velocity_max=0.35,
        exit_torso_tilt_max=0.20,
        quality_factor=0.55,
        description="Step back with diagonal face direction change.",
    ),
    BridgeCandidate(
        name="fighting_ready_stance",
        action_id="fighting_ready_stance",
        start_frame=0,
        end_frame_exclusive=124,
        fps=29.98,
        skill_type="full_body",
        recovery_tag="dynamic",
        entry_root_height_min=0.72,
        entry_root_height_max=0.95,
        entry_support_mode="double_support",
        entry_root_velocity_max=0.20,
        entry_torso_tilt_max=0.20,
        exit_root_height_min=0.68,
        exit_root_height_max=0.90,
        exit_support_mode="right_support",
        exit_root_velocity_max=0.30,
        exit_torso_tilt_max=0.25,
        quality_factor=0.50,
        description="Dynamic fighting-ready stance. Lateral weight shifts; "
                    "exits in asymmetric right stance.",
    ),
    BridgeCandidate(
        name="jolt_then_stand_tall",
        action_id="jolt_then_stand_tall",
        start_frame=0,
        end_frame_exclusive=72,
        fps=29.98,
        skill_type="full_body",
        recovery_tag="normal",
        entry_root_height_min=0.68,
        entry_root_height_max=0.95,
        entry_support_mode="double_support",
        entry_root_velocity_max=0.15,
        entry_torso_tilt_max=0.25,
        exit_root_height_min=0.78,
        exit_root_height_max=1.00,
        exit_support_mode="double_support",
        exit_root_velocity_max=0.08,
        exit_torso_tilt_max=0.12,
        quality_factor=0.55,
        description="Jolt then stand tall. Short upward recovery motion; "
                    "exits in stable tall stance.",
    ),
    # Rejected candidates — kept for audit trail
    BridgeCandidate(
        name="lean_forward_walk",
        action_id="lean_forward_walk",
        start_frame=0,
        end_frame_exclusive=72,
        fps=29.98,
        skill_type="locomotion",
        recovery_tag="normal",
        rejection_reason="HAS_LOCOMOTION: continuous forward lean walk with no stable exit — "
                        "would inject unwanted locomotion into bridge sequence",
    ),
    BridgeCandidate(
        name="bend_forward_hands_between_legs",
        action_id="bend_forward_hands_between_legs",
        start_frame=0,
        end_frame_exclusive=83,
        fps=29.98,
        skill_type="full_body",
        recovery_tag="normal",
        rejection_reason="EXTREME_POSTURE: torso pitch > 60 deg — incompatible with "
                        "standard stand-ready entry/exit geometry",
    ),
    BridgeCandidate(
        name="raise_arms_forward_arc",
        action_id="raise_arms_forward_arc",
        start_frame=0,
        end_frame_exclusive=44,
        fps=29.98,
        skill_type="upper_body_gesture",
        recovery_tag="dynamic",
        rejection_reason="TOO_SHORT: 44 frames < 2s minimum bridge duration; "
                        "upper-body-only gesture unsuitable for full-body transition",
    ),
    BridgeCandidate(
        name="lean_forward_arms_open",
        action_id="lean_forward_arms_open",
        start_frame=0,
        end_frame_exclusive=52,
        fps=29.98,
        skill_type="full_body",
        recovery_tag="dynamic",
        rejection_reason="TOO_SHORT: 52 frames; dynamic recovery tag; "
                        "torso lean breaks stand-ready invariant",
    ),
    BridgeCandidate(
        name="turn_left_face_left",
        action_id="turn_left_face_left",
        start_frame=0,
        end_frame_exclusive=58,
        fps=29.98,
        skill_type="locomotion",
        recovery_tag="normal",
        rejection_reason="TURN_INJECTION: yaw delta > 30 deg would rotate character "
                        "between skills, breaking task semantics",
    ),
    BridgeCandidate(
        name="turn_right_face_right",
        action_id="turn_right_face_right",
        start_frame=0,
        end_frame_exclusive=111,
        fps=29.98,
        skill_type="locomotion",
        recovery_tag="dynamic",
        rejection_reason="TURN_INJECTION: large yaw delta + dynamic recovery tag",
    ),
    BridgeCandidate(
        name="spread_both_arms",
        action_id="spread_both_arms",
        start_frame=0,
        end_frame_exclusive=95,
        fps=29.98,
        skill_type="upper_body_gesture",
        recovery_tag="normal",
        rejection_reason="UPPER_BODY_ONLY: arm spread gesture without full-body "
                        "stabilization; not suitable for lower-body transition",
    ),
    BridgeCandidate(
        name="hold_arms_out_flat",
        action_id="hold_arms_out_flat",
        start_frame=0,
        end_frame_exclusive=108,
        fps=29.98,
        skill_type="upper_body_gesture",
        recovery_tag="normal",
        rejection_reason="UPPER_BODY_ONLY: sustained arm hold without lower-body "
                        "reference; would lock arms in unnatural pose",
    ),
]


def get_active_candidates() -> List[BridgeCandidate]:
    """Return only accepted (non-rejected) candidates."""
    return [c for c in CURATED_BRIDGE_POOL if c.rejection_reason is None]


def get_rejected_candidates() -> List[BridgeCandidate]:
    """Return rejected candidates with rejection reasons."""
    return [c for c in CURATED_BRIDGE_POOL if c.rejection_reason is not None]


def get_pool_summary() -> Dict:
    """Return a human-readable pool summary."""
    active = get_active_candidates()
    rejected = get_rejected_candidates()
    return {
        "total_candidates": len(CURATED_BRIDGE_POOL),
        "active_candidates": len(active),
        "active_names": [c.name for c in active],
        "rejected_candidates": len(rejected),
        "rejected": [
            {"name": c.name, "reason": c.rejection_reason} for c in rejected
        ],
        "source_assets": list(dict.fromkeys(
            c.action_id for c in active
        )),
        "bridge_are_independent_assets": False,
        "note": "Current active bridges stable_stand_bridge and crouchwalk_bridge "
                "are independent assets (walk_stand.pkl vs crouchwalk_stand.pkl). "
                "rl_stabilize_stand is a separate RL rollout. "
                "All three existing config aliases (walk_to_double_support_stop, "
                "crouch_to_stand_ready, kick_recover_to_stand) are frame slices "
                "of stable_stand_bridge only.",
    }
