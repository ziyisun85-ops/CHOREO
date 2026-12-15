"""Active bridge pool must equal paper Table S2 (rejected entries are audit-only)."""
from execution_runtime.transition_candidate_pool import (
    get_active_candidates,
    get_rejected_candidates,
)

TABLE_S2 = [
    "stable_stand_bridge", "crouchwalk_bridge", "rl_stabilize_stand", "idle_stand_sway",
    "at_ease_then_step_back", "step_back_right_face_right_diagonal",
    "fighting_ready_stance", "jolt_then_stand_tall",
]


def test_active_pool_is_table_s2():
    assert [c.action_id for c in get_active_candidates()] == TABLE_S2


def test_rejected_entries_carry_reason():
    assert all(c.rejection_reason for c in get_rejected_candidates())
