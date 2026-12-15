from types import SimpleNamespace

import numpy as np

from execution_runtime.matcher import MatchResult, MotionMatcher
from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.robot_state import MatchConfig, RobotState


def test_exact_entry_phase_can_extend_global_search_window() -> None:
    num_frames = 100
    motion = SimpleNamespace(
        fps=30.0,
        num_frames=num_frames,
        root_pos=np.zeros((num_frames, 3), dtype=np.float32),
        root_rot=np.tile(
            np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            (num_frames, 1),
        ),
        dof_pos=np.zeros((num_frames, 2), dtype=np.float32),
    )
    robot_state = RobotState(
        root_pos=np.zeros(3, dtype=np.float32),
        root_quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        dof_pos=np.zeros(2, dtype=np.float32),
        root_lin_vel=np.zeros(3, dtype=np.float32),
        root_ang_vel=np.zeros(3, dtype=np.float32),
        dof_vel=np.zeros(2, dtype=np.float32),
    )
    skill_spec = SimpleNamespace(
        matching_mode="pose_search",
        default_start_frame=0,
        default_end_frame=None,
        library_entry="asset",
        source_candidates=lambda: [],
    )

    result = MotionMatcher(MatchConfig(mode="pose_search", search_window=60)).select(
        robot_state,
        skill_spec,
        motion,
        entry_matching_contract={
            "min_search_frame_offset": 75,
            "max_search_frame_offset": 75,
        },
    )

    assert result.start_frame == 75
    assert result.diagnostics["search_frame_range"] == [75, 75]


def test_contact_alignment_preserves_exact_entry_phase() -> None:
    match = MatchResult(
        motion_path="skill:asset",
        start_frame=75,
        end_frame=100,
        score=0.0,
        reason="pose_search_match",
        diagnostics={
            "entry_contract": {
                "min_search_frame_offset": 75,
                "max_search_frame_offset": 75,
            }
        },
    )

    aligned = HarnessOrchestrator._align_match_to_contacts(
        SimpleNamespace(), None, None, None, match
    )

    assert aligned is match
