"""Validate seam/contact mismatch monitor events can enter executable recovery."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.monitor import ExecutionMonitor
from execution_runtime.recovery import RecoveryManager
from execution_runtime.robot_state import ReferenceFrames, ReferenceSegment, RobotState
from source_adapter.skill import SkillLibraryAdapter
from task_plan.skill_registry import SkillRegistry


def _segment() -> ReferenceSegment:
    return ReferenceSegment(
        segment_id="transition_walk_to_crouch",
        segment_type="transition",
        skill_name=None,
        reference_frames=ReferenceFrames(
            fps=30.0,
            root_pos=np.zeros((4, 3), dtype=np.float32),
            root_rot=np.tile(np.asarray([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (4, 1)),
            dof_pos=np.zeros((4, 23), dtype=np.float32),
        ),
        metadata={
            "entry_diagnostics": {
                "target_entry_mismatch": 0.42,
                "root_height_error": 0.09,
                "foot_contact_mismatch": 1.0,
                "foot_slip_risk": 0.31,
            }
        },
    )


def _final_state() -> RobotState:
    return RobotState(
        root_pos=np.asarray([0.0, 0.0, 0.82], dtype=np.float32),
        root_quat=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        dof_pos=np.zeros(23, dtype=np.float32),
        root_lin_vel=np.zeros(3, dtype=np.float32),
        root_ang_vel=np.zeros(3, dtype=np.float32),
        dof_vel=np.zeros(23, dtype=np.float32),
    )


def main() -> int:
    config = yaml.safe_load((REPO_ROOT / "configs" / "harness.yaml").read_text(encoding="utf-8"))
    monitor_cfg = config["execution_monitor"]
    recovery_cfg = dict(monitor_cfg["recovery"])
    recovery_cfg["executable"] = True
    recovery_cfg["trigger_events"] = [
        "fall_detected",
        "seam_velocity_exceeded",
        "foot_contact_mismatch",
    ]

    registry = SkillRegistry.from_yaml(str(REPO_ROOT / "configs" / "skills.yaml"))
    adapter = SkillLibraryAdapter(str(REPO_ROOT / "assets/actions/skills"), registry)
    monitor = ExecutionMonitor(monitor_cfg)
    manager = RecoveryManager(recovery_cfg, skill_adapter=adapter)

    segment = _segment()
    track_result = SimpleNamespace(success=True, failed_reason=None, metrics=None, diagnostics={})
    transition_metrics = SimpleNamespace(seam_vel_delta=0.5)
    events = monitor.analyze(segment, track_result, _final_state(), transition_metrics)
    event_types = [event.event_type for event in events]
    assert "seam_velocity_exceeded" in event_types, event_types
    assert "foot_contact_mismatch" in event_types, event_types
    print("1. monitor emits seam/contact mismatch events")

    seam_event = [event for event in events if event.event_type == "seam_velocity_exceeded"]
    seam_decision = manager.decide(seam_event, segment.segment_id, _final_state())[0]
    assert seam_decision["execute"] is True, seam_decision
    manager.reset_attempts()
    contact_event = [event for event in events if event.event_type == "foot_contact_mismatch"]
    contact_decision = manager.decide(contact_event, segment.segment_id, _final_state())[0]
    assert contact_decision["execute"] is True, contact_decision
    print("2. executable recovery accepts seam/contact mismatch trigger events")

    print("Recovery-trigger event validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
