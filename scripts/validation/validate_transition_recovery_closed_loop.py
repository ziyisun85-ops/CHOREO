"""Validate bridge segments execute directly and monitor-triggered recovery resumes the sequence."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.monitor import ExecutionEvent
from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.robot_state import RobotState
from execution_runtime.transition.registry import TransitionRegistry
from scripts.validation.validate_transition_semantic_chain import _spec
from execution_runtime.plan_compiler import (
    PlannedSkillStep,
    StructuredTaskPlan,
    write_task_plan_bundle,
)
from task_plan.skill_plan import parse_task_sequence
from task_plan.skill_registry import SkillRegistry


OUT_DIR = REPO_ROOT / "outputs" / "validation" / "transition_recovery_closed_loop"


def _robot_state_from_frames(reference_frames) -> RobotState:
    root_rot = np.asarray(reference_frames.root_rot[-1], dtype=np.float32)
    return RobotState(
        root_pos=np.asarray(reference_frames.root_pos[-1], dtype=np.float32).copy(),
        root_quat=np.array([root_rot[3], root_rot[0], root_rot[1], root_rot[2]], dtype=np.float32),
        dof_pos=np.asarray(reference_frames.dof_pos[-1], dtype=np.float32).copy(),
        root_lin_vel=np.zeros(3, dtype=np.float32),
        root_ang_vel=np.zeros(3, dtype=np.float32),
        dof_vel=np.zeros(reference_frames.dof_pos.shape[1], dtype=np.float32),
    )


class _FakeRunner:
    def __init__(self) -> None:
        self.state = RobotState(
            root_pos=np.array([0.0, 0.0, 0.8], dtype=np.float32),
            root_quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            dof_pos=np.zeros(23, dtype=np.float32),
            root_lin_vel=np.zeros(3, dtype=np.float32),
            root_ang_vel=np.zeros(3, dtype=np.float32),
            dof_vel=np.zeros(23, dtype=np.float32),
        )

    def initialize(self):
        return None

    def get_robot_state(self):
        return self.state

    def reset_to_reference_frame(self, reference_frames):
        self.state = _robot_state_from_frames(reference_frames)

    def get_runtime_diagnostics(self):
        return {
            "base_roll": 0.0,
            "base_pitch": 0.0,
            "qvel_norm": 0.0,
            "root_velocity_norm": 0.0,
            "foot_contacts": {"left": True, "right": True},
            "foot_positions": {
                "left": np.array([0.0, 0.05, 0.0], dtype=np.float32),
                "right": np.array([0.0, -0.05, 0.0], dtype=np.float32),
            },
        }

    def track(self, reference_frames, future_reference_frames=None, **kwargs):
        self.state = _robot_state_from_frames(reference_frames)
        return SimpleNamespace(
            success=True,
            num_frames=int(reference_frames.dof_pos.shape[0]),
            failed_reason=None,
            metrics=None,
            diagnostics={},
            video_path=None,
        )


def _build_bundle():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan = StructuredTaskPlan(
        task_id="transition_recovery_closed_loop",
        original_task="walk crouch kick dance",
        normalized_task="walk crouch kick dance",
        sequence=[
            PlannedSkillStep("walk_forward", "walk", duration=5.0, action_category="locomotion"),
            PlannedSkillStep("crouch_down", "crouch", action_category="locomotion"),
            PlannedSkillStep("kick_leg", "kick", action_category="high_dynamics_contact"),
            PlannedSkillStep("dance", "dance", action_category="full_body_expressive"),
        ],
        skill_specs={
            "walk_forward": _spec("walk_forward"),
            "crouch_down": _spec("crouch_down"),
            "kick_leg": _spec("kick_leg"),
            "dance": _spec("dance"),
            "stable_stand_bridge": _spec("stable_stand_bridge"),
        },
        sources_required=["skill"],
    )
    return write_task_plan_bundle(
        plan,
        output_dir=OUT_DIR,
        repo_root=REPO_ROOT,
        base_config=REPO_ROOT / "configs" / "harness.yaml",
    )


def main() -> int:
    bundle = _build_bundle()
    config = yaml.safe_load(bundle.harness_yaml.read_text(encoding="utf-8"))
    config["runtime"]["output_root"] = str((OUT_DIR / "runtime").resolve())
    skill_plan = parse_task_sequence(str(bundle.sequence_yaml))
    skill_registry = SkillRegistry.from_yaml(str(bundle.skills_yaml))
    transition_registry = TransitionRegistry.from_yaml(str(bundle.transitions_yaml))
    orchestrator = HarnessOrchestrator(
        runner=_FakeRunner(),
        skill_registry=skill_registry,
        transition_registry=transition_registry,
        motion_adapter=None,
        config=config,
    )
    match_calls = []

    original_analyze = orchestrator.execution_monitor.analyze
    original_select = orchestrator.matcher.select

    def _patched_select(robot_state, skill_spec, motion, duration=None):
        match_calls.append(
            {
                "skill": getattr(skill_spec, "action_id", None),
                "asset_id": getattr(skill_spec, "asset_id", None),
                "default_start_frame": int(getattr(skill_spec, "default_start_frame", 0) or 0),
            }
        )
        return original_select(robot_state, skill_spec, motion, duration=duration)

    def _patched_analyze(segment, track_result, final_state, transition_metrics=None, entry_diagnostics=None):
        events = original_analyze(
            segment,
            track_result,
            final_state,
            transition_metrics=transition_metrics,
            entry_diagnostics=entry_diagnostics,
        )
        if segment.segment_type == "bridge" and segment.skill_name == "crouch_to_stand_ready":
            events = list(events)
            events.append(
                ExecutionEvent(
                    event_type="foot_contact_mismatch",
                    severity="warning",
                    segment_id=segment.segment_id,
                    metric="foot_contact_mismatch",
                    value=1.0,
                    threshold=0.25,
                    message="synthetic transition mismatch",
                )
            )
        return events

    orchestrator.matcher.select = _patched_select
    orchestrator.execution_monitor.analyze = _patched_analyze
    results = orchestrator.execute(skill_plan)
    ids = [result.segment_id for result in results]
    print("segments:", ids)

    bridge_segments = [result for result in results if result.segment_type == "bridge"]
    assert bridge_segments, ids
    assert any(result.skill_name == "walk_to_double_support_stop" for result in bridge_segments), ids
    assert any(result.skill_name == "kick_recover_to_stand" for result in bridge_segments), ids
    assert not any("walk_forward_to_walk_to_double_support_stop" in segment_id for segment_id in ids), ids
    assert not any("walk_to_double_support_stop_to_crouch_down" in segment_id for segment_id in ids), ids
    print("1. library bridges execute as explicit runtime segments without extra transitions around them")

    recovery_ids = [segment_id for segment_id in ids if segment_id.startswith("recovery_")]
    assert recovery_ids, ids
    assert "kick_leg" in ids[-1] or "dance" in ids[-1]
    assert any(result.segment_id.startswith("skill_") and result.skill_name == "kick_leg" for result in results)
    kick_rematches = [call for call in match_calls if call["skill"] == "kick_leg"]
    assert kick_rematches, match_calls
    assert any(call["default_start_frame"] == 16 for call in kick_rematches), kick_rematches
    print("2. transition mismatch triggers recovery, rematches kick entry, and the next skill still executes")

    runtime_root = Path(config["runtime"]["output_root"]) / skill_plan.task_id
    runtime_events = runtime_root / "runtime_events.jsonl"
    recovery_report = runtime_root / "recovery_report.json"
    execution_log = runtime_root / "execution_log.json"
    transition_diag = runtime_root / "transition_diagnostics.json"
    runtime_replans = runtime_root / "runtime_transition_replans.json"
    assert runtime_events.exists(), runtime_events
    assert recovery_report.exists(), recovery_report
    assert execution_log.exists(), execution_log
    assert transition_diag.exists(), transition_diag
    assert runtime_replans.exists(), runtime_replans
    transition_doc = json.loads(transition_diag.read_text(encoding="utf-8"))
    assert any(item["segment_type"] in {"bridge", "recovery"} for item in transition_doc), transition_doc
    replan_doc = json.loads(runtime_replans.read_text(encoding="utf-8"))
    assert replan_doc and replan_doc[0]["post_recovery_entry_frame"] == 16, replan_doc
    recovery_doc = json.loads(recovery_report.read_text(encoding="utf-8"))
    insertions = [
        item["recovery_insertion"]
        for item in recovery_doc["recovery_events"]
        if "recovery_insertion" in item
    ]
    assert insertions and all(item.get("action_id") and item.get("asset_id") for item in insertions)
    asset_segments = [
        item
        for item in json.loads(execution_log.read_text(encoding="utf-8"))
        if item.get("source_motion_path", "").startswith("skill:sm_")
    ]
    assert asset_segments and all(item.get("action_id") and item.get("asset_id") for item in asset_segments)
    print("3. runtime reports preserve action_id + asset_id across tracking and recovery")

    print("Transition recovery closed-loop validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
