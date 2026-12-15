"""Validate an unreachable formal transition rejects without legacy bridge recovery."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.orchestrator import HarnessOrchestrator, _short_path_id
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


OUT_DIR = Path(tempfile.gettempdir()) / "humaskill_transition_recovery_closed_loop"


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
    results = orchestrator.execute(skill_plan)
    ids = [result.segment_id for result in results]
    print("segments:", ids)

    rejection = results[-1]
    assert rejection.failed_reason == "transition_rejected", rejection
    assert rejection.transition_plan["decision"] == "reject", rejection.transition_plan
    assert not any(result.segment_type == "bridge" for result in results), ids
    assert not any(segment_id.startswith("recovery_") for segment_id in ids), ids
    assert "stable_stand_bridge" not in rejection.transition_plan["diagnostics"].get(
        "selected_action_ids", []
    )
    print("1. unreachable boundary rejects without fixed bridge or stand recovery")

    runtime_root = Path(config["runtime"]["output_root"]) / _short_path_id(
        "trial", skill_plan.task_id
    )
    execution_log = runtime_root / "execution_log.json"
    transition_diag = runtime_root / "transition_diagnostics.json"
    assert execution_log.exists(), execution_log
    assert transition_diag.exists(), transition_diag
    transition_doc = json.loads(transition_diag.read_text(encoding="utf-8"))
    assert transition_doc[-1]["mode"] == "reject", transition_doc
    assert transition_doc[-1]["failed_thresholds"], transition_doc
    print("2. rejection diagnostics record selected candidates and failed thresholds")

    shutil.rmtree(OUT_DIR)
    print("Transition recovery closed-loop validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
