"""Validate semantic transition compilation and explicit temporal ranges."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.plan_compiler import (
    PlannedSkillSpec,
    PlannedSkillStep,
    StructuredTaskPlan,
    write_task_plan_bundle,
)
from task_plan.skill_registry import SkillRegistry


OUT_DIR = REPO_ROOT / "outputs" / "validation" / "transition_semantic_chain"


def _spec(skill: str) -> PlannedSkillSpec:
    raw = SkillRegistry.from_yaml(str(REPO_ROOT / "configs" / "skills.yaml")).get(skill)
    return PlannedSkillSpec(
        skill=skill,
        library_entry=raw.library_entry,
        source_type=raw.source_type,
        role="planner_resolved",
        fps=float(raw.fps),
        description=raw.description,
        matching_mode=raw.matching_mode,
        default_start_frame=int(raw.default_start_frame),
        default_end_frame=raw.default_end_frame,
        library_root=raw.library_root,
        generated=False,
    )


def main() -> int:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    plan = StructuredTaskPlan(
        task_id="semantic_transition_chain",
        original_task="walk forward for five seconds, crouch, kick, then dance",
        normalized_task="walk forward crouch kick dance",
        sequence=[
            PlannedSkillStep("walk_forward", "walk forward", duration=5.0, action_category="locomotion"),
            PlannedSkillStep("crouch_down", "crouch down", action_category="locomotion"),
            PlannedSkillStep("kick_leg", "kick leg", action_category="high_dynamics_contact"),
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

    bundle = write_task_plan_bundle(
        plan,
        output_dir=OUT_DIR,
        repo_root=REPO_ROOT,
        base_config=REPO_ROOT / "configs" / "harness.yaml",
    )
    sequence_doc = yaml.safe_load(bundle.sequence_yaml.read_text(encoding="utf-8"))
    transitions_doc = yaml.safe_load(bundle.transitions_yaml.read_text(encoding="utf-8"))

    executable_segments = sequence_doc["sequence"]
    walk = executable_segments[0]
    assert walk["kind"] == "skill", walk
    assert walk["start_frame"] == 0, walk
    assert walk["end_frame_exclusive"] == 150, walk
    assert walk["duration_seconds"] == 5.0, walk
    assert walk["playback_mode"] == "finite", walk
    print("1. walk_forward duration compiled to explicit 150-frame reference range")

    transitions = transitions_doc["transitions"]
    assert len(transitions) == 3, transitions
    required = {
        "source_skill",
        "selected_exit_frame",
        "target_skill",
        "selected_entry_frame",
        "source_contact",
        "target_contact",
        "pose_error",
        "velocity_error",
        "root_height_error",
        "yaw_error",
        "raw_yaw_error",
        "foot_slip_speed_mps",
        "route",
        "preflight",
        "rejection_reason",
    }
    for item in transitions:
        missing = sorted(required - set(item))
        assert not missing, (item["source_skill"], item["target_skill"], missing)
    print("2. transitions.yaml carries route, frame picks, and diagnostics")

    by_pair = {(item["source_skill"], item["target_skill"]): item for item in transitions}
    walk_crouch = by_pair[("walk_forward", "crouch_down")]
    assert walk_crouch["route"]["kind"] == "library_bridge", walk_crouch
    assert walk_crouch["route"]["bridge_skill"] == "walk_to_double_support_stop", walk_crouch

    crouch_kick = by_pair[("crouch_down", "kick_leg")]
    assert crouch_kick["route"]["kind"] == "library_bridge", crouch_kick
    assert crouch_kick["route"]["bridge_skill"] == "crouch_to_stand_ready", crouch_kick

    kick_dance = by_pair[("kick_leg", "dance")]
    assert kick_dance["route"]["kind"] == "library_bridge", kick_dance
    assert kick_dance["route"]["bridge_skill"] == "kick_recover_to_stand", kick_dance
    assert all(item["preflight"]["accepted"] for item in transitions), transitions
    print("3. semantic route selection now picks three bridge routes with accepted preflight gates")

    bridge_skills = {
        item["route"].get("bridge_skill")
        for item in transitions
        if item["route"]["kind"] == "library_bridge"
    }
    bridge_segments = [
        item for item in executable_segments if item.get("kind") == "bridge"
    ]
    assert bridge_segments, executable_segments
    assert bridge_skills <= {item["skill"] for item in bridge_segments}, bridge_segments
    assert {"walk_to_double_support_stop", "crouch_to_stand_ready", "kick_recover_to_stand"} <= {
        item["skill"] for item in bridge_segments
    }, bridge_segments
    print("4. bridge routes materialize explicit bridge segments in sequence.yaml")

    for item in executable_segments:
        if item.get("status", "ready") not in {"ready", "generated"}:
            continue
        active_frames = int(item["end_frame_exclusive"]) - int(item["start_frame"])
        assert active_frames >= 2, item
    print("5. every executable compiled segment keeps at least two active reference frames")

    invalid_plan = StructuredTaskPlan(
        task_id="semantic_transition_invalid_single_frame",
        original_task="take a vanishingly short walk",
        normalized_task="very short walk",
        sequence=[
            PlannedSkillStep("walk_forward", "walk forward", duration=1.0 / 120.0, action_category="locomotion"),
        ],
        skill_specs={
            "walk_forward": _spec("walk_forward"),
        },
        sources_required=["skill"],
    )
    invalid_dir = OUT_DIR / "invalid_single_frame"
    invalid_bundle = write_task_plan_bundle(
        invalid_plan,
        output_dir=invalid_dir,
        repo_root=REPO_ROOT,
        base_config=REPO_ROOT / "configs" / "harness.yaml",
    )
    invalid_sequence = yaml.safe_load(invalid_bundle.sequence_yaml.read_text(encoding="utf-8"))
    invalid_pruned = yaml.safe_load(invalid_bundle.pruned_segments_json.read_text(encoding="utf-8"))
    invalid_item = invalid_sequence["sequence"][0]
    assert invalid_item["status"] == "pruned_non_executable", invalid_item
    assert invalid_item["prune_reason"] == "insufficient_reference_frames", invalid_item
    assert invalid_pruned["count"] == 1, invalid_pruned
    assert invalid_pruned["items"][0]["prune_reason"] == "insufficient_reference_frames", invalid_pruned
    print("6. invalid single-frame compiled clips are pruned with explicit diagnostics")

    print("Transition semantic-chain validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
