"""Validate temporal contracts at compile time without running MuJoCo."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.plan_compiler import (  # noqa: E402
    PlannedSkillSpec,
    PlannedSkillStep,
    StructuredTaskPlan,
    write_task_plan_bundle,
)
from task_plan.skill_registry import SkillRegistry


OUT_DIR = REPO_ROOT / "outputs" / "validation" / "temporal_contract"
STRICT_OUT_DIR = REPO_ROOT / "outputs" / "validation" / "temporal_contract_strict_budget"


def _spec(skill: str) -> PlannedSkillSpec:
    raw = SkillRegistry.from_yaml(str(REPO_ROOT / "configs" / "skills.yaml")).get(skill)
    return PlannedSkillSpec(
        skill=skill,
        library_entry=str(raw.library_entry or skill),
        source_type=("rl_rollout" if raw.source_type == "rl" else raw.source_type),
        role="planner_resolved",
        fps=float(raw.fps),
        description=str(raw.description),
        matching_mode=raw.matching_mode,
        default_start_frame=int(raw.default_start_frame),
        default_end_frame=raw.default_end_frame,
        library_root=raw.library_root,
        generated=False,
        entry_contract=dict(raw.entry_contract or {}),
        exit_contract=dict(raw.exit_contract or {}),
    )


def _bundle(
    output_dir: Path,
    *,
    intent: str = "walk forward for five seconds",
    budget: float = 0.8,
    explicit_contract: bool = True,
):
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = StructuredTaskPlan(
        task_id=output_dir.name,
        original_task=f"{intent}, then crouch down",
        normalized_task=f"{intent} then crouch down",
        sequence=[
            PlannedSkillStep(
                "walk_forward",
                intent,
                duration=5.0,
                action_category="locomotion",
                temporal_contract=(
                    {
                        "duration_type": "target",
                        "target_s": 5.0,
                        "tolerance_s": 0.3,
                        "transition_budget_s": budget,
                        "duration_scope": "active_skill",
                        "allow_runtime_slack": True,
                    }
                    if explicit_contract
                    else {
                        "transition_budget_s": budget,
                    }
                ),
            ),
            PlannedSkillStep(
                "crouch_down",
                "crouch down",
                action_category="locomotion",
            ),
        ],
        skill_specs={
            "walk_forward": _spec("walk_forward"),
            "crouch_down": _spec("crouch_down"),
            "walk_to_double_support_stop": _spec("walk_to_double_support_stop"),
            "crouch_to_stand_ready": _spec("crouch_to_stand_ready"),
            "kick_recover_to_stand": _spec("kick_recover_to_stand"),
            "stable_stand_bridge": _spec("stable_stand_bridge"),
            "rl_stabilize_stand": _spec("rl_stabilize_stand"),
        },
        sources_required=["skill"],
    )
    return write_task_plan_bundle(
        plan,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
        base_config=REPO_ROOT / "configs" / "harness.yaml",
    )


def main() -> int:
    bundle = _bundle(OUT_DIR)
    sequence_doc = yaml.safe_load(bundle.sequence_yaml.read_text(encoding="utf-8"))
    transitions_doc = yaml.safe_load(bundle.transitions_yaml.read_text(encoding="utf-8"))

    walk = sequence_doc["sequence"][0]
    crouch = sequence_doc["sequence"][1]
    walk_contract = walk["temporal_contract"]
    assert walk["skill"] == "walk_forward", walk
    assert walk["end_frame_exclusive"] == 150, walk
    assert walk["duration_seconds"] == 5.0, walk
    assert walk_contract == {
        "duration_type": "target",
        "target_s": 5.0,
        "tolerance_s": 0.3,
        "transition_budget_s": 0.8,
        "duration_scope": "active_skill",
        "allow_runtime_slack": True,
    }, walk_contract
    print("1. walk_forward keeps the 150-frame active range and carries temporal_contract")

    assert crouch["skill"] == "crouch_down", crouch
    assert "temporal_contract" not in crouch, crouch
    assert walk["duration_seconds"] == 5.0, walk
    print("2. requested active duration remains separate from runtime transition duration")

    transition = transitions_doc["transitions"][0]
    route = transition["route"]
    assert route["kind"] == "runtime_boundary_search", transition
    assert transition["bridge_skill"] is None, transition
    assert "temporal_budget" not in route, route
    assert walk_contract["transition_budget_s"] == 0.8
    print("3. transitions defer route choice while the active Skill retains its transition budget")

    exact_bundle = _bundle(
        OUT_DIR / "exact_phrase",
        intent="exactly walk forward for five seconds",
        explicit_contract=False,
    )
    exact_doc = yaml.safe_load(exact_bundle.sequence_yaml.read_text(encoding="utf-8"))
    assert exact_doc["sequence"][0]["temporal_contract"]["tolerance_s"] == 0.1, exact_doc["sequence"][0]

    approx_bundle = _bundle(
        OUT_DIR / "approx_phrase",
        intent="walk forward for about five seconds",
        explicit_contract=False,
    )
    approx_doc = yaml.safe_load(approx_bundle.sequence_yaml.read_text(encoding="utf-8"))
    assert approx_doc["sequence"][0]["temporal_contract"]["tolerance_s"] == 0.6, approx_doc["sequence"][0]
    print("4. exact/about wording widens or tightens temporal tolerance as expected")

    strict_bundle = _bundle(STRICT_OUT_DIR, budget=0.05)
    strict_sequence = yaml.safe_load(strict_bundle.sequence_yaml.read_text(encoding="utf-8"))
    strict_transitions = yaml.safe_load(strict_bundle.transitions_yaml.read_text(encoding="utf-8"))
    strict_contract = strict_sequence["sequence"][0]["temporal_contract"]
    strict_route = strict_transitions["transitions"][0]["route"]
    assert strict_contract["transition_budget_s"] == 0.05, strict_contract
    assert strict_route["kind"] == "runtime_boundary_search", strict_route
    assert "temporal_budget" not in strict_route, strict_route
    print("5. strict transition budgets remain explicit for the runtime boundary planner")

    print("Temporal contract compile-time validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
