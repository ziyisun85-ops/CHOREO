"""Validate resolution plus transition, monitor, recovery, and Tracker contracts."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from execution_runtime.skill_resolver import SkillResolver
from execution_runtime.orchestrator import _short_path_id
from execution_runtime.trajectory_generation import prepare_skill_source
from task_plan.skill_registry import SkillRegistry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="also run real GMT and online RL checks")
    args = parser.parse_args()
    short_id = _short_path_id("trial", "task/" + "very-long-name-" * 30)
    assert short_id == _short_path_id("trial", "task/" + "very-long-name-" * 30)
    assert len(short_id) == 22 and "/" not in short_id
    registry = SkillRegistry.from_yaml("configs/skills.yaml")
    resolver = SkillResolver()
    static = resolver.resolve_skill(registry, "walk_forward")
    assert static.status == "available"
    assert static.action_id == "walk_forward" and static.asset_id
    alias = resolver.resolve_skill(registry, "kick_recover_to_stand")
    assert alias.status == "available" and alias.asset_id
    rl = resolver.resolve_skill(registry, "rl_walk_forward")
    assert rl.status == "generatable" and rl.source_type == "rl"
    prepared = prepare_skill_source(
        repo_root=Path.cwd(),
        skill_name=static.action_id,
        source_type=static.source_type,
        source_config=static.source_config,
        library_entry=static.asset_id or static.action_id,
        library_root="assets/actions/skills",
        runtime_output_root=None,
        generation_label="validation",
    )
    assert prepared.generation == {"strategy": "identity", "generated": False}
    validators = [
        "validate_transition_planner.py",
        "validate_execution_monitor.py",
        "validate_recovery_strategies.py",
        "validate_transition_recovery_closed_loop.py",
    ]
    if args.real:
        validators += [
            "validate_tracker_adapter_parity.py",
            "validate_runtime_rl_trajectory_generation.py",
            "validate_runtime_rl_missing_assets.py",
        ]
    for validator in validators:
        subprocess.check_call(
            [sys.executable, str(Path("scripts/validation") / validator)],
            cwd=Path.cwd(),
        )
    print("Execution Runtime validation passed")


if __name__ == "__main__":
    main()
