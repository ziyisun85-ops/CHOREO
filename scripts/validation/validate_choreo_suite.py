"""Run the architecture validation groups plus the existing runtime checks."""
from __future__ import annotations

import argparse
from pathlib import Path

from _validation_group import run_group


REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="include real GMT checkpoint/MuJoCo execution")
    args = parser.parse_args()
    commands = [
        ["scripts/validation/validate_task_plan_agent.py"],
        ["scripts/validation/validate_source_adapter_agent.py"],
        ["scripts/validation/validate_digital_assets.py", *(["--real"] if args.real else [])],
        ["scripts/validation/validate_execution_monitor.py"],
        ["scripts/validation/validate_transition_planner.py"],
        ["scripts/validation/validate_transition_semantic_chain.py"],
        ["scripts/validation/validate_temporal_contract.py"],
        ["scripts/validation/validate_recovery_trigger_events.py"],
        ["scripts/validation/validate_executable_recovery_design.py"],
        ["scripts/validation/validate_transition_recovery_closed_loop.py"],
        ["scripts/validation/validate_recovery_strategies.py"],
    ]
    if args.real:
        commands.append(["scripts/run_harness_sequence.py"])
    run_group(
        REPO_ROOT,
        commands,
        [REPO_ROOT / "configs", REPO_ROOT / "assets/actions/skills"],
    )
    print("CHOREO architecture validation suite passed.")


if __name__ == "__main__":
    main()
