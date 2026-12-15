"""Run the four architecture validators without duplicating their checks."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    official_scripts = {
        "benchmark_amass_source_adapter.py",
        "benchmark_source_adapter_requests.py",
        "benchmark_tracker_runtime.py",
        "convert_qpos_clips_to_skill.py",
        "expand_motion_library.py",
        "inventory_assets.py",
        "onboard_diffusion_model.py",
        "onboard_motion_assets.py",
        "plan_choreo_task.py",
        "report_motion_library_expansion.py",
        "reprocess_source_adapter_resources.py",
        "rollout_rl_policy_to_skill.py",
        "run_experiments.py",
        "run_harness_sequence.py",
        "validate_project.py",
        "view_skill.py",
    }
    actual_scripts = {path.name for path in (ROOT / "scripts").glob("*.py")}
    assert actual_scripts == official_scripts, (
        f"public script layout drift: expected {sorted(official_scripts)}, "
        f"got {sorted(actual_scripts)}"
    )
    assert (ROOT / "scripts" / "tools" / "README.md").exists()
    assert (ROOT / "archive" / "legacy_code_2026_07_18" / "README.md").exists()
    commands = [
        ["-m", "task_plan.validation.validate"],
        ["-m", "source_adapter.validation.validate"],
        ["-m", "execution_runtime.validation.validate", *(["--real"] if args.real else [])],
        ["-m", "assets.validation.validate", *(["--real"] if args.real else [])],
    ]
    for command in commands:
        subprocess.check_call([sys.executable, *command], cwd=ROOT)
    print("HumaSkill architecture validation passed")


if __name__ == "__main__":
    main()
