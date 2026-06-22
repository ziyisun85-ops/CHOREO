"""Run CHOREO SkillMotion-only validation commands."""
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


COMMANDS = [
    ["scripts/validation/validate_skillmotion_schema.py"],
    [
        "scripts/convert_qpos_clips_to_skillmotion.py",
        "--skills",
        "configs/sources/qpos_clip_import.yaml",
        "--output",
        "skillmotion_library",
    ],
    ["scripts/validation/validate_qpos_clip_adapter.py"],
    ["scripts/validation/validate_motion_resolver.py"],
    ["scripts/validation/validate_llm_plan_schema.py"],
    ["scripts/validation/validate_real_llm_planner_live_interface.py"],
    ["scripts/validation/validate_llm_only_task_plan_cleanup.py"],
    ["scripts/validation/validate_skill_retriever.py"],
    ["scripts/validation/validate_missing_skill_request.py"],
    ["scripts/validation/validate_source_selector.py"],
    ["scripts/validation/validate_candidate_store.py"],
    ["scripts/validation/validate_candidate_generator_dryrun.py"],
    ["scripts/validation/validate_validation_gate.py"],
    ["scripts/validation/validate_autoregister.py"],
    ["scripts/validation/validate_load_approved_only.py"],
    ["scripts/validation/validate_project_cleanup_scope.py"],
    [
        "scripts/convert_qpos_clips_to_skillmotion.py",
        "--skills",
        "configs/sources/qpos_clip_import.yaml",
        "--output",
        "skillmotion_library",
    ],
    ["scripts/validation/validate_skillmotion_features.py"],
    ["scripts/validation/validate_tracker_adapter_parity.py"],
    ["scripts/validation/validate_execution_monitor.py"],
    ["scripts/run_harness_sequence.py"],
]


for command in COMMANDS:
    full = [sys.executable] + [str(REPO_ROOT / command[0])] + command[1:]
    print("\n$ " + " ".join(command))
    subprocess.check_call(full, cwd=str(REPO_ROOT))

print("\nCHOREO SkillMotion-only validation suite passed.")
