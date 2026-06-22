"""Validate that task planning is LLM-only at the top level.

This guard keeps fixed rule-based task planning out of ``task_plan`` and verifies
that a fake live LLM response still lowers into the second-layer YAML bundle.
"""
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task_plan.llm_planner.plan_schema import validate_llm_plan
from task_plan.llm_planner.real_llm_planner import RealLLMPlanner
from scripts.plan_choreo_task import (
    _lower_resolved_plan,
    _validate_required_skillmotions,
)
from task_plan.llm_planner.skill_retriever import SkillRetriever
from task_plan.llm_planner.task_plan_bundle import write_task_plan_bundle


class _TextBlock:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.content = [_TextBlock(text)]


class _FakeMessages:
    def create(self, **kwargs):
        return _FakeResponse(
            """
            {
              "schema_version": 1,
              "task_text": "walk forward and wave right hand",
              "planner_type": "real_llm",
              "skills": [
                {
                  "intent": "walk forward",
                  "canonical_skill": "walk_forward",
                  "params": {"distance": "short"},
                  "constraints": {
                    "start_state": "stand_ready",
                    "end_state": "stand_ready_or_moving"
                  },
                  "fallback": {
                    "on_missing": "invoke_motion_source_selector",
                    "on_failure": "recover_to_stand"
                  }
                },
                {
                  "intent": "wave right hand",
                  "canonical_skill": "diffusion_mdm_wave_right_hand",
                  "params": {"side": "right"},
                  "constraints": {
                    "start_state": "stand_ready",
                    "end_state": "stand_ready"
                  },
                  "fallback": {
                    "on_missing": "invoke_motion_source_selector",
                    "on_failure": "recover_to_stand"
                  }
                }
              ],
              "warnings": []
            }
            """
        )


class _FakeClient:
    def __init__(self) -> None:
        self.messages = _FakeMessages()


def main() -> None:
    assert not (REPO_ROOT / "task_plan" / "rule_based_task_planner.py").exists()
    assert not (REPO_ROOT / "task_plan" / "llm_planner" / "mock_llm_planner.py").exists()

    help_output = subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "scripts" / "plan_choreo_task.py"), "--help"],
        cwd=str(REPO_ROOT),
        text=True,
    )
    for forbidden in ["--task", "rule_based", "mock_llm"]:
        assert forbidden not in help_output, help_output
    assert "--text" in help_output
    assert "--llm-live" in help_output
    old_task = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "plan_choreo_task.py"),
            "--task",
            "walk_and_wave",
        ],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
    )
    assert old_task.returncode != 0, old_task.stdout
    assert "unrecognized arguments" in old_task.stderr, old_task.stderr

    rule_plan = {
        "schema_version": 1,
        "task_text": "walk_and_wave",
        "planner_type": "rule_based",
        "skills": [
            {
                "intent": "walk_forward",
                "canonical_skill": "walk_forward",
                "params": {},
                "constraints": {},
                "fallback": {
                    "on_missing": "fail",
                    "on_failure": "recover_to_stand",
                },
            }
        ],
        "warnings": [],
    }
    errors = validate_llm_plan(rule_plan)
    assert any("planner_type" in error for error in errors), errors

    planner = RealLLMPlanner(
        model="test-model",
        api_key="test-key",
        dry_run=False,
        client=_FakeClient(),
        repo_root=REPO_ROOT,
    )
    llm_plan = planner.plan_structured("walk forward and wave right hand")
    retriever = SkillRetriever(
        planner_skills_config=REPO_ROOT / "configs" / "final_planner_skills.yaml",
        library_root=REPO_ROOT / "skillmotion_library",
    )
    records = [retriever.resolve(step) for step in llm_plan.skills]
    assert all(record.status == "available" for record in records), records
    resolved_plan = _lower_resolved_plan(
        llm_plan.task_text,
        llm_plan,
        retriever,
        records,
    )
    output_dir = REPO_ROOT / "outputs" / "llm_plans" / "_validation_llm_only"
    bundle = write_task_plan_bundle(
        resolved_plan,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
        python_executable=sys.executable,
        planner_name="real_llm",
        planner_kind="real_llm",
        external_llm_api=True,
    )
    _validate_required_skillmotions(bundle)
    assert bundle.sequence_yaml.exists()
    assert bundle.skills_yaml.exists()
    assert bundle.transitions_yaml.exists()
    assert bundle.harness_yaml.exists()
    print("LLM-only task plan cleanup validation passed.")


if __name__ == "__main__":
    main()
