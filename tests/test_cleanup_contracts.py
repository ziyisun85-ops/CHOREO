from execution_runtime.orchestrator import _short_path_id
from execution_runtime.plan_compiler import PlannedSkillSpec as LegacyPlannedSkillSpec
from execution_runtime.plan_types import PlannedSkillSpec


def test_cleanup_contracts() -> None:
    assert LegacyPlannedSkillSpec is PlannedSkillSpec
    task_id = "task/" + "long-action-name-" * 30
    token = _short_path_id("trial", task_id)
    assert token == _short_path_id("trial", task_id)
    assert len(token) == 22
    assert "/" not in token and "\\" not in token
