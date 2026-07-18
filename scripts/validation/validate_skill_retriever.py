"""Validate exact, alias, semantic, and missing Skill retrieval."""
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task_plan.planner_interface import LLMSkillStep
from task_plan.skill_retriever import SkillRetriever


def _step(intent, canonical):
    return LLMSkillStep(
        intent=intent,
        canonical_skill=canonical,
        params={},
        constraints={},
        fallback={
            "on_missing": "invoke_motion_source_selector",
            "on_failure": "recover_to_stand",
        },
    )


def main() -> None:
    retriever = SkillRetriever(
        library_root=REPO_ROOT / "assets/actions/skills",
    )
    assert "rl_walk_backward" not in retriever.entries
    assert "rl_stabilize_stand" not in retriever.entries

    exact = retriever.resolve(_step("walk forward", "walk_forward"))
    assert exact.status == "available"
    assert exact.match_stage == "exact"
    assert exact.matched_skill == "walk_forward"

    alias = retriever.resolve(_step("stand ready", "stand_ready"))
    assert alias.status == "available"
    assert alias.match_stage in {"exact", "alias"}
    assert alias.action_id == "stand_ready"
    assert alias.asset_id is None, "Planner retrieval must not select an asset_id"

    semantic = retriever.resolve(_step("perform a dance", "expressive_dance_phrase"))
    assert semantic.status == "available"
    assert semantic.match_stage == "semantic"
    assert semantic.score > 0.0

    missing = retriever.resolve(_step("backflip", "backflip"))
    assert missing.status == "missing"
    assert missing.match_stage == "missing"
    assert missing.matched_skill is None
    assert "missing" in missing.message.lower()
    print("Skill retriever validation passed.")


if __name__ == "__main__":
    main()
