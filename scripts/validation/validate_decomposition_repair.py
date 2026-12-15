"""Validate the Decomposition Repair Loop (MuJoCo-free, stubbed planner+retriever)."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task_plan.decomposition_repair import _norm, repair_decomposition
from task_plan.planner_interface import LLMSkillStep, LLMTaskPlan
from task_plan.skill_retriever import SkillRetrievalRecord

_FALLBACK = {"on_missing": "invoke_motion_source_selector", "on_failure": "recover_to_stand"}


def _step(intent, canonical="", fallback=None, params=None):
    return LLMSkillStep(intent=intent, canonical_skill=canonical, params=params or {},
                        constraints={}, fallback=fallback or dict(_FALLBACK))


def _plan(*steps):
    return LLMTaskPlan(task_text="t", planner_type="real_llm", skills=list(steps))


class FakePlanner:
    def __init__(self, table):
        # _norm(intent) -> list of (intent, canonical, action_category)
        self.table = {_norm(k): v for k, v in table.items()}
        self.calls = []

    def plan_structured(self, task_text):
        self.calls.append(task_text)
        children = self.table.get(_norm(task_text), [])
        steps = [LLMSkillStep(intent=i, canonical_skill=c, params={}, constraints={},
                              fallback=dict(_FALLBACK), action_category=ac)
                 for (i, c, ac) in children]
        return LLMTaskPlan(task_text=task_text, planner_type="real_llm", skills=steps)


class FakeRetriever:
    def __init__(self, available):
        self.available = set(available)

    def resolve(self, step):
        ok = bool(step.canonical_skill) and step.canonical_skill in self.available
        return SkillRetrievalRecord(
            intent=step.intent, canonical_skill=step.canonical_skill,
            matched_skill=step.canonical_skill if ok else None,
            asset_id=None,
            match_stage="exact" if ok else "missing",
            status="available" if ok else "missing",
            score=1.0 if ok else 0.0, message="",
        )


def _records(retriever, plan):
    return [retriever.resolve(s) for s in plan.skills]


def test_basic_replacement():
    planner = FakePlanner({
        "walk forward and wave right hand": [
            ("walk forward", "walk_forward", "locomotion"),
            ("wave right hand", "diffusion_wave_right_hand", "upper_body_gesture"),
        ],
    })
    retriever = FakeRetriever({"walk_forward", "diffusion_wave_right_hand"})
    parent = _step("walk forward and wave right hand", "", fallback={"on_missing": "fail", "on_failure": "recover_to_stand"})
    plan = _plan(parent)
    new_plan, new_records, report = repair_decomposition(plan, _records(retriever, plan), retriever, planner)

    assert [s.canonical_skill for s in new_plan.skills] == ["walk_forward", "diffusion_wave_right_hand"]
    assert all(r.status == "available" for r in new_records)
    assert report[0]["replaced_parent"] is True and report[0]["pass_index"] == 1
    assert len(report[0]["children"]) == 2
    # parent fallback inherited by children
    assert all(s.fallback.get("on_missing") == "fail" for s in new_plan.skills)
    print("1. basic replacement OK")


def test_single_equivalent_child():
    planner = FakePlanner({"box": [("box", "boxing", "upper_body_strike")]})
    retriever = FakeRetriever(set())
    plan = _plan(_step("box", "boxing"))
    new_plan, recs, report = repair_decomposition(plan, _records(retriever, plan), retriever, planner)
    assert len(new_plan.skills) == 1 and new_plan.skills[0].canonical_skill == "boxing"
    assert report[0]["replaced_parent"] is False and report[0]["reason"] == "single_equivalent_child"
    print("2a. single-equivalent child not expanded OK")


def test_repeated_intent_once():
    planner = FakePlanner({"dance around": [("spin", "spin_skill", "x"), ("twirl", "twirl_skill", "y")]})
    retriever = FakeRetriever({"spin_skill", "twirl_skill"})
    plan = _plan(_step("dance around", ""), _step("dance around", ""))
    new_plan, recs, report = repair_decomposition(plan, _records(retriever, plan), retriever, planner)
    # first expands to 2, second stays a single missing parent (global once)
    assert [s.canonical_skill for s in new_plan.skills] == ["spin_skill", "twirl_skill", ""]
    assert sum(1 for e in report if e["replaced_parent"]) == 1
    assert planner.calls == ["dance around"]  # decomposed only once
    print("2b. repeated intent decomposed once OK")


def test_too_many_substeps():
    planner = FakePlanner({"routine": [(f"s{i}", f"skill_{i}", "x") for i in range(6)]})
    retriever = FakeRetriever({f"skill_{i}" for i in range(6)})
    plan = _plan(_step("routine", ""))
    new_plan, recs, report = repair_decomposition(plan, _records(retriever, plan), retriever, planner, max_substeps=5)
    assert len(new_plan.skills) == 1 and report[0]["replaced_parent"] is False
    assert "too_many_substeps" in report[0]["reason"]
    print("2c. over-substeps cutoff OK")


def test_depth_limit():
    table = {
        "deep": [("deeper", "", "x")],
        "deeper": [("deepest", "deepest_skill", "x")],
    }
    retriever = FakeRetriever({"deepest_skill"})
    plan = _plan(_step("deep", ""))

    # max_passes=1: cannot reach the 2nd-level resolvable child -> no replacement
    p1, r1, rep1 = repair_decomposition(plan, _records(retriever, plan), retriever, FakePlanner(table), max_passes=1)
    assert len(p1.skills) == 1 and rep1[0]["replaced_parent"] is False

    # max_passes=2: reaches it -> replaced
    p2, r2, rep2 = repair_decomposition(plan, _records(retriever, plan), retriever, FakePlanner(table), max_passes=2)
    assert [s.canonical_skill for s in p2.skills] == ["deepest_skill"]
    assert any(r.status == "available" for r in r2)
    print("2d. depth limit (max_passes) OK")


def test_hard_fail_preserved():
    planner = FakePlanner({"impossible": [("part_a", "no_such_a", "x"), ("part_b", "no_such_b", "y")]})
    retriever = FakeRetriever(set())
    parent = _step("impossible", "", fallback={"on_missing": "fail", "on_failure": "recover_to_stand"})
    plan = _plan(parent)
    new_plan, recs, report = repair_decomposition(plan, _records(retriever, plan), retriever, planner)
    assert len(new_plan.skills) == 1 and recs[0].status == "missing"
    assert new_plan.skills[0].fallback.get("on_missing") == "fail"
    parent_entry = next(e for e in report if e["parent_intent"] == "impossible")
    assert parent_entry["replaced_parent"] is False and parent_entry["reason"] == "no_child_retrievable"
    print("2e. unresolved + on_missing=fail preserved (hard fail upstream) OK")


def main() -> int:
    test_basic_replacement()
    test_single_equivalent_child()
    test_repeated_intent_once()
    test_too_many_substeps()
    test_depth_limit()
    test_hard_fail_preserved()
    print("Decomposition repair validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
