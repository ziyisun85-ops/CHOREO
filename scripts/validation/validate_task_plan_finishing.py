"""Offline checks for the Task Plan LLM finishing work (MuJoCo-free):

  1. hard fail: a missing skill with fallback.on_missing == 'fail' is classified
     as a hard fail (the CLI raises SystemExit(2) on these).
  2. repaired plan persistence: the repaired LLMTaskPlan written to
     repaired_llm_plan.json is JSON-serializable, 1:1 with the records the CLI
     proceeds with, and differs from the original plan when a parent was replaced.
  3. task constraints/action_category survive lowering, while planner fallback
     metadata does not leak into the runtime sequence. Runtime recovery has its
     own validation under the Execution Runtime suite.
"""
import json
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from task_plan.decomposition_repair import repair_decomposition
from execution_runtime.plan_compiler import (
    PlannedSkillSpec,
    PlannedSkillStep,
    StructuredTaskPlan,
    write_task_plan_bundle,
)
from validate_decomposition_repair import FakePlanner, FakeRetriever, _plan, _records, _step


def test_hard_fail_classification():
    from plan_choreo_task import _classify_unresolved

    class R:
        def __init__(self, status):
            self.status = status

    class S:
        def __init__(self, fb):
            self.fallback = fb
            self.canonical_skill = "x"

    records = [R("available"), R("missing"), R("missing")]
    steps = [S({}), S({"on_missing": "fail"}), S({"on_missing": "invoke_motion_source_selector"})]
    still, hard = _classify_unresolved(steps, records, {})
    assert len(still) == 2 and len(hard) == 1
    assert hard[0][1].fallback["on_missing"] == "fail"
    # a dynamically inserted skill clears the hard fail for that index
    _, hard2 = _classify_unresolved(steps, records, {1: {"status": "inserted"}})
    assert hard2 == []
    print("1. hard-fail classification (drives SystemExit(2)) OK")


def test_repaired_plan_persistence():
    planner = FakePlanner({
        "walk and wave": [
            ("walk forward", "walk_forward", "locomotion"),
            ("wave", "diffusion_wave_right_hand", "upper_body_gesture"),
        ],
    })
    retriever = FakeRetriever({"walk_forward", "diffusion_wave_right_hand"})
    plan = _plan(_step("walk and wave", ""))
    original = plan.to_dict()
    new_plan, new_records, report = repair_decomposition(
        plan, _records(retriever, plan), retriever, planner
    )
    dumped = json.dumps(new_plan.to_dict())  # what repaired_llm_plan.json stores
    roundtrip = json.loads(dumped)
    assert len(new_plan.skills) == len(new_records)
    assert [s.canonical_skill for s in new_plan.skills] == [r.canonical_skill for r in new_records]
    assert new_plan.to_dict() != original
    assert roundtrip["skills"][0]["canonical_skill"] == "walk_forward"
    print("2. repaired plan persistence consistent with records OK")


def test_runtime_boundary_in_bundle():
    spec = PlannedSkillSpec(
        skill="walk_forward", library_entry="walk_forward", source_type="skill",
        role="planner_resolved", fps=30.0, description="d",
    )
    step = PlannedSkillStep(
        "walk_forward", "walk", action_category="locomotion",
        constraints={"speed": "slow"},
        fallback={"on_missing": "fail", "on_failure": "recover_to_stand"},
    )
    plan = StructuredTaskPlan(
        task_id="t", original_task="o", normalized_task="n", sequence=[step],
        skill_specs={"walk_forward": spec}, sources_required=["skill"],
        limitations=["planner_outputs_skill_level_sequence_not_qpos"],
    )
    out = Path(tempfile.mkdtemp())
    bundle = write_task_plan_bundle(plan, output_dir=out, repo_root=REPO_ROOT)
    sp = yaml.safe_load(bundle.structured_plan_yaml.read_text(encoding="utf-8"))
    seq_entry = sp["sequence"][0]
    assert "fallback" not in seq_entry
    assert seq_entry["action_category"] == "locomotion"
    assert seq_entry["constraints"]["speed"] == "slow"
    assert "llm_planner_path_is_schema_dry_run_or_mock" not in sp["limitations"]["items"]
    seqy = yaml.safe_load(bundle.sequence_yaml.read_text(encoding="utf-8"))
    assert "fallback" not in seqy["sequence"][0]
    from task_plan.skill_plan import parse_task_sequence
    parsed = parse_task_sequence(str(bundle.sequence_yaml))
    assert parsed.sequence[0].fallback is None
    print("3. task metadata lowered without runtime recovery policy OK")


def main() -> int:
    test_hard_fail_classification()
    test_repaired_plan_persistence()
    test_runtime_boundary_in_bundle()
    print("Task plan finishing validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
