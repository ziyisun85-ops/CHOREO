"""N8 validation: recovery re-entry limits and log-only default.

Part A (loop prevention): synthetic falls on every remaining skill segment.
The per-sequence budget (2) allows exactly two recovery insertions; the third
fall must stop the run with the budget gate failed.

Part B (default log-only): with `executable: false` (the config default), the
same synthetic fall inserts nothing and the run stops at the failed segment
exactly as before N8.
"""
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task_plan.skill_plan import parse_task_sequence

import validate_recovery_insertion as base

OUTPUT_ROOT = REPO_ROOT / "outputs" / "recovery_validation" / "reentry"
TASK_YAML = REPO_ROOT / "configs" / "sequences" / "demo_walk_kick_crouch_stand.yaml"


def main() -> int:
    base.OUTPUT_ROOT = OUTPUT_ROOT
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    skill_plan = parse_task_sequence(str(TASK_YAML))

    # ---- Part A: loop prevention ------------------------------------------
    # track calls: 1 stab, 2 walk, 3 bridge body, 4 bridge post, 5 kick (fall),
    # 6 recovery#1, 7 crouch (fall), 8 recovery#2, 9 stand_up (fall -> budget
    # exhausted, run stops).
    orchestrator = base.build_orchestrator(executable_recovery=True)
    base.patch_synthetic_falls(orchestrator, {5, 7, 9})
    results = orchestrator.execute(skill_plan)
    ids = [r.segment_id for r in results]
    print("part A segments:", ids)

    recovery_ids = [i for i in ids if i.startswith("recovery_")]
    assert recovery_ids == [
        "recovery_001_rl_stabilize_stand",
        "recovery_002_rl_stabilize_stand",
    ], recovery_ids
    assert all(results[ids.index(i)].success for i in recovery_ids)
    assert ids[-1] == "skill_004_stand_up"
    assert results[-1].success is False

    events = json.loads(
        (OUTPUT_ROOT / skill_plan.task_id / "recovery_events.json").read_text(encoding="utf-8")
    )
    stand_decisions = [
        b["recovery_decisions"][0]
        for b in events
        if "recovery_decisions" in b and b["segment_id"] == "skill_004_stand_up"
    ]
    assert stand_decisions, "third fall must still produce a logged decision"
    third = stand_decisions[0]
    assert third["execute"] is False
    assert third["gates"]["attempt_budget"]["passed"] is False
    assert third["gates"]["attempt_budget"]["checks"]["per_sequence"]["passed"] is False
    print("part A OK: two recoveries executed, third blocked by per-sequence budget")

    # re-entry detail: each recovery is followed directly by the re-matched
    # next skill, never by a transition out of the recovery skill
    for recovery_id in recovery_ids:
        following = ids[ids.index(recovery_id) + 1]
        assert following.startswith("skill_"), (recovery_id, following)
    assert not any("rl_stabilize_stand_to_" in i for i in ids)
    print("part A OK: re-matched skills follow recoveries directly")

    # ---- Part B: default log-only mode ------------------------------------
    shutil.rmtree(OUTPUT_ROOT)
    orchestrator = base.build_orchestrator(executable_recovery=False)
    base.patch_synthetic_falls(orchestrator, {5})
    results = orchestrator.execute(skill_plan)
    ids = [r.segment_id for r in results]
    print("part B segments:", ids)
    assert not any(i.startswith("recovery_") for i in ids)
    assert ids[-1] == "skill_002_kick_leg"
    assert results[-1].success is False
    kick_result = json.loads(
        (OUTPUT_ROOT / skill_plan.task_id / "skill_002_kick_leg" / "result.json")
        .read_text(encoding="utf-8")
    )
    recommendations = kick_result["recovery"]["recommendations"]
    assert recommendations and all(r["execute"] is False for r in recommendations)
    print("part B OK: log-only default inserts nothing and stops on failure")

    print("Recovery re-entry validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
