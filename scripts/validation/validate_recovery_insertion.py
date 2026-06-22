"""N8 validation: recovery insertion in a controlled risk scenario.

Runs the real demo sequence in-process (SkillMotion path, executable recovery
enabled) and injects a synthetic fall on the kick segment by patching the
orchestrator's `_track_segment` for exactly that call: the runner does not
execute the kick, so the live MuJoCo state stays the real (standing) state
from the previous segment, the monitor emits fall_detected, and the gated
recovery SkillMotion executes for real before the remaining sequence resumes.

Checks: one safe recovery segment is inserted and succeeds, the next skill is
re-matched directly from the post-recovery state (no configured transition),
the remaining sequence completes, and the recovery event log records trigger,
decision gates, inserted segment, and resume result.
"""
import json
import shutil
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from low_level_execution.gmt_tracking_runner import GMTTrackingRunner, RunnerTrackResult
from middle_architecture.gmt_motion_adapter import GmtMotionAdapter
from middle_architecture.harness_orchestrator import HarnessOrchestrator
from middle_architecture.transition_registry import TransitionRegistry
from task_plan.skill_plan import parse_task_sequence
from task_plan.skill_registry import SkillRegistry

OUTPUT_ROOT = REPO_ROOT / "outputs" / "recovery_validation" / "insertion"
FAIL_TRACK_CALL = 5  # 1 stabilization, 2 walk, 3 bridge body, 4 bridge post, 5 kick


def build_orchestrator(executable_recovery: bool):
    config = yaml.safe_load((REPO_ROOT / "configs" / "harness.yaml").read_text(encoding="utf-8"))
    config["runtime"]["output_root"] = str(OUTPUT_ROOT)
    config.setdefault("skillmotion", {})["enabled"] = True
    recovery = config["execution_monitor"]["recovery"]
    recovery["executable"] = bool(executable_recovery)

    runner = GMTTrackingRunner(
        gmt_root=config["gmt"]["root"],
        robot=config["gmt"].get("robot", "g1"),
        device=config["gmt"].get("device", "auto"),
        model_path=config["gmt"].get("model_path"),
        policy_path=config["gmt"].get("policy_path"),
        fall_config=config.get("fall_detection"),
    )
    orchestrator = HarnessOrchestrator(
        runner=runner,
        skill_registry=SkillRegistry.from_yaml(str(REPO_ROOT / "configs" / "skills.yaml")),
        transition_registry=TransitionRegistry.from_yaml(
            str(REPO_ROOT / "configs" / "transitions.yaml")
        ),
        motion_adapter=GmtMotionAdapter(config["motion_assets"]["root"]),
        config=config,
    )
    return orchestrator


def patch_synthetic_falls(orchestrator, fail_calls):
    original = orchestrator._track_segment
    counter = {"calls": 0}

    def wrapper(reference_frames, future_reference_frames, kwargs):
        counter["calls"] += 1
        if counter["calls"] in fail_calls:
            return RunnerTrackResult(success=False, num_frames=1, failed_reason="fell")
        return original(reference_frames, future_reference_frames, kwargs)

    orchestrator._track_segment = wrapper
    return counter


def main() -> int:
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    skill_plan = parse_task_sequence(
        str(REPO_ROOT / "configs" / "sequences" / "demo_walk_kick_crouch_stand.yaml")
    )
    orchestrator = build_orchestrator(executable_recovery=True)
    patch_synthetic_falls(orchestrator, {FAIL_TRACK_CALL})
    results = orchestrator.execute(skill_plan)

    ids = [r.segment_id for r in results]
    print("segments:", ids)
    assert "skill_002_kick_leg" in ids
    kick_idx = ids.index("skill_002_kick_leg")
    kick = results[kick_idx]
    assert kick.success is False and kick.failed_reason == "fell"

    # one safe recovery segment inserted right after the failed segment
    recovery_ids = [i for i in ids if i.startswith("recovery_")]
    assert recovery_ids == ["recovery_001_rl_stabilize_stand"], recovery_ids
    recovery = results[kick_idx + 1]
    assert recovery.segment_id == "recovery_001_rl_stabilize_stand"
    assert recovery.segment_type == "recovery"
    assert recovery.success is True, recovery.failed_reason
    print("recovery segment inserted and executed OK")

    # remaining sequence resumed and completed; next skill re-matched directly
    # from the post-recovery state (no transition into crouch_down)
    tail = ids[kick_idx + 2:]
    assert tail[0] == "skill_003_crouch_down", tail
    assert not any("rl_stabilize_stand_to_crouch_down" in i for i in ids)
    assert all(results[ids.index(i)].success for i in tail), tail
    assert "skill_004_stand_up" in tail
    crouch_result = json.loads(
        (OUTPUT_ROOT / skill_plan.task_id / "skill_003_crouch_down" / "result.json")
        .read_text(encoding="utf-8")
    )
    assert isinstance(crouch_result["start_frame"], int)
    print(f"resume OK (crouch re-matched at frame {crouch_result['start_frame']}, "
          f"tail segments: {tail})")

    # recovery event log: trigger, decision gates, inserted segment, resume
    events = json.loads(
        (OUTPUT_ROOT / skill_plan.task_id / "recovery_events.json").read_text(encoding="utf-8")
    )
    decision_blocks = [b for b in events if "recovery_decisions" in b]
    insertion_blocks = [b for b in events if "recovery_insertion" in b]
    assert decision_blocks and insertion_blocks
    decision = decision_blocks[0]["recovery_decisions"][0]
    assert decision["execute"] is True
    assert decision["skill"] == "rl_stabilize_stand"
    assert all(g["passed"] for g in decision["gates"].values())
    insertion = insertion_blocks[0]["recovery_insertion"]
    assert insertion["trigger_segment"] == "skill_002_kick_leg"
    assert insertion["inserted_segment"] == "recovery_001_rl_stabilize_stand"
    assert insertion["resume"]["recovery_success"] is True
    assert insertion["resume"]["rematch_next_skill"] is True
    print("recovery event log OK (trigger, gates, inserted segment, resume)")

    # the failed segment stays failed in the run summary (recovery is not a
    # success-laundering mechanism)
    run_summary = json.loads(
        (OUTPUT_ROOT / skill_plan.task_id / "run_summary.json").read_text(encoding="utf-8")
    )
    assert "skill_002_kick_leg" in run_summary["failed_segments"]
    print("run summary keeps the failed segment marked failed OK")

    print("Recovery insertion validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
