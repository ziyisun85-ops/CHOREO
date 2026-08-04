"""Run one 8-action sequence with each available tracker and record results.

For each tracker, runs the same sequence with the same initial state and
reference trajectory. GMT produces video directly; external trackers save
per-frame trajectories (via the worker's trajectory_output_path) which are
later rendered offscreen.

Usage:
  python scripts/demo/run_tracker_matrix.py
  python scripts/demo/run_tracker_matrix.py --trackers gmt_g1 twist2_g1
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_CONFIG = Path("demo/app_config.yaml")
OUTPUT_ROOT = Path("outputs/tracker_matrix")

# Walk Forward, Horse Squat, Turn Right, Wave, Turn Left, Kick, Bow, Stand
ACTION_SEQUENCE = [
    "stable_stand_bridge",
    "rl_horse_squat",
    "rl_turn_right_45",
    "raise_right_hand_fast",
    "turn_left_crouched",
    "kick_leg",
    "d7_-_walk_to_bow_stageii",
    "stand_idle",
]
ACTION_LABELS = [
    "Walk Forward", "Horse Squat", "Turn Right", "Wave",
    "Turn Left", "Kick", "Bow", "Stand",
]
INSTRUCTION = (
    "Walk forward, perform a horse squat, turn to the right, wave your hand, "
    "turn to the left, perform a kick, bow, and then return to a standing pose."
)

ALL_TRACKERS = ["gmt_g1", "twist2_g1", "sonic_g1", "hact_g1", "opentrack_g1", "holomotion_g1"]
TRACKER_DISPLAY = {
    "gmt_g1": "GMT",
    "twist2_g1": "TWIST2",
    "sonic_g1": "SONIC",
    "hact_g1": "H-ACT",
    "opentrack_g1": "OpenTrack",
    "holomotion_g1": "HoloMotion",
}


def _load_config() -> dict:
    import yaml

    return yaml.safe_load((REPO_ROOT / APP_CONFIG).read_text(encoding="utf-8"))


def _build_registry():
    from demo.demo import _apply_asset_overrides
    from task_plan.skill_registry import SkillRegistry

    demo = _load_config()
    registry = SkillRegistry.from_yaml(str(REPO_ROOT / demo["skills_config"]))
    _apply_asset_overrides(
        registry, dict(demo.get("demo", {}).get("asset_overrides") or {})
    )
    return demo, registry


def _make_plan():
    from task_plan.skill_plan import SkillPlan, SkillPlanItem

    return SkillPlan(
        task_id="tracker_matrix",
        sequence=[SkillPlanItem(skill=s) for s in ACTION_SEQUENCE],
    )

def _setup_orchestrator(tracker_id: str, output_dir: Path):
    from execution_runtime.canonical import CanonicalRobotState
    from execution_runtime.orchestrator import HarnessOrchestrator
    from execution_runtime.tracker.adapter import load_tracker_spec
    from execution_runtime.tracker.gmt_runner import GMTTrackingRunner

    demo = _load_config()
    import yaml

    harness = yaml.safe_load((REPO_ROOT / demo["harness_config"]).read_text(encoding="utf-8"))
    for key in ("runtime", "skill", "gmt", "runner_timing"):
        if key in demo:
            harness.setdefault(key, {}).update(demo[key])
    harness["runtime"]["output_root"] = str(output_dir / "runtime")
    harness["runtime"]["save_reference_frames"] = True
    harness["runtime"]["stop_on_failure"] = False

    _, registry = _build_registry()
    runner = GMTTrackingRunner(
        gmt_root=REPO_ROOT / harness["gmt"]["root"],
        robot=harness["gmt"].get("robot", "g1"),
        device=harness["gmt"].get("device", "auto"),
        model_path=REPO_ROOT / harness["gmt"]["model_path"],
        policy_path=REPO_ROOT / harness["gmt"]["policy_path"],
        fall_config=harness.get("fall_detection"),
        render=False,
    )
    orchestrator = HarnessOrchestrator(
        runner=runner,
        skill_registry=registry,
        transition_registry=_transition_registry(),
        motion_adapter=None,
        config=harness,
    )
    router = orchestrator.tracker_adapter
    profile = load_tracker_spec(str(REPO_ROOT / "configs/trackers" / f"{tracker_id}.yaml"))
    profile.enabled = True
    router.registry.profiles = {tracker_id: profile}
    router.registry.default_tracker_id = tracker_id
    router.active_tracker_id = tracker_id
    runner.initialize()
    initial_state = CanonicalRobotState.from_robot_state(runner.get_robot_state())
    adapter = router.factory.create(tracker_id)
    adapter.initialize()
    adapter.reset(copy.deepcopy(initial_state))
    return orchestrator, runner, adapter, initial_state


def _transition_registry():
    from execution_runtime.transition.registry import TransitionRegistry, TransitionSpec

    demo = _load_config()
    path = REPO_ROOT / demo["transitions_config"]
    registry = TransitionRegistry.from_yaml(str(path))
    specs = dict(registry.specs)
    for source, target in zip(ACTION_SEQUENCE, ACTION_SEQUENCE[1:]):
        key = (source, target)
        if key not in specs:
            specs[key] = TransitionSpec(from_skill=source, to_skill=target, mode="interpolation")
    registry.specs = specs
    return registry


def run_one_tracker(tracker_id: str, output_dir: Path) -> dict:
    from task_plan.skill_plan import SkillPlan, SkillPlanItem

    os.environ["HUMASKILL_RECORD"] = "1"
    segments_info = []
    for idx, action_id in enumerate(ACTION_SEQUENCE):
        skill_dir = output_dir / f"skill_{idx:02d}_{action_id}"
        if skill_dir.exists():
            import shutil

            shutil.rmtree(skill_dir)
        skill_dir.mkdir(parents=True)
        orchestrator, runner, adapter, initial_state = _setup_orchestrator(tracker_id, skill_dir)
        adapter.reset(copy.deepcopy(initial_state))
        plan = SkillPlan(
            task_id=f"skill_{idx:02d}",
            sequence=[SkillPlanItem(skill=action_id)],
        )
        try:
            results = orchestrator.execute(plan)
        except Exception as exc:
            results = []
            print(f"  {action_id}: execution error: {exc}")
        finally:
            try:
                orchestrator.close()
            except Exception as exc:
                print(f"  cleanup warning: {exc}")
        skill_result = None
        for r in results:
            if getattr(r, "segment_type", "") == "skill":
                skill_result = r
                break
        seg_dir = ""
        if skill_result is not None:
            vp = getattr(skill_result, "video_path", "") or ""
            if vp:
                seg_dir = str(Path(vp).parent)
            else:
                task_dir = skill_dir / "runtime" / f"skill_{idx:02d}"
                candidates = sorted(task_dir.glob("skill_001_*"))
                if candidates:
                    seg_dir = str(candidates[0])
        info = {
            "action_id": action_id,
            "label": ACTION_LABELS[idx],
            "index": idx,
            "success": bool(getattr(skill_result, "success", False)),
            "video_path": str(getattr(skill_result, "video_path", "") or ""),
            "segment_dir": seg_dir,
        }
        segments_info.append(info)
        print(f"  {ACTION_LABELS[idx]}: {'OK' if info['success'] else 'FAIL'}")
    n_ok = sum(1 for s in segments_info if s["success"])
    return {
        "tracker_id": tracker_id,
        "tracker_display": TRACKER_DISPLAY[tracker_id],
        "n_skills": len(segments_info),
        "n_ok": n_ok,
        "segments": segments_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trackers", nargs="*", default=ALL_TRACKERS)
    args = parser.parse_args()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_ROOT / "matrix_summary.json"
    existing = {}
    if summary_path.exists():
        try:
            old = json.loads(summary_path.read_text(encoding="utf-8"))
            for t in old.get("trackers", []):
                existing[t["tracker_id"]] = t
        except Exception:
            pass
    summary = {"instruction": INSTRUCTION, "actions": ACTION_LABELS, "trackers": []}
    for tracker_id in args.trackers:
        tracker_dir = OUTPUT_ROOT / tracker_id
        if tracker_dir.exists():
            import shutil

            shutil.rmtree(tracker_dir, ignore_errors=True)
        tracker_dir.mkdir(parents=True)
        print(f"\n=== {TRACKER_DISPLAY[tracker_id]} ({tracker_id}) ===")
        result = run_one_tracker(tracker_id, tracker_dir)
        summary["trackers"].append(result)
        print(f"  {result['n_ok']}/{result['n_skills']} skills succeeded")

    for tid, old_result in existing.items():
        if tid not in [t["tracker_id"] for t in summary["trackers"]]:
            summary["trackers"].append(old_result)

    summary_path.write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nSummary written to {summary_path}")


if __name__ == "__main__":
    main()
