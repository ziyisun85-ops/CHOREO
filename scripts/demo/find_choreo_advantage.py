"""Quick test: run several candidate sequences with all 5 methods, report success."""
from __future__ import annotations
import os, sys, json, random, shutil
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

os.environ["HUMASKILL_RECORD"] = "0"  # no video, just check success

from demo.run_transition_matrix import _setup_runner, METHODS, LABELS, SEED

# Candidate sequences (canonical action IDs - will be mapped through ontology)
# Shortlist from scripts/demo/screen_transition_costs.py: bridge-needed boundaries
# (direct incompatible) plus high-cost interpolation boundaries.
CANDIDATE_TASK_IDS = [
    "sequence_2_078_v0",  # reject 1.87: catching_and_throwing -> run_to_stand
    "sequence_2_013_v0",  # reject 1.82: walk_to_run -> hands_rest_forward
    "sequence_2_089_v0",  # reject 1.65: walk_turn_around -> run_to_crouch
    "sequence_3_074_v0",  # reject 1.42/1.75: crouch_down -> run_with_box -> step_back_right
    "sequence_3_038_v0",  # reject 0.87/1.83: pick_up_box -> run_backwards_stop -> sitting
    "sequence_3_025_v0",  # reject 1.50: walk -> run_to_crouch -> sitting
]

OUTPUT_DIR = Path("outputs/transition_matrix_test")


def _load_tasks():
    tasks = []
    for length in (2, 3, 5, 8):
        path = REPO_ROOT / f"experiments/main_table/data/sequence_{length}_prompts.jsonl"
        if path.exists():
            tasks.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return tasks


def _get_action_ids(task):
    import yaml
    ontology = yaml.safe_load(
        (REPO_ROOT / "experiments/main_table/data/action_ontology.yaml").read_text(encoding="utf-8"))
    mapping = {item["canonical_action_id"]: item["method_mapping"]["choreo"] for item in ontology["actions"]}
    return [mapping[a] for a in task["gold_action_ids"]]


def test_case(task_id, action_ids, device="cuda:0"):
    all_actions = set(action_ids) | {"stable_stand_bridge"}
    results = {}
    for method in METHODS:
        method_dir = OUTPUT_DIR / task_id / method
        if method_dir.exists():
            shutil.rmtree(method_dir, ignore_errors=True)
        method_dir.mkdir(parents=True, exist_ok=True)
        try:
            runner, orchestrator, assets, unavailable = _setup_runner(method, device, OUTPUT_DIR / task_id, all_actions)
            missing = sorted(set(action_ids) & set(unavailable))
            if missing:
                results[method] = {"success": False, "reason": "missing"}
                try: orchestrator.close()
                except: pass
                continue
            random.seed(SEED)
            np.random.seed(SEED)
            orchestrator.tracker_adapter.active_tracker_id = orchestrator.tracker_adapter.registry.default_tracker_id
            runner.initialize()
            runner.reset_to_robot_state(runner.get_robot_state())
            from task_plan.skill_plan import SkillPlan, SkillPlanItem
            plan = SkillPlan(task_id=f"{method}_{task_id}", sequence=[SkillPlanItem(skill=a) for a in action_ids])
            try:
                res = orchestrator.execute(plan)
                success = all(bool(r.success) for r in res if getattr(r, "segment_type", "") == "skill")
                results[method] = {"success": success}
            except Exception as exc:
                results[method] = {"success": False, "reason": str(exc)[:80]}
            finally:
                try: orchestrator.close()
                except: pass
        except Exception as exc:
            results[method] = {"success": False, "reason": str(exc)[:80]}
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_tasks = _load_tasks()
    task_map = {t["task_id"]: t for t in all_tasks}
    for task_id in CANDIDATE_TASK_IDS:
        task = task_map.get(task_id)
        if not task:
            print(f"\n=== {task_id}: NOT FOUND ===")
            continue
        action_ids = _get_action_ids(task)
        print(f"\n=== {task_id}: {action_ids} ===")
        print(f"  Prompt: {task['prompt']}")
        results = test_case(task_id, action_ids, device=args.device)
        for method in METHODS:
            r = results.get(method, {})
            s = r.get("success", False)
            reason = r.get("reason", "")
            print(f"  {LABELS[method]:25s}: {'OK' if s else 'FAIL'}" + (f" ({reason})" if reason else ""))
        choreo_ok = results.get("choreo", {}).get("success", False)
        others_fail_count = sum(1 for m in METHODS if m != "choreo" and not results.get(m, {}).get("success", False))
        if choreo_ok and others_fail_count >= 3:
            print(f"  >>> GOOD CANDIDATE: CHOREO OK, {others_fail_count}/4 others failed")


if __name__ == "__main__":
    main()
