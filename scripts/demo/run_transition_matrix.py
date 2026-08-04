"""Run one transition case with all 5 transition methods and record videos.

Picks a frozen Table 1 sequence, runs it with direct, fixed_hermite,
fixed_stand_bridge, motion_matching, and choreo transition methods,
and saves per-method concatenated execution videos for later matrix rendering.

Usage:
  python scripts/demo/run_transition_matrix.py
  python scripts/demo/run_transition_matrix.py --task-id sequence_2_001_v0
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUTPUT_ROOT = Path("outputs/transition_matrix")

METHODS = ("direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching", "choreo")
LABELS = {
    "direct": "Direct",
    "fixed_hermite": "Fixed Hermite",
    "fixed_stand_bridge": "Fixed Stand Bridge",
    "motion_matching": "Motion Matching",
    "choreo": "CHOREO",
}
SEED = 20260726
INTERPOLATION_FRAMES = 24
CHOREO_FALL_GRACE_FRAMES = 25


def _load_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for length in (2, 3, 5, 8):
        path = REPO_ROOT / f"experiments/main_table/data/sequence_{length}_prompts.jsonl"
        if path.exists():
            tasks.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return tasks


def _frozen_assets(registry, action_ids):
    from task_plan.skill_registry import SkillRegistry
    assets = {}
    unavailable = {}
    for action_id in sorted(action_ids):
        candidates = [
            s for s in registry.get(action_id).source_candidates()
            if s.get("source_type") == "skill"
            and (
                REPO_ROOT / str(s.get("skills_root") or "assets/actions/skills")
                / str(s.get("asset_id") or "") / "metadata.yaml"
            ).exists()
            and str(((s.get("validation") or {}).get("single_skill") or {}).get("status", "")).lower() == "passed"
        ]
        if not candidates:
            unavailable[action_id] = "missing_frozen_trajectory"
            continue
        selected = min(candidates, key=lambda s: (-int(s.get("priority", 0) or 0), str(s["asset_id"])))
        assets[action_id] = str(selected["asset_id"])
    return assets, unavailable


class PairRegistry:
    def get(self, from_skill, to_skill):
        from execution_runtime.transition.registry import TransitionSpec
        return TransitionSpec(from_skill=from_skill, to_skill=to_skill, mode="interpolation", reason="table3_pair")


class FixedPlanner:
    def __init__(self, method, skill_adapter):
        self.method = method
        self.skill_adapter = skill_adapter

    def plan(self, fallback_spec, robot_state, next_skill_spec, next_motion, match):
        from execution_runtime.transition.planner import TransitionPlan
        from execution_runtime.transition.registry import TransitionSpec
        source = fallback_spec.from_skill
        target = fallback_spec.to_skill
        if self.method == "direct":
            spec = TransitionSpec(source, target, mode="interpolation", num_frames=2,
                                  interpolation_mode="linear",
                                  selected_entry_motion_frame=int(match.start_frame),
                                  reason="direct_concatenation")
            return TransitionPlan(spec, "interpolation", spec.reason, {"selected_transitions": []})
        if self.method in {"fixed_hermite", "motion_matching"}:
            reason = "fixed_hermite" if self.method == "fixed_hermite" else "state_pose_search"
            spec = TransitionSpec(source, target, mode="interpolation",
                                  num_frames=INTERPOLATION_FRAMES, interpolation_mode="hermite",
                                  reason=reason)
            return TransitionPlan(spec, "interpolation", spec.reason, {"selected_transitions": []})
        if self.method == "fixed_stand_bridge":
            bridge_action = "stable_stand_bridge"
            bridge_motion = self.skill_adapter.load_skill(bridge_action)
            entry_frame = 0
            exit_frame = max(0, int(bridge_motion.num_frames) - 1)
            bridge_asset = str(self.skill_adapter.entry_for_skill(bridge_action) or "")
            record = {
                "action_id": bridge_action,
                "asset_id": bridge_asset,
                "entry_cost": 0.0, "exit_cost": 0.0, "duration_penalty": 0.0, "score": 0.0,
                "entry_component_costs": {}, "exit_component_costs": {},
                "source_exit_frame": 0, "entry_frame": entry_frame, "exit_frame": exit_frame,
                "target_entry_frame": 0, "entry_failed_thresholds": [], "failed_thresholds": [],
            }
            spec = TransitionSpec(source, target, mode="bridge",
                                  bridge_skill=bridge_action,
                                  pre_bridge_interp_frames=INTERPOLATION_FRAMES,
                                  post_bridge_interp_frames=INTERPOLATION_FRAMES,
                                  interpolation_mode="hermite",
                                  hermite_tension=1.0,
                                  reason="fixed_stand_bridge")
            return TransitionPlan(spec, "bridge", spec.reason, {"selected_transitions": [record]})
        raise ValueError(self.method)


def _setup_runner(method, device, output_dir, all_actions, tracker_aware=False):
    from execution_runtime.orchestrator import HarnessOrchestrator
    from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
    from task_plan.skill_registry import SkillRegistry

    harness = yaml.safe_load((REPO_ROOT / "configs/harness.yaml").read_text(encoding="utf-8"))
    harness["runtime"]["output_root"] = str(output_dir / "runtime" / method)
    harness["runtime"]["stop_on_failure"] = True
    harness["runtime"]["save_reference_frames"] = True
    matrix_path = output_dir / "compatibility_matrix.json"
    if tracker_aware and not matrix_path.exists():
        shutil.copy2(REPO_ROOT / "assets/trackers/compatibility_matrix.json", matrix_path)
    harness["trackers"]["compatibility_matrix"] = str(matrix_path)
    harness["execution_monitor"]["recovery"]["executable"] = False
    harness["matching"]["mode"] = "pose_search" if method in {"motion_matching", "choreo"} else "static"
    harness["matching"]["rematch_after_transition"] = method == "choreo"
    harness["matching"]["contact_align_after_transition"] = method == "choreo"
    if method == "choreo":
        harness["matching"]["score_weights"]["dof_velocity"] = 0.5
        harness["fall_detection"]["consecutive_frames"] = CHOREO_FALL_GRACE_FRAMES

    registry = SkillRegistry.from_yaml(REPO_ROOT / "experiments/main_table/config/skills_formal_snapshot.yaml")
    # rl_horse_squat is an RL-runtime source in the snapshot; reuse the
    # materialized SkillMotion override so the comparison stays frozen.
    from demo.demo import _apply_asset_overrides
    app_demo = yaml.safe_load((REPO_ROOT / "demo/app_config.yaml").read_text(encoding="utf-8"))
    overrides = dict(app_demo.get("demo", {}).get("asset_overrides") or {})
    _apply_asset_overrides(registry, {
        aid: ov for aid, ov in overrides.items() if aid in all_actions and registry.has(aid)
    })
    assets, unavailable = _frozen_assets(registry, all_actions)
    runner = GMTTrackingRunner(
        gmt_root=REPO_ROOT / harness["gmt"]["root"],
        robot=harness["gmt"].get("robot", "g1"),
        device=device,
        model_path=REPO_ROOT / harness["gmt"]["model_path"],
        policy_path=REPO_ROOT / harness["gmt"]["policy_path"],
        fall_config=harness.get("fall_detection"),
        render=False,
    )
    orchestrator = HarnessOrchestrator(
        runner=runner, skill_registry=registry, transition_registry=PairRegistry(),
        motion_adapter=None, config=harness,
    )
    tracker_registry = orchestrator.tracker_adapter.registry
    if not tracker_aware:
        tracker_registry.profiles = {
            tracker_registry.default_tracker_id: tracker_registry.profiles[tracker_registry.default_tracker_id]
        }
    orchestrator.tracker_adapter.require_quality_admission = False

    if method == "choreo":
        from execution_runtime.transition.planner import TransitionPlanner
        class CachedPlanner:
            def __init__(self, planner):
                self.planner = planner
                self.cache = {}
            def plan_pair(self, *key):
                if key not in self.cache:
                    self.cache[key] = self.planner.plan_pair(*key)
                return self.cache[key]
            def plan(self, fallback_spec, robot_state, next_skill_spec, next_motion, match):
                from execution_runtime.transition.planner import TransitionPlan
                from execution_runtime.transition.registry import TransitionSpec
                planned = self.plan_pair(fallback_spec.from_skill, fallback_spec.to_skill)
                if planned.decision != "reject":
                    return planned
                spec = TransitionSpec(from_skill=fallback_spec.from_skill, to_skill=fallback_spec.to_skill,
                                      mode="interpolation", num_frames=INTERPOLATION_FRAMES,
                                      interpolation_mode="hermite", reason="fallback_hermite")
                return TransitionPlan(spec, "interpolation", spec.reason, {"selected_transitions": []})
        orchestrator.transition_planner = CachedPlanner(
            TransitionPlanner(skill_registry=registry, motion_adapter=orchestrator.skill_adapter,
                               config=harness["transition_planner"]))
    else:
        orchestrator.transition_planner = FixedPlanner(method, orchestrator.skill_adapter)

    return runner, orchestrator, assets, unavailable


def _concatenate_videos(segment_dirs, output_path):
    import cv2
    writer = None
    fps = 30.0
    for seg_dir in segment_dirs:
        vp = seg_dir / "execution.mp4"
        if not vp.exists():
            continue
        cap = cv2.VideoCapture(str(vp))
        if writer is None:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
        cap.release()
    if writer is not None:
        writer.release()
    return output_path.exists()


def run_case(task, action_ids, device, output_dir):
    os.environ["HUMASKILL_RECORD"] = "1"
    from task_plan.skill_plan import SkillPlan, SkillPlanItem

    all_actions = set()
    for tid in [t["task_id"] for t in _load_tasks()]:
        pass
    all_actions = set(action_ids)
    # Also include bridge skills
    all_actions.add("stable_stand_bridge")

    summary = {"task_id": task["task_id"], "prompt": task["prompt"],
                "action_ids": action_ids, "methods": {}}

    for method in METHODS:
        method_dir = output_dir / method
        if method_dir.exists():
            shutil.rmtree(method_dir, ignore_errors=True)
        method_dir.mkdir(parents=True)
        print(f"\n=== {LABELS[method]} ({method}) ===")

        runner, orchestrator, assets, unavailable = _setup_runner(method, device, output_dir, all_actions)
        missing = sorted(set(action_ids) & set(unavailable))
        if missing:
            print(f"  SKIP: missing assets: {missing}")
            summary["methods"][method] = {"success": False, "reason": "missing_assets", "video": ""}
            try:
                orchestrator.close()
            except Exception:
                pass
            continue

        random.seed(SEED)
        np.random.seed(SEED)
        orchestrator.tracker_adapter.active_tracker_id = (
            orchestrator.tracker_adapter.registry.default_tracker_id)
        runner.initialize()
        initial_state = runner.get_robot_state()
        runner.reset_to_robot_state(initial_state)

        plan = SkillPlan(
            task_id=f"{method}_{task['task_id']}",
            sequence=[SkillPlanItem(skill=aid) for aid in action_ids],
        )
        try:
            results = orchestrator.execute(plan)
            success = all(bool(r.success) for r in results if getattr(r, "segment_type", "") == "skill")
            # Collect segment dirs in order
            seg_dirs = []
            for r in results:
                vp = getattr(r, "video_path", "") or ""
                if vp:
                    seg_dirs.append(Path(vp).parent)
            # Concatenate
            concat_path = method_dir / "execution_concat.mp4"
            ok = _concatenate_videos(seg_dirs, concat_path)
            summary["methods"][method] = {
                "success": success,
                "video": str(concat_path) if ok else "",
                "n_segments": len(seg_dirs),
            }
            print(f"  {'OK' if success else 'FAIL'} - {len(seg_dirs)} segments, video={ok}")
        except Exception as exc:
            print(f"  ERROR: {exc}")
            summary["methods"][method] = {"success": False, "reason": str(exc), "video": ""}
        finally:
            try:
                orchestrator.close()
            except Exception as exc:
                print(f"  cleanup warning: {exc}")

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", default="sequence_3_019_v0")
    parser.add_argument("--skills", nargs="+",
                        help="explicit action_id sequence; bypasses the frozen task lookup")
    parser.add_argument("--prompt", help="instruction text shown alongside --skills")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.skills:
        action_ids = list(args.skills)
        task = {
            "task_id": args.task_id if args.task_id != "sequence_3_019_v0" else "custom_sequence",
            "prompt": args.prompt or "",
        }
    else:
        tasks = _load_tasks()
        task = next((t for t in tasks if t["task_id"] == args.task_id), None)
        if task is None:
            print(f"Task {args.task_id} not found")
            sys.exit(1)

        ontology = yaml.safe_load(
            (REPO_ROOT / "experiments/main_table/data/action_ontology.yaml").read_text(encoding="utf-8"))
        mapping = {item["canonical_action_id"]: item["method_mapping"]["choreo"] for item in ontology["actions"]}
        action_ids = [mapping[a] for a in task["gold_action_ids"]]

    print(f"Task: {task['task_id']}")
    print(f"Prompt: {task['prompt']}")
    print(f"Actions: {action_ids}")

    summary = run_case(task, action_ids, args.device, OUTPUT_ROOT)
    summary_path = OUTPUT_ROOT / "transition_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSummary written to {summary_path}")


if __name__ == "__main__":
    main()
