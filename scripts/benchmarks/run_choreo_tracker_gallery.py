#!/usr/bin/env python3
"""Run the six requested CHOREO galleries through frozen GMT and record video."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
from execution_runtime.transition.planner import TransitionPlanner
from experiments.transition.run import CachedPlanner, PairRegistry, TraceRecorder, episode_record, failure_record
from task_plan.skill_plan import SkillPlan, SkillPlanItem
from task_plan.skill_registry import SkillRegistry

SEED = 20260726
SEQUENCES = (
    ("horse_stance", "举右手 → 马步 → 右转", ("raise_right_hand_fast", "rl_horse_squat", "rl_turn_right_45")),
    ("kick", "左转 → 踢腿 → 举右手", ("rl_turn_left_45", "kick_leg", "raise_right_hand_fast")),
    ("carry_box", "举右手 → 搬箱 → 右转", ("raise_right_hand_fast", "general_a6_-_lift_box_stageii", "rl_turn_right_45")),
    ("jump", "站立 → 跳跃 → 举右手", ("stand_idle", "0028_jumping1_stageii", "raise_right_hand_fast")),
    ("bow", "右转 → 鞠躬 → 站立", ("rl_turn_right_45", "d7_-_walk_to_bow_stageii", "stand_idle")),
    (
        "dance",
        "举右手 → 跳舞 → 左转",
        ("raise_right_hand_fast", "dance", "rl_turn_left_45"),
    ),
)


def build_registry(output_dir: Path) -> Path:
    source = yaml.safe_load((ROOT / "configs/skills.yaml").read_text(encoding="utf-8"))
    needed = {"stable_stand_bridge", *(action for _, _, actions in SEQUENCES for action in actions)}
    skills = {action: source["skills"][action] for action in needed}
    skills["rl_horse_squat"]["sources"] = [
        {
            "source_type": "skill",
            "asset_id": "sm_ce6a8d60ac06",
            "skills_root": "experiments/main_table/outputs/choreo_sequence_visuals/demo_skills",
            "priority": 100,
            "validation": {
                "single_skill": {"status": "passed"},
                "stand_transition": {"status": "passed"},
            },
        }
    ]
    path = output_dir / "skills_tracker_gallery.yaml"
    path.write_text(yaml.safe_dump({"version": 2, "skills": skills}, sort_keys=False), encoding="utf-8")
    return path


def clone_state(state):
    return type(state)(
        **{field.name: getattr(state, field.name).copy() for field in dataclasses.fields(type(state))}
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", choices=[task_id for task_id, _, _ in SEQUENCES])
    parser.add_argument("--capture-qpos", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = args.output_dir.resolve()
    records_path = args.output_dir / "tracker_records.json"
    attempts_path = args.output_dir / "tracker_attempts.jsonl"
    records = json.loads(records_path.read_text(encoding="utf-8")) if args.resume and records_path.exists() else []
    completed = {row["task_id"] for row in records if row.get("sequence_success")}

    registry_path = build_registry(args.output_dir)
    harness = yaml.safe_load((ROOT / "configs/harness.yaml").read_text(encoding="utf-8"))
    harness["runtime"]["output_root"] = str(args.output_dir / "runtime" / "choreo")
    harness["runtime"]["stop_on_failure"] = True
    harness["runtime"]["save_reference_frames"] = True
    harness["execution_monitor"]["recovery"]["executable"] = False
    harness["matching"]["mode"] = "pose_search"
    harness["matching"]["rematch_after_transition"] = True
    harness["matching"]["contact_align_after_transition"] = True
    harness["matching"]["score_weights"]["dof_velocity"] = 0.5

    registry = SkillRegistry.from_yaml(registry_path)
    runner = GMTTrackingRunner(
        gmt_root=ROOT / harness["gmt"]["root"],
        robot=harness["gmt"].get("robot", "g1"),
        device=args.device,
        model_path=ROOT / harness["gmt"]["model_path"],
        policy_path=ROOT / harness["gmt"]["policy_path"],
        fall_config=harness.get("fall_detection"),
        render=False,
    )
    recorder = TraceRecorder(runner)
    if args.capture_qpos:
        traced_track = runner.track

        def capture_qpos(reference_frames, **kwargs):
            output_dir = Path(kwargs["video_output_dir"])
            qpos = []
            prior_callback = kwargs.get("step_callback")

            def capture(**callback_args):
                qpos.append(runner.data.qpos.copy().astype(np.float32))
                if prior_callback is not None:
                    prior_callback(**callback_args)

            kwargs["step_callback"] = capture
            result = traced_track(reference_frames, **kwargs)
            output_dir.mkdir(parents=True, exist_ok=True)
            np.save(output_dir / "tracker_qpos.npy", np.asarray(qpos))
            return result

        runner.track = capture_qpos
    orchestrator = HarnessOrchestrator(
        runner=runner,
        skill_registry=registry,
        transition_registry=PairRegistry(),
        motion_adapter=None,
        config=harness,
    )
    orchestrator.transition_planner = CachedPlanner(
        TransitionPlanner(
            skill_registry=registry,
            motion_adapter=orchestrator.skill_adapter,
            config=harness["transition_planner"],
        )
    )
    os.environ["HUMASKILL_RECORD"] = "0" if args.capture_qpos else "1"
    os.environ["HUMASKILL_RECORD_VIEW"] = "robot_side"

    try:
        runner.initialize()
        initial_state = clone_state(runner.get_robot_state())
        for task_id, label, action_ids_tuple in SEQUENCES:
            if args.only and task_id != args.only:
                continue
            if task_id in completed and args.only != task_id and not args.capture_qpos:
                print(f"SKIP {task_id}", flush=True)
                continue
            action_ids = list(action_ids_tuple)
            task = {
                "task_id": task_id,
                "canonical_task_id": task_id,
                "sequence_length": len(action_ids),
                "prompt": label,
                "gold_action_ids": action_ids,
            }
            started = time.perf_counter()
            random.seed(SEED)
            np.random.seed(SEED)
            runner.reset_to_robot_state(initial_state)
            recorder.reset()
            plan = SkillPlan(
                task_id=f"choreo_tracker_{task_id}",
                sequence=[SkillPlanItem(skill=action_id) for action_id in action_ids],
            )
            try:
                results = orchestrator.execute(plan)
                record = episode_record("choreo", task, action_ids, results, recorder, args.output_dir, started)
            except Exception as exc:
                record = failure_record("choreo", task, action_ids, started, exc)
                record["traceback"] = traceback.format_exc()
            record["display_label_zh"] = label
            with attempts_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            records = [row for row in records if row["task_id"] != task_id] + [record]
            records_path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(
                json.dumps(
                    {
                        "task_id": task_id,
                        "sequence_success": record["sequence_success"],
                        "failure_category": record["failure_category"],
                        "wall_time_s": record["wall_time_s"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    finally:
        orchestrator.close()
    return 0 if len(records) == len(SEQUENCES) and all(row["sequence_success"] for row in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
