#!/usr/bin/env python3
"""Run the same 5/8-action CHOREO sequences with one fixed tracker at a time."""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from execution_runtime.canonical import CanonicalRobotState
from execution_runtime.tracker.adapter import load_tracker_spec
from experiments.transition.run import MethodRunner, frozen_assets, load_benchmark
from scripts.benchmarks.run_main_table import SerialRunLock, TrialStore
from task_plan.skill_registry import SkillRegistry


TRACKERS = ("gmt_g1", "opentrack_g1", "twist2_g1", "sonic_g1", "hact_g1", "holomotion_g1")
DISPLAY = {
    "gmt_g1": "GMT",
    "opentrack_g1": "OpenTrack",
    "twist2_g1": "TWIST2",
    "holomotion_g1": "HoloMotion",
    "sonic_g1": "SONIC",
    "hact_g1": "H-ACT",
}
DEFAULT_OUTPUT = ROOT / "experiments/main_table/outputs/tracker_sequence_5_8_n15"
SEED = 20260726
SOURCE_FILES = (
    "scripts/benchmarks/run_tracker_sequence_benchmark.py",
    "experiments/transition/run.py",
    "execution_runtime/matcher.py",
    "execution_runtime/orchestrator.py",
    "execution_runtime/tracker/registry.py",
    "execution_runtime/tracker/external.py",
    "configs/harness.yaml",
    "configs/transitions.yaml",
    "configs/trackers/gmt_g1.yaml",
    "configs/trackers/opentrack_g1.yaml",
    "configs/trackers/twist2_g1.yaml",
    "configs/trackers/holomotion_g1.yaml",
    "configs/trackers/sonic_g1.yaml",
    "configs/trackers/hact_g1.yaml",
    "experiments/main_table/config/skills_formal_snapshot.yaml",
    "experiments/main_table/data/action_ontology.yaml",
    "experiments/main_table/data/sequence_5_prompts.jsonl",
    "experiments/main_table/data/sequence_8_prompts.jsonl",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def selected_tasks() -> tuple[list[dict[str, Any]], dict[str, str]]:
    tasks, mapping = load_benchmark()
    registry = SkillRegistry.from_yaml(
        ROOT / "experiments/main_table/config/skills_formal_snapshot.yaml"
    )
    all_actions = {mapping[action] for task in tasks for action in task["gold_action_ids"]}
    _, unavailable = frozen_assets(registry, all_actions)
    selected: list[dict[str, Any]] = []
    counts = {5: 0, 8: 0}
    for task in tasks:
        length = int(task["sequence_length"])
        action_ids = [mapping[action] for action in task["gold_action_ids"]]
        if (
            length in counts
            and counts[length] < 15
            and not (set(action_ids) & set(unavailable))
        ):
            selected.append(task)
            counts[length] += 1
    if counts != {5: 15, 8: 15}:
        raise RuntimeError(f"need 15 eligible tasks at each length, found {counts}")
    return selected, mapping


class FixedTrackerSequenceRunner(MethodRunner):
    def __init__(self, tracker_id: str, output_dir: Path, worker_dir: Path, actions: set[str]):
        super().__init__("choreo", "cpu", output_dir, worker_dir, actions)
        self.tracker_id = tracker_id
        router = self.orchestrator.tracker_adapter
        profile = load_tracker_spec(
            str(ROOT / "configs/trackers" / f"{tracker_id}.yaml")
        )
        profile.enabled = True
        router.registry.profiles = {tracker_id: profile}
        router.registry.default_tracker_id = tracker_id
        router.active_tracker_id = tracker_id
        self.runner.initialize()
        self.initial_tracker_state = CanonicalRobotState.from_robot_state(
            self.runner.get_robot_state()
        )
        adapter = router.factory.create(tracker_id)
        try:
            self.initialization = adapter.initialize()
        except Exception:
            self.orchestrator.close()
            raise

    def execute_fixed(self, task: dict[str, Any], action_ids: list[str]) -> dict[str, Any]:
        router = self.orchestrator.tracker_adapter
        router.active_tracker_id = self.tracker_id
        router.active.reset(copy.deepcopy(self.initial_tracker_state))
        record = super().execute(task, action_ids)
        record["trial_key"] = f"{self.tracker_id}|{task['task_id']}|{SEED}"
        record["method"] = self.tracker_id
        record["method_label"] = DISPLAY[self.tracker_id]
        record["tracker_id"] = self.tracker_id
        record["transition_method"] = "choreo"
        record["success_definition"] = (
            "all requested actions and switches complete with finite state and no fall"
        )
        if self.tracker_id != "gmt_g1" and record.get("trace_path"):
            # ponytail: external workers do not expose per-step callbacks; do not
            # retain the empty GMT trace that the imported Table 3 recorder creates.
            (ROOT / record["trace_path"]).unlink(missing_ok=True)
            record["trace_path"] = None
            record["trace_sha256"] = None
            for boundary in record.get("boundaries", []):
                for key in (
                    "contact_state_change_rate",
                    "mean_jerk_rad_s3",
                    "foot_slip_m_s",
                    "target_duration_s",
                ):
                    if key in boundary:
                        boundary[key] = None
        return record


def run_tracker(
    tracker_id: str,
    output_dir: Path,
    tasks: list[dict[str, Any]],
    mapping: dict[str, str],
) -> None:
    tracker_dir = output_dir / tracker_id
    worker_dir = tracker_dir / "worker"
    store = TrialStore(tracker_dir / "raw_trials.jsonl")
    actions = {mapping[action] for task in tasks for action in task["gold_action_ids"]}
    runner = FixedTrackerSequenceRunner(tracker_id, tracker_dir, worker_dir, actions)
    try:
        for task in tasks:
            key = f"{tracker_id}|{task['task_id']}|{SEED}"
            if key in store.completed:
                continue
            action_ids = [mapping[action] for action in task["gold_action_ids"]]
            record = runner.execute_fixed(task, action_ids)
            store.append(record)
            status = {
                "status": "running",
                "tracker_id": tracker_id,
                "completed": len(store.completed),
                "expected": len(tasks),
                "last_trial_key": key,
                "updated_at": dt.datetime.now().astimezone().isoformat(),
            }
            write_json(output_dir / "run_status.json", status)
            print(json.dumps(status), flush=True)
        write_json(tracker_dir / "run_manifest.json", {
            "status": "complete",
            "tracker_id": tracker_id,
            "initialization": runner.initialization,
            "episodes": len(store.completed),
            "expected": len(tasks),
        })
    finally:
        runner.close()


def records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def aggregate(output_dir: Path) -> list[dict[str, Any]]:
    summaries = []
    for tracker_id in TRACKERS:
        rows = records(output_dir / tracker_id / "raw_trials.jsonl")
        if len(rows) != 30:
            raise RuntimeError(f"{tracker_id}: expected 30 records, found {len(rows)}")
        summary: dict[str, Any] = {
            "tracker_id": tracker_id,
            "method": DISPLAY[tracker_id],
            "episodes": len(rows),
            "runtime_failures": sum(
                row.get("failure_category") == "runtime_failure" for row in rows
            ),
            "resource_failures": sum(
                row.get("failure_category") == "resource_failure" for row in rows
            ),
        }
        for length in (5, 8):
            subset = [row for row in rows if int(row["sequence_length"]) == length]
            if len(subset) != 15:
                raise RuntimeError(
                    f"{tracker_id}: expected 15 length-{length} records, found {len(subset)}"
                )
            summary[f"{length}_action_successes"] = sum(
                bool(row["sequence_success"]) for row in subset
            )
            summary[f"{length}_action_sr_pct"] = (
                100 * summary[f"{length}_action_successes"] / len(subset)
            )
            summary[f"{length}_action_falls"] = sum(bool(row["fall"]) for row in subset)
        summaries.append(summary)

    results_dir = output_dir / "results"
    payload = {
        "schema_version": 1,
        "benchmark": "fixed_tracker_choreo_sequences_5_8_n15",
        "success_definition": (
            "all requested actions and switches complete with finite state and no fall"
        ),
        "summaries": summaries,
        "raw_sha256": {
            tracker_id: sha256(output_dir / tracker_id / "raw_trials.jsonl")
            for tracker_id in TRACKERS
        },
    }
    write_json(results_dir / "tracker_sequence_results.json", payload)
    columns = (
        "method", "episodes", "5_action_successes", "5_action_sr_pct",
        "8_action_successes", "8_action_sr_pct", "runtime_failures", "resource_failures",
    )
    with (results_dir / "tracker_sequence_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    lines = [
        "| Tracker | 5-action success | 5-action SR | 8-action success | 8-action SR |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['method']} | {row['5_action_successes']}/15 | "
            f"{row['5_action_sr_pct']:.1f}% | {row['8_action_successes']}/15 | "
            f"{row['8_action_sr_pct']:.1f}% |"
        )
    (results_dir / "tracker_sequence_results.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return summaries


def self_check() -> None:
    tasks, _ = selected_tasks()
    assert [sum(int(task["sequence_length"]) == n for task in tasks) for n in (5, 8)] == [15, 15]
    assert len({task["task_id"] for task in tasks}) == 30
    print("tracker sequence benchmark self-check passed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracker", choices=TRACKERS)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if sum(bool(value) for value in (args.tracker, args.all, args.aggregate, args.self_check)) != 1:
        parser.error("choose exactly one action")
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    tasks, mapping = selected_tasks()
    if args.limit is not None:
        tasks = tasks[:args.limit]
    if args.self_check:
        self_check()
        return
    if args.aggregate:
        print(json.dumps(aggregate(output_dir), indent=2))
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "running",
        "started_at": dt.datetime.now().astimezone().isoformat(),
        "trackers": list(TRACKERS if args.all else (args.tracker,)),
        "task_ids": [task["task_id"] for task in tasks],
        "length_counts": {
            str(length): sum(int(task["sequence_length"]) == length for task in tasks)
            for length in (5, 8)
        },
        "seed": SEED,
        "serial_only": True,
        "source_hashes": {
            path: sha256(ROOT / path)
            for path in SOURCE_FILES
        },
    }
    write_json(output_dir / "run_manifest.json", manifest)
    lock_path = ROOT / "experiments/main_table/outputs/.serial_benchmark.lock"
    with SerialRunLock(lock_path):
        for tracker_id in (TRACKERS if args.all else (args.tracker,)):
            run_tracker(tracker_id, output_dir, tasks, mapping)
        if args.all and args.limit is None:
            manifest["summaries"] = aggregate(output_dir)
    manifest["status"] = "complete"
    manifest["completed_at"] = dt.datetime.now().astimezone().isoformat()
    write_json(output_dir / "run_manifest.json", manifest)
    write_json(output_dir / "run_status.json", {
        "status": "complete",
        "completed": len(tasks) * len(TRACKERS if args.all else (args.tracker,)),
        "expected": len(tasks) * len(TRACKERS if args.all else (args.tracker,)),
        "updated_at": manifest["completed_at"],
    })


if __name__ == "__main__":
    main()
