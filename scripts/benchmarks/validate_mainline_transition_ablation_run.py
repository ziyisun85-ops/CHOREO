#!/usr/bin/env python3
"""Validate a complete five-method transition ablation anchored to final_93p8_v1."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "final_93p8_transition_ablation_v1"
METHODS = ("direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching", "choreo")
LENGTH_COUNTS = {2: 100, 3: 100, 5: 100, 8: 100}
TASK_MANIFEST = ROOT / "experiments/transition/config/fair_transition_tasks_400.json"
FINAL_CONFIG = ROOT / "experiments/transition/config/final_93p8_v1.yaml"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def frozen_task_ids() -> list[str]:
    payload = read_json(TASK_MANIFEST)
    if payload.get("selection") != "all_frozen_multiaction_tasks":
        raise ValueError("unexpected transition-ablation task selector")
    task_ids: list[str] = []
    counts: Counter[int] = Counter()
    for length in sorted(LENGTH_COUNTS):
        source = ROOT / f"experiments/main_table/data/sequence_{length}_prompts.jsonl"
        rows = read_jsonl(source)
        task_ids.extend(str(row["task_id"]) for row in rows)
        counts.update(int(row["sequence_length"]) for row in rows)
    if (
        int(payload.get("task_count", -1)) != 400
        or counts != Counter(LENGTH_COUNTS)
        or len(task_ids) != 400
    ):
        raise ValueError("frozen transition-ablation task bank is malformed")
    return task_ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    raw_path = output_dir / "raw_trials.jsonl"
    manifest_path = output_dir / "run_manifest.json"
    status_path = output_dir / "run_status.json"
    selection_path = output_dir / "selection_manifest.json"
    required = (raw_path, manifest_path, status_path, selection_path)
    missing = [f"missing required file: {path}" for path in required if not path.is_file()]
    if missing:
        raise SystemExit("\n".join(missing))

    rows = read_jsonl(raw_path)
    manifest = read_json(manifest_path)
    status = read_json(status_path)
    selection = read_json(selection_path)
    task_ids = frozen_task_ids()
    expected_keys = {
        f"{method}|{task_id}|20260726" for method in METHODS for task_id in task_ids
    }
    errors: list[str] = []
    if selection.get("source") != str(TASK_MANIFEST.relative_to(ROOT)):
        errors.append("selection manifest does not name the frozen 400-task manifest")
    if list(selection.get("task_ids") or []) != task_ids:
        errors.append("selection manifest task order differs from the frozen 400-task bank")
    trial_keys = [str(row.get("trial_key")) for row in rows]
    if len(rows) != 2000 or set(trial_keys) != expected_keys or len(set(trial_keys)) != 2000:
        errors.append("raw records are not exactly 400 frozen tasks x five methods")
    counts = Counter((row.get("method"), int(row.get("sequence_length", 0))) for row in rows)
    expected_counts = {
        (method, length): count for method in METHODS for length, count in LENGTH_COUNTS.items()
    }
    if counts != expected_counts:
        errors.append(f"method/length distribution mismatch: {dict(counts)}")

    assets_by_task: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for row in rows:
        assets_by_task[str(row.get("task_id"))].add(tuple(row.get("frozen_asset_ids") or []))
        contract = {
            "protocol": row.get("protocol"),
            "execution_device": row.get("execution_device"),
            "persistent_fall_frames": row.get("persistent_fall_frames"),
            "tracker_aware": row.get("tracker_aware"),
            "recovery_executable": row.get("recovery_executable"),
        }
        if contract != {
            "protocol": PROTOCOL,
            "execution_device": "cuda:1",
            "persistent_fall_frames": 25,
            "tracker_aware": False,
            "recovery_executable": False,
        }:
            errors.append(f"contract mismatch: {row.get('trial_key')}")
        if int(row.get("live_planner_calls", -1)) != 0 or int(row.get("test_time_gradient_updates", -1)) != 0:
            errors.append(f"online update/planner violation: {row.get('trial_key')}")
        if any(tracker != "gmt_g1" for tracker in row.get("actual_tracker_path") or []):
            errors.append(f"non-GMT tracker: {row.get('trial_key')}")
        if int(row.get("actual_switch_count", 0) or 0) != 0:
            errors.append(f"tracker switch: {row.get('trial_key')}")
    if [task_id for task_id, assets in assets_by_task.items() if len(assets) != 1]:
        errors.append("frozen asset map differs across methods")

    if manifest.get("status") != "complete" or int(manifest.get("episodes", 0)) != 2000:
        errors.append("manifest is not complete at 2000 episodes")
    if int(manifest.get("expected_episodes", 0)) != 2000:
        errors.append("manifest expected episode count is not 2000")
    if status.get("status") != "complete" or int(status.get("completed", 0)) != 2000:
        errors.append("run status is not complete at 2000 episodes")
    if manifest.get("protocol") != PROTOCOL or manifest.get("methods") != list(METHODS):
        errors.append("manifest protocol or method order mismatch")
    if manifest.get("final_profile_config") != str(FINAL_CONFIG.relative_to(ROOT)):
        errors.append("run does not use the frozen final_93p8_v1 profile")
    if set((manifest.get("future_reference_end_behaviors_by_method") or {}).values()) != {"wrap"}:
        errors.append("global mainline future-reference contract mismatch")
    if not manifest.get("identical_assets_across_methods"):
        errors.append("manifest does not certify identical assets across methods")
    if str(TASK_MANIFEST.relative_to(ROOT)) not in dict(manifest.get("input_hashes") or {}):
        errors.append("frozen 400-task manifest is missing from input hashes")
    for relative, digest in dict(manifest.get("input_hashes") or {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != digest:
            errors.append(f"input hash failure: {relative}")

    report = {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "status": "passed" if not errors else "failed",
        "records": len(rows),
        "unique_trial_keys": len(set(trial_keys)),
        "raw_sha256": sha256(raw_path),
        "errors": errors,
    }
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "mainline_transition_ablation_validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if errors:
        raise SystemExit("\n".join(errors))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
