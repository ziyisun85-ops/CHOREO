"""Validate one baseline's 10-trial common-interface smoke output."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FATAL = {"integration_unavailable", "runtime_failure", "resource_failure"}
FAILURES = FATAL | {"unsupported_instruction", "semantic_failure", "physical_failure"}


def jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(256 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worker-id", default="smoke-s000")
    parser.add_argument("--expected-trials", type=int, default=10)
    parser.add_argument("--observed-total-gpu-peak-mib", type=int)
    parser.add_argument("--background-gpu-mib", type=int, default=0)
    args = parser.parse_args()
    if args.expected_trials < 5 or args.expected_trials % 5:
        raise ValueError("--expected-trials must be a positive multiple of 5")
    per_length = args.expected_trials // 5
    expected_switches = per_length * (1 + 2 + 4 + 7)

    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    worker = output_dir / "workers" / args.worker_id
    raw_path = worker / "raw_trials.jsonl"
    rows = jsonl(raw_path)
    events = jsonl(worker / "method_events.jsonl")
    required = set(json.loads(
        (ROOT / "experiments/main_table/schemas/raw_trial.schema.json").read_text(
            encoding="utf-8"
        )
    )["required"])
    categories = collections.Counter(row["failure_category"] or "success" for row in rows)
    formal = args.expected_trials > 10
    row_keys = {row["trial_key"] for row in rows}
    event_keys = [event["trial_key"] for event in events]

    def asset_exists(asset: str) -> bool:
        return (ROOT / asset).is_file() or (ROOT / "assets/actions/skills" / asset).is_dir()

    checks = {
        "expected_trials": len(rows) == args.expected_trials,
        "balanced_lengths": collections.Counter(
            int(row["sequence_length"]) for row in rows
        ) == {length: per_length for length in (1, 2, 3, 5, 8)},
        "unique_trial_keys": len({row["trial_key"] for row in rows}) == args.expected_trials,
        "exact_raw_schema": all(set(row) == required for row in rows),
        "method_matches": all(row["method"] == args.method for row in rows),
        "failures_valid": all(
            row["failure_category"] is None or row["failure_category"] in FAILURES
            for row in rows
        ) and (formal or not (set(categories) & FATAL)),
        "outcomes_consistent": all(
            (not row["physical_success"] or row["finite_state"])
            and bool(row["semantic_success"])
            == (row["predicted_action_ids"] == row["gold_action_ids"])
            and bool(row["e2e_success"])
            == (bool(row["semantic_success"]) and bool(row["physical_success"]))
            for row in rows
        ),
        "expected_switch_attempts": sum(
            len(row["switch_successes"]) for row in rows
        ) == expected_switches,
        "method_logs_valid": len(event_keys) == len(set(event_keys))
        and set(event_keys) <= row_keys
        and (formal or set(event_keys) == row_keys),
        "zero_test_time_updates": all(
            event["method_log"].get("test_time_gradient_updates") == 0
            for event in events
        ),
        "generated_assets_exist": all(
            (not row["physical_success"] or row["asset_ids"])
            and all(asset_exists(asset) for asset in row["asset_ids"])
            for row in rows
        ),
        "empty_exception_log": (worker / "stderr.log").stat().st_size == 0,
    }
    result = {
        "status": "passed" if all(checks.values()) else "failed",
        "method": args.method,
        "checks": checks,
        "failure_categories": dict(sorted(categories.items())),
        "semantic_sr": sum(row["semantic_success"] for row in rows) / len(rows),
        "physical_sr": sum(row["physical_success"] for row in rows) / len(rows),
        "e2e_sr": sum(row["e2e_success"] for row in rows) / len(rows),
        "fall_rate": sum(row["fall"] for row in rows) / len(rows),
        "wall_time_s": sum(float(row["wall_time_s"]) for row in rows),
        "raw_trials": str(raw_path.relative_to(ROOT)).replace("\\", "/"),
        "raw_trials_sha256": sha256(raw_path),
        "observed_total_gpu_peak_mib": args.observed_total_gpu_peak_mib,
        "background_gpu_mib": args.background_gpu_mib,
        "observed_incremental_gpu_peak_mib": (
            args.observed_total_gpu_peak_mib - args.background_gpu_mib
            if args.observed_total_gpu_peak_mib is not None
            else None
        ),
        "max_parallel_workers": 1,
        "expected_trials": args.expected_trials,
    }
    suffix = "adapter" if args.expected_trials == 10 else "formal"
    output = ROOT / f"experiments/main_table/results/{args.method}_{suffix}_validation.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
