"""Machine-check the final Table 1 artifacts after aggregation."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/main_table/results"
OUTPUTS = ROOT / "experiments/main_table/outputs"
METHODS = {
    "TextOp": ("textop", ("textop",)),
    "UniAct": ("uniact", ("uniact",)),
    "OMG": ("omg", ("omg",)),
    "ARDY + SONIC": ("ardy_sonic", ("ardy", "sonic")),
    "FRoM-W1": ("from_w1", ("from_w1",)),
    "CHOREO": ("choreo", ()),
}
REQUIRED = (
    "table1_main_results.csv",
    "table1_main_results.md",
    "table1_main_results.tex",
    "table1_confidence_intervals.csv",
    "per_action_results.csv",
    "per_sequence_results.csv",
    "failure_breakdown.csv",
    "baseline_readiness.json",
    "gpu_readiness.json",
    "parallel_execution_report.json",
    "experiment_summary.md",
)


def jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    checks: dict[str, bool] = {}
    formal = json.loads(
        (RESULTS / "formal_execution_status.json").read_text(encoding="utf-8")
    )
    rows = jsonl(OUTPUTS / "choreo/raw_trials.jsonl")
    checks["formal_status_complete"] = formal["status"] == "complete"
    checks["raw_trials_500"] = len(rows) == 500
    checks["unique_trial_keys"] = len({row["trial_key"] for row in rows}) == 500
    checks["length_counts"] = {
        length: sum(row["sequence_length"] == length for row in rows)
        for length in (1, 2, 3, 5, 8)
    } == {1: 100, 2: 100, 3: 100, 5: 100, 8: 100}
    checks["switch_attempts_1400"] = (
        sum(len(row["switch_successes"]) for row in rows) == 1400
    )
    checks["all_required_raw_fields"] = all(
        {
            "prompt",
            "seed",
            "gold_action_ids",
            "predicted_action_ids",
            "executed_action_ids",
            "failure_category",
            "worker_id",
            "gpu_id",
        }
        <= set(row)
        for row in rows
    )
    checks["successful_and_failed_preserved"] = (
        any(row["e2e_success"] for row in rows)
        and any(not row["e2e_success"] for row in rows)
    )
    checks["required_outputs"] = all((RESULTS / name).is_file() for name in REQUIRED)

    with (RESULTS / "table1_main_results.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        table = list(csv.DictReader(stream))
    checks["six_table_rows"] = len(table) == 6
    numeric_methods = {
        row["Method"]
        for row in table
        if all(value != "N/A" for key, value in row.items() if key != "Method")
    }
    checks["rows_are_numeric_or_na"] = all(
        len({value == "N/A" for key, value in row.items() if key != "Method"}) == 1
        for row in table
    )
    checks["textop_na"] = "TextOp" not in numeric_methods
    checks["choreo_numeric"] = all(
        value != "N/A" for key, value in table[-1].items() if key != "Method"
    )
    checks["numeric_methods_have_500_trials"] = all(
        len(jsonl(OUTPUTS / METHODS[display][0] / "raw_trials.jsonl")) == 500
        for display in numeric_methods
    )

    readiness = json.loads(
        (RESULTS / "baseline_readiness.json").read_text(encoding="utf-8")
    )
    checks["baseline_outcomes_supported"] = all(
        display in numeric_methods
        or all(readiness[key]["blocking_reasons"] for key in readiness_keys)
        for display, (_, readiness_keys) in METHODS.items()
        if display != "CHOREO"
    )
    checks["six_official_manifests"] = len(
        list((RESULTS / "baseline_manifests").glob("*.json"))
    ) == 6
    parallel = json.loads(
        (RESULTS / "parallel_execution_report.json").read_text(encoding="utf-8")
    )
    checks["one_benchmark_worker"] = (
        parallel["max_parallel_benchmark_workers"] == 1
        and parallel["concurrent_method_combinations"] == []
    )
    event_maps = {}
    for display in numeric_methods:
        method = METHODS[display][0]
        trial_keys = {
            row["trial_key"] for row in jsonl(OUTPUTS / method / "raw_trials.jsonl")
        }
        event_maps[method] = {}
        for path in (OUTPUTS / method / "workers").rglob("method_events.jsonl"):
            for event in jsonl(path):
                if event["trial_key"] in trial_keys:
                    event_maps[method].setdefault(event["trial_key"], event)
    checks["method_log_for_every_trial"] = all(
        len(event_maps[METHODS[display][0]]) == 500 for display in numeric_methods
    )
    checks["zero_test_time_updates"] = all(
        event["method_log"].get("test_time_gradient_updates") == 0
        for events in event_maps.values()
        for event in events.values()
    )
    choreo_events = event_maps["choreo"]
    checks["temperature_zero_cache_audited"] = any(
        event["method_log"].get("planner_cache_hit") is True
        for event in choreo_events.values()
    )

    report = {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "passed": sum(checks.values()),
        "total": len(checks),
    }
    (RESULTS / "acceptance_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Table 1 Acceptance Report",
        "",
        f"Status: **{report['status']}** ({report['passed']}/{report['total']})",
        "",
        *[
            f"- [{'x' if passed else ' '}] `{name}`"
            for name, passed in checks.items()
        ],
    ]
    (RESULTS / "acceptance_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
