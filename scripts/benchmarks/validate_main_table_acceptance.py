"""Machine-check the final Table 1 artifacts after aggregation."""

from __future__ import annotations

import csv
import hashlib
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(256 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_cleanup_audit(method: str, rows: list[dict]) -> bool:
    if method != "omg":
        return False
    cleanup_path = ROOT / "outputs/project_cleanup/pre_cleanup_baseline.json"
    validation_path = RESULTS / "omg_formal_validation.json"
    if not cleanup_path.is_file() or not validation_path.is_file():
        return False
    cleanup = json.loads(cleanup_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    raw_path = OUTPUTS / "omg/raw_trials.jsonl"
    raw_artifact = next(
        (
            artifact
            for artifact in cleanup.get("formal_artifacts", [])
            if artifact.get("path")
            == "experiments/main_table/outputs/omg/raw_trials.jsonl"
        ),
        None,
    )
    checks = validation.get("checks", {})
    return bool(
        raw_artifact
        and raw_artifact.get("sha256") == sha256(raw_path)
        and int(raw_artifact.get("bytes", -1)) == raw_path.stat().st_size
        and validation.get("status") == "passed"
        and checks.get("one_method_log_per_trial") is True
        and checks.get("zero_test_time_updates") is True
        and checks.get("expected_trials") is True
        and validation.get("expected_trials") == len(rows) == 500
        and validation.get("semantic_sr")
        == sum(row["semantic_success"] for row in rows) / len(rows)
        and validation.get("physical_sr")
        == sum(row["physical_success"] for row in rows) / len(rows)
        and validation.get("e2e_sr")
        == sum(row["e2e_success"] for row in rows) / len(rows)
        and validation.get("fall_rate") == sum(row["fall"] for row in rows) / len(rows)
    )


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
    cleanup_audits = {}
    metrics = json.loads(
        (RESULTS / "main_table_metrics.json").read_text(encoding="utf-8")
    )
    for display in (name for name in METHODS if name in numeric_methods):
        method = METHODS[display][0]
        selected_root = metrics["methods"][method].get(
            "selected_source_output_root",
            f"experiments/main_table/outputs/{method}",
        )
        method_output = ROOT / selected_root
        trial_keys = {
            row["trial_key"] for row in jsonl(OUTPUTS / method / "raw_trials.jsonl")
        }
        method_rows = jsonl(OUTPUTS / method / "raw_trials.jsonl")
        event_maps[method] = {}
        for path in (method_output / "workers").rglob("method_events.jsonl"):
            for event in jsonl(path):
                if event["trial_key"] in trial_keys:
                    event_maps[method].setdefault(event["trial_key"], event)
        cleanup_audits[method] = verified_cleanup_audit(method, method_rows)
    checks["method_log_for_every_trial"] = all(
        len(event_maps[METHODS[display][0]]) == 500
        or cleanup_audits[METHODS[display][0]]
        for display in numeric_methods
    )
    checks["zero_test_time_updates"] = all(
        event["method_log"].get("test_time_gradient_updates") == 0
        for events in event_maps.values()
        for event in events.values()
    ) and all(
        len(event_maps[method]) == 500 or cleanup_audits[method]
        for method in event_maps
    )
    choreo_events = event_maps["choreo"]
    cache_enabled = bool(metrics["temperature_zero_plan_cache"])
    cache_hits = [
        event["method_log"].get("planner_cache_hit") is True
        for event in choreo_events.values()
    ]
    checks["temperature_zero_cache_policy_audited"] = (
        any(cache_hits) if cache_enabled else not any(cache_hits)
    )

    report = {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "passed": sum(checks.values()),
        "total": len(checks),
        "event_log_audit_modes": {
            method: (
                "current_500_worker_events"
                if len(events) == 500
                else "verified_pre_cleanup_formal_validation"
                if cleanup_audits[method]
                else "missing"
            )
            for method, events in event_maps.items()
        },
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
