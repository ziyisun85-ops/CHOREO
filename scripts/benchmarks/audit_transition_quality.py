#!/usr/bin/env python3
"""Compare transition quality without mixing truncated failures with full runs."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


METRICS = (
    "delta_q_rad",
    "delta_qdot_rad_s",
    "root_position_jump_m",
    "root_velocity_jump_m_s",
    "contact_state_change_rate",
    "mean_jerk_rad_s3",
    "foot_slip_m_s",
    "switch_latency_s",
)
CONTINUITY_METRICS = METRICS[:5]
PHYSICAL_STABILITY_METRICS = ("mean_jerk_rad_s3", "foot_slip_m_s")


def load_unique(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        row = json.loads(line)
        if row.get("method") != "choreo":
            continue
        task_id = str(row["task_id"])
        if task_id in rows:
            raise ValueError(f"duplicate CHOREO task {task_id} at {path}:{line_number}")
        rows[task_id] = row
    return rows


def expected_ids(candidate_path: Path, candidate: dict[str, dict[str, Any]]) -> set[str]:
    manifest_path = candidate_path.parent / "selection_manifest.json"
    if not manifest_path.is_file():
        return set(candidate)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {str(task_id) for task_id in manifest.get("task_ids") or []}


def boundary_key(boundary: dict[str, Any]) -> tuple[int, str, str]:
    return (
        int(boundary["boundary_index"]),
        str(boundary.get("from_action_id") or ""),
        str(boundary.get("to_action_id") or ""),
    )


def attempted_boundaries(row: dict[str, Any]) -> dict[tuple[int, str, str], dict[str, Any]]:
    return {
        boundary_key(boundary): boundary
        for boundary in row.get("boundaries") or []
        if boundary.get("attempted")
    }


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def metric_summary(
    task_ids: Iterable[str],
    reference: dict[str, dict[str, Any]],
    candidate: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    paired: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    reference_only = candidate_only = 0
    for task_id in sorted(task_ids):
        old = attempted_boundaries(reference[task_id])
        new = attempted_boundaries(candidate[task_id])
        common = sorted(set(old) & set(new))
        paired[task_id] = [(old[key], new[key]) for key in common]
        reference_only += len(set(old) - set(new))
        candidate_only += len(set(new) - set(old))

    metrics: dict[str, Any] = {}
    for metric in METRICS:
        old_values: list[float] = []
        new_values: list[float] = []
        task_changes: list[float] = []
        for pairs in paired.values():
            usable = [
                (float(old[metric]), float(new[metric]))
                for old, new in pairs
                if old.get(metric) is not None and new.get(metric) is not None
            ]
            if not usable:
                continue
            old_task = [old for old, _ in usable]
            new_task = [new for _, new in usable]
            old_values.extend(old_task)
            new_values.extend(new_task)
            task_changes.append(statistics.fmean(new_task) - statistics.fmean(old_task))
        old_mean = mean(old_values)
        new_mean = mean(new_values)
        change = None if old_mean is None or new_mean is None else new_mean - old_mean
        metrics[metric] = {
            "paired_tasks": len(task_changes),
            "paired_boundaries": len(old_values),
            "reference_mean": old_mean,
            "candidate_mean": new_mean,
            "candidate_minus_reference": change,
            "relative_change_percent": (
                None
                if change is None or old_mean == 0.0
                else 100.0 * change / old_mean
            ),
            "task_mean_change": mean(task_changes),
            "candidate_lower_is_better": (
                bool(task_changes) and statistics.fmean(task_changes) < 0.0
            ),
            "candidate_non_worse": (
                bool(task_changes) and statistics.fmean(task_changes) <= 0.0
            ),
            "boundary_weighted_candidate_non_worse": (
                change is not None and change <= 0.0
            ),
        }
    return {
        "tasks": len(list(task_ids)),
        "common_measured_boundaries": sum(len(items) for items in paired.values()),
        "reference_only_boundaries": reference_only,
        "candidate_only_boundaries": candidate_only,
        "metrics": metrics,
    }


def all_non_worse(summary: dict[str, Any], metrics: Iterable[str]) -> bool:
    return all(bool(summary["metrics"][metric]["candidate_non_worse"]) for metric in metrics)


def summarize(reference_path: Path, candidate_path: Path) -> dict[str, Any]:
    reference = load_unique(reference_path)
    candidate = load_unique(candidate_path)
    expected = expected_ids(candidate_path, candidate)
    paired_ids = sorted(expected & set(reference) & set(candidate))
    missing_candidate = sorted(expected - set(candidate))
    unknown_reference = sorted(expected - set(reference))
    route_mismatches = [
        task_id
        for task_id in paired_ids
        if list(reference[task_id].get("action_ids") or [])
        != list(candidate[task_id].get("predicted_action_ids") or candidate[task_id].get("action_ids") or [])
    ]
    recoveries = [
        task_id
        for task_id in paired_ids
        if not reference[task_id].get("sequence_success")
        and candidate[task_id].get("sequence_success")
    ]
    regressions = [
        task_id
        for task_id in paired_ids
        if reference[task_id].get("sequence_success")
        and not candidate[task_id].get("sequence_success")
    ]
    both_success = [
        task_id
        for task_id in paired_ids
        if reference[task_id].get("sequence_success")
        and candidate[task_id].get("sequence_success")
    ]
    all_common = metric_summary(paired_ids, reference, candidate)
    both_success_summary = metric_summary(both_success, reference, candidate)
    recovered_summary = metric_summary(recoveries, reference, candidate)
    protocols = {
        str(row.get("metric_protocol") or "")
        for task_id in paired_ids
        for row in (reference[task_id], candidate[task_id])
    }
    fall_changes = Counter()
    for task_id in paired_ids:
        old = bool(reference[task_id].get("fall"))
        new = bool(candidate[task_id].get("fall"))
        if old and not new:
            fall_changes["falls_removed"] += 1
        elif new and not old:
            fall_changes["falls_added"] += 1
    gates = {
        "all_candidate_records_present": not missing_candidate and set(candidate) == expected,
        "all_expected_tasks_have_reference": not unknown_reference,
        "route_preserved": not route_mismatches,
        "single_shared_metric_protocol": len(protocols) == 1 and "" not in protocols,
        "zero_success_regressions": not regressions,
        "zero_fall_regressions": fall_changes["falls_added"] == 0,
        "fall_rate_not_worse": fall_changes["falls_added"] <= fall_changes["falls_removed"],
        "both_success_continuity_non_worse": (
            bool(both_success)
            and all_non_worse(both_success_summary, CONTINUITY_METRICS)
        ),
        "both_success_physical_stability_non_worse": (
            bool(both_success)
            and all_non_worse(both_success_summary, PHYSICAL_STABILITY_METRICS)
        ),
        "both_success_latency_non_worse": (
            bool(both_success)
            and all_non_worse(both_success_summary, ("switch_latency_s",))
        ),
    }
    return {
        "reference": str(reference_path),
        "candidate": str(candidate_path),
        "expected_tasks": len(expected),
        "paired_tasks": len(paired_ids),
        "missing_candidate_task_ids": missing_candidate,
        "unknown_reference_task_ids": unknown_reference,
        "metric_protocols": sorted(protocols),
        "reference_successes": sum(bool(reference[task_id].get("sequence_success")) for task_id in paired_ids),
        "candidate_successes": sum(bool(candidate[task_id].get("sequence_success")) for task_id in paired_ids),
        "recoveries": recoveries,
        "regressions": regressions,
        "both_success_task_ids": both_success,
        "route_mismatches": route_mismatches,
        "fall_changes": dict(fall_changes),
        "strata": {
            "all_common_attempted_boundaries": all_common,
            "both_success_tasks": both_success_summary,
            "recovered_tasks": recovered_summary,
        },
        "gates": gates,
        "quality_promotable": all(gates.values()),
        "interpretation": (
            "The promotable gate is deliberately strict: no success/fall/route regression, "
            "and every continuity, physical-stability, and latency mean must be non-worse "
            "on tasks completed by both versions. Recovered-task metrics are reported "
            "separately so early-truncated failures cannot look artificially smoother."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.reference, args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "quality_promotable": report["quality_promotable"]}))


if __name__ == "__main__":
    main()
