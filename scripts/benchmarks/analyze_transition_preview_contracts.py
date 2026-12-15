#!/usr/bin/env python3
"""Audit source-action preview contracts from paired real transition rollouts.

The reference and candidate inputs must contain the same prompt-only CHOREO
tasks.  Boundary metrics are grouped by the action being exited so a runtime
contract can be attached to an action asset rather than to an evaluator task.
Positive metric deltas mean the candidate improved over the reference.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any


METRICS = (
    "delta_q_rad",
    "delta_qdot_rad_s",
    "root_position_jump_m",
    "root_velocity_jump_m_s",
    "contact_state_change_rate",
    "mean_jerk_rad_s3",
    "foot_slip_m_s",
)


def load_choreo(path: Path) -> dict[str, dict[str, Any]]:
    records = (
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    return {
        str(record["task_id"]): record
        for record in records
        if record.get("method") == "choreo"
    }


def attempted_boundaries(record: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {
        int(boundary["boundary_index"]): boundary
        for boundary in record.get("boundaries") or []
        if boundary.get("attempted")
    }


def analyze(
    reference_path: Path,
    candidate_path: Path,
    min_occurrences: int,
    group_by: str = "source",
) -> dict[str, Any]:
    reference = load_choreo(reference_path)
    candidate = load_choreo(candidate_path)
    common_tasks = sorted(set(reference) & set(candidate))
    missing_from_candidate = sorted(set(reference) - set(candidate))
    unexpected_candidate = sorted(set(candidate) - set(reference))

    task_outcomes: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    route_mismatches: list[str] = []
    for task_id in common_tasks:
        old = reference[task_id]
        new = candidate[task_id]
        old_route = list(old.get("action_ids") or old.get("predicted_action_ids") or [])
        new_route = list(new.get("action_ids") or new.get("predicted_action_ids") or [])
        if old_route != new_route:
            route_mismatches.append(task_id)
            continue
        old_success = bool(old.get("sequence_success"))
        new_success = bool(new.get("sequence_success"))
        task_outcomes[task_id] = {
            "sequence_length": int(new.get("sequence_length") or len(new_route)),
            "reference_success": old_success,
            "candidate_success": new_success,
            "recovery": (not old_success) and new_success,
            "regression": old_success and not new_success,
        }
        old_boundaries = attempted_boundaries(old)
        new_boundaries = attempted_boundaries(new)
        for index in sorted(set(old_boundaries) & set(new_boundaries)):
            old_boundary = old_boundaries[index]
            new_boundary = new_boundaries[index]
            action_field = "from_action_id" if group_by == "source" else "to_action_id"
            grouped_action = str(new_boundary.get(action_field) or "")
            if not grouped_action or grouped_action != str(old_boundary.get(action_field) or ""):
                continue
            metric_deltas = {
                metric: float(old_boundary[metric]) - float(new_boundary[metric])
                for metric in METRICS
                if old_boundary.get(metric) is not None and new_boundary.get(metric) is not None
            }
            grouped[grouped_action].append({
                "task_id": task_id,
                "boundary_index": index,
                "to_action_id": str(new_boundary.get("to_action_id") or ""),
                "metric_improvements": metric_deltas,
            })

    primary = (
        "delta_qdot_rad_s",
        "root_velocity_jump_m_s",
        "mean_jerk_rad_s3",
        "foot_slip_m_s",
    )
    source_rows: list[dict[str, Any]] = []
    for grouped_action, occurrences in grouped.items():
        affected_task_ids = sorted({item["task_id"] for item in occurrences})
        regressions = [
            task_id for task_id in affected_task_ids
            if task_outcomes[task_id]["regression"]
        ]
        recoveries = [
            task_id for task_id in affected_task_ids
            if task_outcomes[task_id]["recovery"]
        ]
        metric_summary = {}
        for metric in METRICS:
            values = [
                item["metric_improvements"][metric]
                for item in occurrences
                if metric in item["metric_improvements"]
            ]
            metric_summary[metric] = {
                "paired_boundaries": len(values),
                "mean_improvement": fmean(values) if values else None,
                "total_improvement": sum(values) if values else None,
                "improved_boundaries": sum(value > 0.0 for value in values),
                "regressed_boundaries": sum(value < 0.0 for value in values),
            }
        eligible = (
            len(occurrences) >= min_occurrences
            and not regressions
            and all(metric_summary[metric]["mean_improvement"] > 0.0 for metric in primary)
        )
        source_rows.append({
            "grouped_action_id": grouped_action,
            f"{group_by}_action_id": grouped_action,
            "paired_boundaries": len(occurrences),
            "affected_tasks": len(affected_task_ids),
            "recoveries": recoveries,
            "regressions": regressions,
            "metric_summary": metric_summary,
            "eligible_zero_regression_all_primary_mean_improved": eligible,
            "occurrences": occurrences,
        })

    source_rows.sort(
        key=lambda row: (
            not row["eligible_zero_regression_all_primary_mean_improved"],
            -row["paired_boundaries"],
            row["grouped_action_id"],
        )
    )
    regressions = [task_id for task_id, row in task_outcomes.items() if row["regression"]]
    recoveries = [task_id for task_id, row in task_outcomes.items() if row["recovery"]]
    return {
        "schema_version": 1,
        "reference": str(reference_path),
        "candidate": str(candidate_path),
        "paired_tasks": len(common_tasks),
        "missing_from_candidate": missing_from_candidate,
        "unexpected_candidate": unexpected_candidate,
        "route_mismatches": route_mismatches,
        "task_recoveries": sorted(recoveries),
        "task_regressions": sorted(regressions),
        "eligibility_rule": {
            "minimum_paired_boundaries": min_occurrences,
            "zero_affected_task_success_regressions": True,
            "positive_mean_improvement_required": list(primary),
            "unit_of_selection": f"{group_by}_action_id",
        },
        f"eligible_{group_by}_actions": [
            row["grouped_action_id"] for row in source_rows
            if row["eligible_zero_regression_all_primary_mean_improved"]
        ],
        f"{group_by}_actions": source_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-occurrences", type=int, default=2)
    parser.add_argument("--group-by", choices=("source", "target"), default="source")
    args = parser.parse_args()
    result = analyze(args.reference, args.candidate, args.min_occurrences, args.group_by)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "paired_tasks": result["paired_tasks"],
        "task_regressions": result["task_regressions"],
        "eligible_actions": result[f"eligible_{args.group_by}_actions"],
    }))


if __name__ == "__main__":
    main()
