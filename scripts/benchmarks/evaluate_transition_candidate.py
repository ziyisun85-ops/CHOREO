#!/usr/bin/env python3
"""Audit a prompt-only CHOREO transition candidate against preserved outcomes."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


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


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def summarize(reference: Path, candidate: Path) -> dict[str, Any]:
    old = {
        row["task_id"]: row
        for row in load(reference)
        if row.get("method") == "choreo"
    }
    new = {row["task_id"]: row for row in load(candidate) if row.get("method") == "choreo"}
    selection_path = candidate.parent / "selection_manifest.json"
    selection = (
        json.loads(selection_path.read_text(encoding="utf-8"))
        if selection_path.is_file()
        else None
    )
    expected_ids = (
        set(str(task_id) for task_id in selection.get("task_ids") or [])
        if selection is not None
        else set(old)
    )
    unknown_expected = sorted(expected_ids - set(old))
    common = sorted(expected_ids & set(old) & set(new))
    new_common = [new[task_id] for task_id in common]
    route_mismatches = [
        task_id for task_id in common
        if list(old[task_id].get("action_ids") or [])
        != list(new[task_id].get("predicted_action_ids") or [])
    ]
    recoveries = [
        task_id for task_id in common
        if not old[task_id].get("sequence_success") and new[task_id].get("sequence_success")
    ]
    regressions = [
        task_id for task_id in common
        if old[task_id].get("sequence_success") and not new[task_id].get("sequence_success")
    ]
    boundaries = [
        boundary for row in new_common
        for boundary in row.get("boundaries") or []
        if boundary.get("attempted")
    ]
    failures = Counter(
        str(row.get("failure_category") or "success") for row in new_common
    )
    metrics = {
        metric: statistics.fmean(
            float(boundary[metric]) for boundary in boundaries
            if boundary.get(metric) is not None
        )
        for metric in METRICS
    }
    by_length = {}
    for length in (2, 3, 5, 8):
        task_ids = [task_id for task_id in common if int(new[task_id]["sequence_length"]) == length]
        by_length[str(length)] = {
            "tasks": len(task_ids),
            "reference_successes": sum(bool(old[task_id].get("sequence_success")) for task_id in task_ids),
            "candidate_successes": sum(bool(new[task_id].get("sequence_success")) for task_id in task_ids),
            "recoveries": sum(task_id in recoveries for task_id in task_ids),
            "regressions": sum(task_id in regressions for task_id in task_ids),
        }
    gates = {
        "all_candidate_records_present": (
            not unknown_expected
            and set(new) == expected_ids
            and len(common) == len(expected_ids)
        ),
        "prompt_route_matches_preserved_route": not route_mismatches,
        "zero_resource_failures": failures["resource_failure"] == 0,
        "zero_runtime_failures": failures["runtime_failure"] == 0,
        "net_success_improvement": len(recoveries) > len(regressions),
        "zero_success_regressions": not regressions,
    }
    return {
        "reference": str(reference),
        "candidate": str(candidate),
        "selection_manifest": str(selection_path) if selection is not None else None,
        "expected_tasks": len(expected_ids),
        "unknown_expected_task_ids": unknown_expected,
        "paired_tasks": len(common),
        "reference_successes": sum(bool(old[task_id].get("sequence_success")) for task_id in common),
        "candidate_successes": sum(bool(new[task_id].get("sequence_success")) for task_id in common),
        "recoveries": recoveries,
        "regressions": regressions,
        "route_mismatches": route_mismatches,
        "failure_categories": dict(sorted(failures.items())),
        "by_length": by_length,
        "candidate_metrics_actual_seam_v3": metrics,
        "gates": gates,
        "promote_to_full_run": all(gates.values()),
        "metric_comparison_note": (
            "Reference outcomes use the preserved v7 protocol. Its boundary metrics are not "
            "compared because v7 measured maxima inside bridges; only the candidate uses actual_seam_v3."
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
    print(json.dumps({"output": str(args.output), "promote": report["promote_to_full_run"]}))


if __name__ == "__main__":
    main()
