#!/usr/bin/env python
"""Reconcile the 8-tracker selection-rule SSR with the executed Full CHOREO SSR.

The A-part tables answer "what would the 8-tracker pool score?" against the
frozen fixed-trial lookup table.  Part A's Full CHOREO number (72.15 %) counts
runtime refusals (assignment_reject / resource) as failures, while the rule
number (88.15 %) lets the rule pick a tracker the runtime never executed.
This script separates the two populations trial by trial:

  actual attempted   status == completed (1,635 of 2,000)
  runtime refused    status == blocked (365 = 305 assignment_reject + 60 resource)

and reports the rule outcome on each.  No simulation is started.
"""
from pathlib import Path
import json

import numpy as np

from analyze_assignment_rules import (
    Data,
    LENGTHS,
    SEEDS,
    build_records,
    category_priors,
    choose,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "outputs/outline_prepared_20261102_v4"
DEFAULT_OUT = ROOT / "outputs/log_analysis_20261110_v1/reconciliation.json"


def bootstrap_shared(table, iterations=2000, seed=20261022):
    """Paired (rule - actual) delta on shared completed trials.

    Resampling is clustered by sequence and stratified by sequence length; a
    sampled sequence contributes every shared trial it has (some seeds can be
    blocked), so the denominator follows each resample.
    """
    by_task = {}
    length_by_task = {}
    for row in table:
        length_by_task[row["task_id"]] = row["length"]
        if row["actual_status"] != "completed":
            continue
        by_task.setdefault(row["task_id"], []).append(
            row["rule_success"] - row["actual_success"]
        )
    strata = []
    for length in LENGTHS:
        ids = [task for task in by_task if length_by_task[task] == length]
        if ids:
            strata.append(ids)
    diffs = np.array([d for task_rows in by_task.values() for d in task_rows],
                     dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.empty(iterations)
    for k in range(iterations):
        picked_tasks = [task for ids_ in strata
                        for task in rng.choice(ids_, len(ids_), replace=True)]
        values = [d for task in picked_tasks for d in by_task[task]]
        draws[k] = float(np.mean(values)) * 100.0
    return {
        "shared_trials": int(len(diffs)),
        "shared_sequences": int(len(by_task)),
        "delta_pp": float(diffs.mean() * 100.0),
        "ci95_pp": [float(x) for x in np.quantile(draws, [0.025, 0.975])],
        "seed": seed,
        "iterations": iterations,
        "stratified_by_length": True,
        "clustered_by_sequence": True,
        "paired": True,
    }


def main():
    data = Data(DEFAULT_DATA)
    assets = sorted(data.group0["skills"])
    categories = {a: data.group0["skills"][a]["category"] for a in assets}
    rows = {
        (a, t): [r for r in data.validation[(a, t)] if r["group"] == 0]
        for a in assets for t in data.trackers
    }
    records = build_records(rows, assets, data.trackers)
    priors = category_priors(records, categories)

    table = []
    picks = {}
    for task_id, task in data.tasks.items():
        asset_ids = data.task_assets(task_id)
        for seed in SEEDS:
            actual = data.adaptive[(task_id, seed)]
            pick = (
                None
                if asset_ids is None
                else choose("choreo", asset_ids, data.pool, records, priors, categories)
            )
            picks[(task_id, seed)] = pick
            rule_success = bool(
                pick is not None
                and data.fixed.get((task_id, pick, seed), False)
            )
            table.append({
                "task_id": task_id,
                "length": int(task["sequence_length"]),
                "seed": seed,
                "pick": pick,
                "rule_success": rule_success,
                "actual_status": actual["status"],
                "actual_success": bool(actual["success"]),
                "actual_failure_category": actual.get("failure_category"),
                "actual_reject": bool(actual.get("reject")),
            })

    rule_total = sum(r["rule_success"] for r in table)
    actual_total = sum(r["actual_success"] for r in table)
    blocked = [r for r in table if r["actual_status"] != "completed"]
    completed = [r for r in table if r["actual_status"] == "completed"]
    by_block = {}
    for row in blocked:
        key = row["actual_failure_category"] or "unknown"
        bucket = by_block.setdefault(key, {"trials": 0, "rule_successes": 0,
                                           "actual_successes": 0})
        bucket["trials"] += 1
        bucket["rule_successes"] += int(row["rule_success"])
        bucket["actual_successes"] += int(row["actual_success"])

    no_tracker_tasks = sorted({
        r["task_id"] for r in table if r["pick"] is None
    })
    no_tracker_rows = [r for r in table if r["pick"] is None]

    per_length = {}
    for length in LENGTHS:
        sub = [r for r in table if r["length"] == length]
        shared = [r for r in sub if r["actual_status"] == "completed"]
        per_length[str(length)] = {
            "trials": len(sub),
            "rule_successes": sum(r["rule_success"] for r in sub),
            "actual_successes": sum(r["actual_success"] for r in sub),
            "shared_trials": len(shared),
            "rule_successes_shared": sum(r["rule_success"] for r in shared),
            "actual_successes_shared": sum(r["actual_success"] for r in shared),
        }

    payload = {
        "scope": "8-tracker CHOREO rule vs executed Full CHOREO on the same "
                 "2,000 test trials (400 sequences x 5 seeds)",
        "samples": {
            "trials": len(table),
            "completed": len(completed),
            "blocked": len(blocked),
            "sequences": len(data.tasks),
            "seeds": SEEDS,
            "pool": data.pool,
        },
        "totals": {
            "rule_successes": rule_total,
            "rule_ssr_percent": 100.0 * rule_total / len(table),
            "actual_successes": actual_total,
            "actual_ssr_percent": 100.0 * actual_total / len(table),
            "gap_successes": rule_total - actual_total,
            "gap_pp": 100.0 * (rule_total - actual_total) / len(table),
        },
        "blocked_breakdown": by_block,
        "off_policy_component": {
            "trials": len(blocked),
            "rule_successes_on_blocked": sum(r["rule_success"] for r in blocked),
            "note": "successes the 8-pool rule would score on trials the "
                    "runtime refused to attempt",
        },
        "shared_component": {
            "trials": len(completed),
            "rule_successes": sum(r["rule_success"] for r in completed),
            "rule_ssr_percent": 100.0 * sum(r["rule_success"] for r in completed) / len(completed),
            "actual_successes": sum(r["actual_success"] for r in completed),
            "actual_ssr_percent": 100.0 * sum(r["actual_success"] for r in completed) / len(completed),
            "gap_successes": sum(r["rule_success"] - r["actual_success"] for r in completed),
        },
        "decomposition_check": {
            "off_policy_plus_shared": (
                sum(r["rule_success"] for r in blocked)
                + sum(r["rule_success"] - r["actual_success"] for r in completed)
            ),
            "total_gap": rule_total - actual_total,
        },
        "paired_shared_bootstrap": bootstrap_shared(table),
        "by_length": per_length,
        "sequences_without_available_tracker": {
            "tasks": no_tracker_tasks,
            "trials": len(no_tracker_rows),
            "rule_successes": sum(r["rule_success"] for r in no_tracker_rows),
            "actual_successes": sum(r["actual_success"] for r in no_tracker_rows),
            "actual_status": {
                status: sum(1 for r in no_tracker_rows if r["actual_status"] == status)
                for status in sorted({r["actual_status"] for r in no_tracker_rows})
            },
        },
        "provenance": {
            "script": "scripts/tools/analyze_assignment_reconciliation.py",
            "data_dir": str(DEFAULT_DATA),
            "fixed_logs": str(DEFAULT_DATA / "episodes/fixed"),
            "adaptive_logs": str(DEFAULT_DATA / "episodes/adaptive"),
            "validation_logs": str(DEFAULT_DATA / "episodes/validation"),
        },
    }
    DEFAULT_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
