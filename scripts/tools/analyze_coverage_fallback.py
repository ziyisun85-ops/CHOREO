#!/usr/bin/env python
"""Coverage-first fallback for the blocked assignment trials (offline replay).

The frozen run executes 1,635 of 2,000 test trials.  The remaining 365 are
blocked in two groups:

  305 = 61 sequences x 5 seeds, planner assignment rejected
   60 = 12 sequences x 5 seeds, one action has no asset in the frozen scope

This script leaves the 1,635 executed trials untouched and asks: if the 61
rejected sequences were assigned by a "cover the most actions first, then
score" rule, what would happen?  The answer is read from the fixed-tracker
log, which already contains the same sequence x seed x tracker under the same
commit and transition method.  No simulation is started.

Coverage has two operational definitions:

  planner : the tracker is an eligible planner candidate for the segment
            (category support + passed asset validation + matching checkpoint),
            i.e. exactly the frozen ``autonomous + require_asset_evidence`` gate.
            Category ``unknown`` is treated as supported by every tracker
            (user rule, 2026-11-11), so those segments remain open to attempt;
            the passed-evidence requirement still applies.
  valid   : the tracker has any admitted validation evidence for the asset
            (runs > 0 and admitted_runs > 0), ignoring the category gate.

Both count how many of the L segments a tracker covers.  Ties are broken by
the CHOREO validation utility summed over the covered segments.  A partial
tracker is allowed to execute the whole sequence; the fixed log supplies the
counterfactual outcome.

Data:   outputs/outline_prepared_20261102_v4
Output: outputs/log_analysis_20261110_v1/coverage_fallback.json
"""
import argparse
from collections import Counter, defaultdict
import glob
import importlib.util
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "outputs/outline_prepared_20261102_v4"
DEFAULT_OUT = ROOT / "outputs/log_analysis_20261110_v1/coverage_fallback.json"
SEEDS = (11, 23, 37, 53, 71)
LENGTHS = (2, 3, 5, 8)


def load(path):
    return json.loads(Path(path).read_text())


def load_rules_module():
    path = ROOT / "scripts/tools/analyze_assignment_rules.py"
    spec = importlib.util.spec_from_file_location("assignment_rules", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def supports(profile, category):
    # User rule (2026-11-11): an unlabeled action is open to every tracker.
    # The evidence gate below still requires a passed validation record.
    if str(category).lower() == "unknown":
        return True
    categories = profile.get("supported_action_categories") or []
    return not categories or "all" in categories or category in categories


def planner_eligible(asset, tracker, category, matrix, profiles):
    profile = profiles.get(tracker)
    if profile is None or not supports(profile, category):
        return False
    record = (matrix.get(asset) or {}).get("trackers", {}).get(tracker)
    if not record:
        return False
    expected = str(profile.get("checkpoint_sha256") or "").lower()
    actual = str(record.get("checkpoint_sha256") or "").lower()
    if expected and actual and expected != actual:
        return False
    return (
        record.get("status") == "passed"
        and int(record.get("runs", 0) or 0) > 0
        and int(record.get("admitted_runs", 0) or 0) > 0
    )


def validation_available(record):
    return bool(
        record
        and int(record.get("runs", 0) or 0) > 0
        and int(record.get("admitted_runs", 0) or 0) > 0
    )


def choose(data, rules_module, records, priors, matrix, profiles, assets, categories,
           task_assets, task_categories, kind, pool):
    covered = {}
    scores = {}
    for tracker in pool:
        indexes = []
        for index, (asset, category) in enumerate(zip(task_assets, task_categories)):
            if kind == "planner":
                hit = planner_eligible(asset, tracker, category, matrix, profiles)
            else:
                hit = validation_available(records.get(asset, {}).get(tracker))
            if hit:
                indexes.append(index)
        covered[tracker] = indexes
        if indexes:
            value = sum(
                rules_module.utility(
                    records[task_assets[index]][tracker],
                    priors.get(task_categories[index], {}).get(tracker, {}),
                )
                for index in indexes
            )
            if tracker == "gmt_g1":
                value += 0.01  # frozen CHOREO preferred-tracker bonus
            scores[tracker] = value
        else:
            scores[tracker] = float("-inf")
    best_coverage = max(len(value) for value in covered.values())
    if best_coverage == 0:
        return None, best_coverage, covered, scores
    tied = [tracker for tracker in pool if len(covered[tracker]) == best_coverage]
    pick = max(tied, key=lambda tracker: (scores[tracker], tracker))
    return pick, best_coverage, covered, scores


def fixed_successes(data, task_id, tracker):
    return sum(1 for seed in SEEDS if data.fixed.get((task_id, tracker, seed), False))


def fixed_status(data, task_id, tracker):
    return [data.fixed_status.get((task_id, tracker, seed)) for seed in SEEDS]


def grouped(rows, key):
    buckets = defaultdict(lambda: {"trials": 0, "successes": 0})
    for row in rows:
        bucket = buckets[str(row[key])]
        bucket["trials"] += len(SEEDS)
        bucket["successes"] += row["successes"]
    for bucket in buckets.values():
        bucket["ssr_percent"] = (
            100.0 * bucket["successes"] / bucket["trials"] if bucket["trials"] else None
        )
    return dict(buckets)


def evaluate(data, rules_module, records, priors, matrix, profiles, tasks,
             task_assets, task_categories, rejected, oracle):
    assets = sorted(matrix)
    categories = {asset: matrix[asset]["category"] for asset in assets}
    trackers9 = list(data.trackers)
    trackers8 = list(data.pool)

    global_coverage = {}
    for pool in (trackers9, trackers8):
        for tracker in pool:
            global_coverage[tracker] = sum(
                1 for asset in assets
                if planner_eligible(asset, tracker, categories[asset], matrix, profiles)
            )

    rules = {
        "planner9": ("planner", trackers9),
        "planner8": ("planner", trackers8),
        "valid9": ("valid", trackers9),
        "valid8": ("valid", trackers8),
        "global9": ("global", trackers9),
        "global8": ("global", trackers8),
    }
    results = {}
    for name, (kind, pool) in rules.items():
        rows = []
        chosen = Counter()
        full = partial = none = 0
        for task_id in rejected:
            task = tasks[task_id]
            if kind == "global":
                pick = max(pool, key=lambda tracker: (global_coverage[tracker], tracker))
                coverage = sum(
                    1 for asset, category in zip(task_assets[task_id], task_categories[task_id])
                    if planner_eligible(asset, pick, category, matrix, profiles)
                )
                covered = None
            else:
                pick, coverage, covered, _ = choose(
                    data, rules_module, records, priors, matrix, profiles,
                    None, None, task_assets[task_id], task_categories[task_id],
                    kind, pool,
                )
            if pick is None:
                none += 1
                successes = 0
            else:
                successes = fixed_successes(data, task_id, pick)
                chosen[pick] += 1
                if coverage >= task["sequence_length"]:
                    full += 1
                else:
                    partial += 1
            rows.append({
                "task_id": task_id,
                "length": task["sequence_length"],
                "reason": "unknown_category" if "category unknown" in
                          data.assign0[task_id].get("reason", "") else "no_common_path",
                "tracker": pick,
                "coverage": coverage,
                "coverage_ratio": coverage / task["sequence_length"] if coverage is not None else None,
                "successes": successes,
                "oracle_successes": oracle[task_id],
            })
        results[name] = {
            "coverage_definition": kind,
            "pool": "9 (includes gmt_g1)" if len(pool) == 9 else "8 (excludes gmt_g1)",
            "tasks": len(rows),
            "trials": len(rows) * len(SEEDS),
            "successes": sum(row["successes"] for row in rows),
            "ssr_percent": 100.0 * sum(row["successes"] for row in rows) / (len(rows) * len(SEEDS)),
            "full_coverage_tasks": full,
            "partial_coverage_tasks": partial,
            "unassignable_tasks": none,
            "chosen_trackers": dict(chosen),
            "by_length": grouped(rows, "length"),
            "by_reason": grouped(rows, "reason"),
            "per_task": rows,
        }
    return results, global_coverage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    rules_module = load_rules_module()
    data = rules_module.Data(args.data)

    matrix = data.group0["skills"]
    assets = sorted(matrix)
    categories = {asset: matrix[asset]["category"] for asset in assets}
    rows = {
        (asset, tracker): [row for row in data.validation[(asset, tracker)] if row["group"] == 0]
        for asset in assets for tracker in data.trackers
    }
    records = rules_module.build_records(rows, assets, data.trackers)
    priors = rules_module.category_priors(records, categories)

    profiles = {}
    for path in glob.glob(str(args.data / "profiles/*.yaml")):
        profile = yaml.safe_load(Path(path).read_text())
        profiles[profile["name"]] = profile

    tasks = data.tasks
    task_assets = {}
    task_categories = {}
    for task_id in tasks:
        values = data.task_assets(task_id)
        task_assets[task_id] = values
        task_categories[task_id] = (
            [categories[asset] for asset in values] if values is not None else None
        )

    rejected = [
        task_id for task_id in tasks
        if data.assign0.get(task_id, {}).get("status") == "reject"
        and data.assign0[task_id].get("reason") != "out_of_scope_action"
    ]
    missing_assets = [
        task_id for task_id in tasks
        if data.assign0.get(task_id, {}).get("reason") == "out_of_scope_action"
    ]
    if any(task_assets[task_id] is None for task_id in rejected):
        raise ValueError("rejected task unexpectedly lacks assets")

    oracle = {
        task_id: max(fixed_successes(data, task_id, tracker) for tracker in data.trackers)
        for task_id in rejected
    }
    results, global_coverage = evaluate(
        data, rules_module, records, priors, matrix, profiles, tasks,
        task_assets, task_categories, rejected, oracle,
    )

    # A1 reference: 8-tracker availability rule, full coverage required.
    a1_rows = []
    for task_id in rejected:
        pick = rules_module.choose(
            "choreo", task_assets[task_id], data.pool, records, priors, categories,
        )
        successes = fixed_successes(data, task_id, pick) if pick else 0
        a1_rows.append({"task_id": task_id, "length": tasks[task_id]["sequence_length"],
                        "successes": successes})
    a1_successes = sum(row["successes"] for row in a1_rows)

    adaptive = list(data.adaptive.values())
    base_successes = sum(bool(row["success"]) for row in adaptive)
    base_blocked = sum(row.get("status") == "blocked" for row in adaptive)
    base_executed = len(adaptive) - base_blocked

    summary = {
        "scope": "offline coverage-first fallback on the 365 blocked test trials",
        "samples": {
            "test_trials": len(adaptive),
            "executed_baseline": base_executed,
            "blocked_baseline": base_blocked,
            "assignment_reject_tasks": len(rejected),
            "assignment_reject_trials": len(rejected) * len(SEEDS),
            "missing_asset_tasks": len(missing_assets),
            "missing_asset_trials": len(missing_assets) * len(SEEDS),
            "fixed_trials": len(data.fixed),
            "seeds": list(SEEDS),
        },
        "baseline": {
            "successes": base_successes,
            "ssr_2000_percent": 100.0 * base_successes / len(adaptive),
            "ssr_executed_percent": 100.0 * base_successes / base_executed,
            "blocked_trials": base_blocked,
        },
        "a1_choreo8_full_coverage_reference": {
            "tasks": len(rejected),
            "trials": len(rejected) * len(SEEDS),
            "successes": a1_successes,
        },
        "oracle_upper_bound_on_rejected_trials": {
            "tasks": len(rejected),
            "trials": len(rejected) * len(SEEDS),
            "successes": sum(oracle.values()),
        },
        "global_action_coverage": global_coverage,
        "rules": results,
        "notes": [
            "The 1,635 executed trials are not re-assigned; the fallback applies only to the 305 assignment-rejected trials.",
            "The 60 missing-asset trials stay blocked: no tracker choice can create a missing action asset.",
            "Outcomes are looked up from episodes/fixed (same commit, same transition method, same seed, forced tracker).",
            "Oracle uses test outcomes and is an upper bound, not a deployable rule.",
        ],
    }
    # Add the overall SSR after the fallback for every rule.
    for name, row in results.items():
        total = base_successes + row["successes"]
        row["overall_after_fallback"] = {
            "successes": total,
            "ssr_2000_percent": 100.0 * total / len(adaptive),
            "ssr_1940_percent": 100.0 * total / (len(adaptive) - len(missing_assets) * len(SEEDS)),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print(json.dumps({
        "samples": summary["samples"],
        "baseline": summary["baseline"],
        "a1_choreo8": summary["a1_choreo8_full_coverage_reference"],
        "oracle": summary["oracle_upper_bound_on_rejected_trials"],
        "global_action_coverage": global_coverage,
        "rules": {
            name: {key: row[key] for key in (
                "coverage_definition", "pool", "trials", "successes", "ssr_percent",
                "full_coverage_tasks", "partial_coverage_tasks", "unassignable_tasks",
                "chosen_trackers", "by_length", "by_reason", "overall_after_fallback",
            )}
            for name, row in results.items()
        },
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
