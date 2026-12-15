#!/usr/bin/env python
"""Coverage check for the 8-tracker pool under the planner's category filter.

The A1 availability-only rules deliberately ignore the planner's per-segment
candidate lists.  This script keeps those lists (the same intersection used by
the validated 9-tracker reimplementation) and removes gmt_g1, so it answers a
different question: if the pool really had only the eight non-GMT trackers,
how many sequences remain executable and what is the conditional SSR?

Data:   outputs/outline_prepared_20261102_v4
Output: outputs/log_analysis_20261110_v1/category_pool_coverage.json
"""
from collections import Counter, defaultdict
import glob
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_assignment_rules import (  # noqa: E402
    Data,
    LENGTHS,
    SEEDS,
    available,
    build_records,
    category_priors,
    success_counts,
    utility,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "outputs/outline_prepared_20261102_v4"
DEFAULT_OUT = ROOT / "outputs/log_analysis_20261110_v1/category_pool_coverage.json"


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

    plans = {}
    for path in glob.glob(str(data.dir / "assignment_plans/0/*/tracker_plan.json")):
        plans[Path(path).parent.name] = json.loads(Path(path).read_text())

    counts = {}
    chosen = {}
    unavailable = Counter()
    category_counts = Counter()
    for task_id in data.tasks:
        plan = plans.get(task_id)
        if plan is None:
            counts[task_id] = 0
            chosen[task_id] = None
            unavailable["no_plan"] += 1
            continue
        segments = plan["segments"]
        candidates = set.intersection(
            *[set(segment["candidate_trackers"]) for segment in segments]
        ) if segments else set()
        candidates = [t for t in data.pool if t in candidates]
        if not candidates:
            counts[task_id] = 0
            chosen[task_id] = None
            unavailable["category_infeasible_without_gmt"] += 1
            for segment in segments:
                category_counts[segment["category"]] += 1
            continue
        feasible = [
            t for t in candidates
            if all(available(records.get(s["asset_id"], {}).get(t)) for s in segments)
        ]
        if not feasible:
            counts[task_id] = 0
            chosen[task_id] = None
            unavailable["availability_infeasible"] += 1
            continue
        scores = defaultdict(float)
        for segment in segments:
            for tracker in feasible:
                scores[tracker] += utility(
                    records[segment["asset_id"]][tracker],
                    priors[segment["category"]].get(tracker, {}),
                )
        pick = min(feasible, key=lambda t: (-scores[t], t))
        chosen[task_id] = pick
        counts[task_id] = success_counts(data, task_id, pick)

    executable = [t for t, pick in chosen.items() if pick is not None]
    trials = len(data.tasks) * len(SEEDS)
    successes = sum(counts.values())
    executable_trials = len(executable) * len(SEEDS)
    executable_successes = sum(counts[t] for t in executable)
    by_length = {}
    for length in LENGTHS:
        ids = [t for t in data.tasks if data.tasks[t]["sequence_length"] == length]
        by_length[str(length)] = {
            "tasks": len(ids),
            "executable_tasks": sum(1 for t in ids if chosen[t] is not None),
            "trials": len(ids) * len(SEEDS),
            "successes": sum(counts.get(t, 0) for t in ids),
        }
    payload = {
        "scope": "planner category filter retained; gmt_g1 removed from the pool",
        "samples": {"tasks": len(data.tasks), "seeds": list(SEEDS),
                    "trials": trials, "validation_records": sum(
                        len(v) for v in data.validation.values())},
        "overall": {
            "successes": successes,
            "trials": trials,
            "ssr_percent": 100.0 * successes / trials,
        },
        "executable": {
            "tasks": len(executable),
            "trials": executable_trials,
            "successes": executable_successes,
            "ssr_percent": 100.0 * executable_successes / executable_trials,
        },
        "unavailable": dict(unavailable),
        "unavailable_categories": dict(category_counts),
        "chosen_trackers": dict(Counter(v for v in chosen.values() if v)),
        "by_length": by_length,
        "notes": [
            "Candidate lists are the per-segment candidate_trackers of the frozen "
            "tracker plans; the same intersection reproduces all 327 frozen "
            "9-tracker assignments exactly.",
            "The 73 no-plan tasks split into 61 category-reject and 12 "
            "missing-asset tasks; the 8-pool cannot attempt them either.",
            "This is not an A1 rule: A1's rules use validation availability only.",
        ],
        "provenance": {
            "script": "scripts/tools/analyze_category_pool_coverage.py",
            "data_dir": str(DEFAULT_DATA),
            "validation_logs": str(DEFAULT_DATA / "episodes/validation"),
            "assignment_plans": str(DEFAULT_DATA / "assignment_plans/0"),
        },
    }
    DEFAULT_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
