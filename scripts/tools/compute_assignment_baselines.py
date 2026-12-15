#!/usr/bin/env python3
"""Recompute the two tracker-assignment baseline rows of the tracker table.

Rows
----
* Random eligible     expected outcome of a uniformly random eligible tracker
                      per sequence;
* Validation success  the eligible tracker with the highest validation success
                      per sequence (ties: expected value over the tied trackers,
                      i.e. a random tie-break, and alternatively CHOREO's
                      lexicographic success -> MPJPE -> velocity -> ID order).

Outcomes are looked up per (sequence, seed) in the fixed-tracker sequence runs
(v4 experiment 1), i.e. the same episodes as the fixed-tracker rows, so SSR,
sequence velocity error and MPJPE share one source.  SSR uses the paper
denominator (500 per length, 2000 overall); a sequence without an eligible
tracker, or an episode without an observed metric, counts as a failure and
adds no metric sample.  Velocity error / MPJPE are means over episodes with
an observed metric, as in the fixed-tracker rows.

Because the original script for these two rows was not found, every
combination of eligibility source and tie rule is printed and compared with
the published SSR; use the combination marked MATCH.

Usage
-----
    python scripts/tools/compute_assignment_baselines.py
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # noqa: E401,E402
from choreo_paths import OUTPUTS  # noqa: E402

V4 = OUTPUTS / "outline_prepared_20261102_v4"
V3 = OUTPUTS / "outline_transition_nogmt_20261105_v3"
LENGTHS = (2, 3, 5, 8)
SEEDS = (11, 23, 37, 53, 71)
PUBLISHED = {
    "Random eligible": {"2": 85.7, "3": 83.2, "5": 72.7, "8": 71.5, "all": 78.26, "mpjpe": 0.062},
    "Validation success": {"2": 93.6, "3": 92.5, "5": 85.5, "8": 81.1, "all": 88.17, "mpjpe": 0.050},
}
# v3 names the FRoM-W1 tracker profile hact_g1; v4 experiment 1 calls it from_w1_g1.
ALIASES = {"hact_g1": "from_w1_g1"}


def tracker_of(row: dict):
    method = str(row.get("method") or "")
    if method.startswith("fixed:"):
        return method.split(":", 1)[1]
    if method == "fixed":
        return row.get("tracker") or row.get("assigned_tracker")
    return None


def load_fixed(path: Path) -> dict:
    """(sequence, seed) -> tracker -> (success, velocity error, mpjpe)."""
    out = defaultdict(dict)
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("phase") not in (None, "transition", "fixed", "experiment1"):
                continue
            tracker = tracker_of(row)
            if not tracker:
                continue
            metrics = row.get("metrics") or {}
            key = (row["sequence_id"], int(row["seed"]))
            out[key][tracker] = (
                row.get("success") is True,
                metrics.get("sequence_velocity_error_m_s"),
                metrics.get("sequence_mpjpe_m"),
            )
    return out


def load_tasks() -> dict:
    tasks = json.loads((V3 / "tasks.json").read_text())
    return {t["task_id"]: int(t["sequence_length"]) for t in tasks}


def load_assign(path: Path, drop: set) -> dict:
    """task -> (eligible trackers, {tracker: (success, mpjpe, velocity)})."""
    group = json.loads(path.read_text())["groups"][0]
    out = {}
    for task, record in group.items():
        record = record or {}
        scores = {}
        for item in record.get("scores") or []:
            name = ALIASES.get(item["tracker"], item["tracker"])
            if name in drop:
                continue
            scores[name] = (float(item.get("success_rate") or 0.0),
                            float(item.get("mpjpe_m") or 1e9),
                            float(item.get("velocity_error_mps") or 1e9))
        eligible = [ALIASES.get(t, t) for t in (record.get("candidates") or [])]
        eligible = [t for t in eligible if t not in drop]
        out[task] = (eligible, scores)
    return out


def choose(rule: str, eligible: list, scores: dict) -> list:
    """Trackers that the rule may pick (uniform weight among them)."""
    if not eligible:
        return []
    if rule == "random_eligible":
        return list(eligible)
    ranked = [t for t in eligible if t in scores]
    if not ranked:
        return list(eligible)
    if rule == "validation_success_tie_random":
        best = max(scores[t][0] for t in ranked)
        return [t for t in ranked if scores[t][0] == best]
    if rule == "validation_success_lexicographic":
        return [min(ranked, key=lambda t: (-scores[t][0], scores[t][1], scores[t][2], t))]
    raise ValueError(rule)


def evaluate(rule: str, assign: dict, fixed: dict, lengths: dict) -> dict:
    acc = {str(L): {"succ": 0.0, "n": 0, "vel": [], "mpjpe": []} for L in LENGTHS}
    for task, length in lengths.items():
        eligible, scores = assign.get(task, ([], {}))
        picks = choose(rule, eligible, scores)
        for seed in SEEDS:
            bucket = acc[str(length)]
            bucket["n"] += 1
            outcomes = [fixed.get((task, seed), {}).get(t) for t in picks]
            if not picks:
                continue
            weight = 1.0 / len(picks)
            for outcome in outcomes:
                if outcome is None:
                    continue
                success, vel, mpjpe = outcome
                bucket["succ"] += weight * float(success)
                if vel is not None:
                    bucket["vel"].append((weight, float(vel)))
                if mpjpe is not None:
                    bucket["mpjpe"].append((weight, float(mpjpe)))

    def wmean(pairs):
        total = sum(w for w, _ in pairs)
        return sum(w * v for w, v in pairs) / total if total else None

    result = {}
    for L in LENGTHS:
        b = acc[str(L)]
        result[str(L)] = {"ssr": 100.0 * b["succ"] / b["n"], "vel": wmean(b["vel"]),
                          "mpjpe": wmean(b["mpjpe"])}
    n_all = sum(acc[str(L)]["n"] for L in LENGTHS)
    result["all"] = {
        "ssr": 100.0 * sum(acc[str(L)]["succ"] for L in LENGTHS) / n_all,
        "vel": wmean([p for L in LENGTHS for p in acc[str(L)]["vel"]]),
        "mpjpe": wmean([p for L in LENGTHS for p in acc[str(L)]["mpjpe"]]),
    }
    return result


def matches(result: dict, published: dict) -> bool:
    per_length = all(abs(round(result[str(L)]["ssr"], 1) - published[str(L)]) < 0.051
                     for L in LENGTHS)
    overall = abs(round(result["all"]["ssr"], 2) - published["all"]) < 0.0051
    return per_length and overall


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-jsonl", type=Path, default=V4 / "results/raw_formal_episodes.jsonl")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    fixed = load_fixed(args.fixed_jsonl)
    lengths = load_tasks()
    trackers = sorted({t for per_key in fixed.values() for t in per_key})
    print(f"fixed-tracker keys: {len(fixed)}; trackers: {trackers}")

    sources = {
        "v3 assignments (no GMT)": load_assign(V3 / "assignments.json", drop={"gmt_g1"}),
        "v4 assignments, GMT removed": load_assign(V4 / "assignments.json", drop={"gmt_g1"}),
        "v4 assignments, GMT kept": load_assign(V4 / "assignments.json", drop=set()),
    }
    rules = {
        "Random eligible": ["random_eligible"],
        "Validation success": ["validation_success_tie_random", "validation_success_lexicographic"],
    }
    report = []
    for row_name, row_rules in rules.items():
        for source_name, assign in sources.items():
            for rule in row_rules:
                result = evaluate(rule, assign, fixed, lengths)
                ok = matches(result, PUBLISHED[row_name])
                report.append({"row": row_name, "source": source_name, "rule": rule,
                               "match_published_ssr": ok, "result": result})
                ssr = " ".join(f"{result[str(L)]['ssr']:.2f}" for L in LENGTHS)
                vel = " ".join(f"{result[str(L)]['vel']:.3f}" if result[str(L)]['vel'] is not None
                               else "NA" for L in LENGTHS)
                print(f"{'MATCH' if ok else '     '} | {row_name:18s} | {source_name:28s} | {rule:33s} | "
                      f"SSR {ssr} all {result['all']['ssr']:.2f} | "
                      f"vel {vel} all {result['all']['vel']:.3f} | MPJPE {result['all']['mpjpe']:.4f}")
    out = args.out or (V3.parent / "assignment_baselines_recomputed.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
