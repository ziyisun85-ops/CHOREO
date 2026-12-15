#!/usr/bin/env python
"""A1-A4: log-only selection-rule, pool-size, validation-budget, calibration study.

Reads only the frozen records under outputs/outline_prepared_20261102_v4:
  episodes/fixed      9 trackers x 400 sequences x 5 seeds
  episodes/adaptive   Full CHOREO (9-tracker pool, group-0 evidence)
  episodes/validation 101 assets x 9 trackers x 10 groups x 3 repeats
  assignments.json    group-0 frozen assignments (validation of the reimplementation)
  matrices/group_0.json
No simulation is started.  The 8-tracker pool excludes gmt_g1 exactly as requested.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import glob
import json
import math
import os
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "outputs/outline_prepared_20261102_v4"
DEFAULT_OUT = ROOT / "outputs/log_analysis_20261110_v1"
SEEDS = [11, 23, 37, 53, 71]
LENGTHS = [2, 3, 5, 8]
WEIGHTS = {"success": 1.0, "completion": 0.25, "fall": 0.50, "tracking": 0.10,
           "slip": 0.10, "joint_limit": 0.10, "uncertainty": 0.25}
SCALES = {"tracking": 0.20, "slip": 0.20, "joint": 0.001}
PRIOR_STRENGTH = 5.0


def load(path):
    return json.loads(Path(path).read_text())


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def wilson(successes, n, z=1.645):
    if n <= 0:
        return 0.0
    p = successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    radius = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (centre - radius) / denominator)


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


class Data:
    def __init__(self, data_dir):
        self.dir = Path(data_dir)
        manifest = load(self.dir / "manifest.json")
        self.trackers = list(manifest["trackers"])
        self.pool = [t for t in self.trackers if t != "gmt_g1"]
        self.seeds = list(manifest.get("test_seeds") or SEEDS)
        self.tasks = {t["task_id"]: t for t in load(self.dir / "tasks.json")}
        self.assets = {k: v["asset_id"] for k, v in load(self.dir / "assets.json").items()}
        self.asset_by_id = {v["asset_id"]: dict(v, action_id=k)
                            for k, v in load(self.dir / "assets.json").items()}
        self.assign0 = load(self.dir / "assignments.json")["groups"][0]
        self._load_fixed()
        self._load_adaptive()
        self._load_validation()

    def _load_fixed(self):
        self.fixed = {}
        self.fixed_status = {}
        for path in glob.glob(str(self.dir / "episodes/fixed/*/episode.json")):
            e = load(path)
            self.fixed[(e["sequence_id"], e["tracker"], e["seed"])] = bool(e["success"])
            self.fixed_status[(e["sequence_id"], e["tracker"], e["seed"])] = e["status"]
        if len(self.fixed) != 9 * 400 * len(self.seeds):
            raise ValueError(f"unexpected fixed population: {len(self.fixed)}")

    def _load_adaptive(self):
        self.adaptive = {}
        for path in glob.glob(str(self.dir / "episodes/adaptive/*/episode.json")):
            e = load(path)
            self.adaptive[(e["sequence_id"], e["seed"])] = e
        if len(self.adaptive) != 400 * len(self.seeds):
            raise ValueError(f"unexpected adaptive population: {len(self.adaptive)}")

    def _load_validation(self):
        self.validation = defaultdict(list)  # (asset, tracker) -> [row]
        for path in glob.glob(str(self.dir / "episodes/validation/*/episode.json")):
            e = load(path)
            self.validation[(e["asset_id"], e["tracker"])].append(e)
        count = sum(len(v) for v in self.validation.values())
        if count != 101 * 9 * 10 * 3:
            raise ValueError(f"unexpected validation population: {count}")
        self.validation_count = count

    def task_assets(self, task_id):
        """Assets of a task, or None when an action has no frozen asset (blocked)."""
        task = self.tasks[task_id]
        assets = []
        for action in task["actions"]:
            if action not in self.assets:
                return None
            assets.append(self.assets[action])
        return assets

    def task_asset_categories(self, task_id):
        assets = self.task_assets(task_id)
        if assets is None:
            return None
        matrix = self.group0
        return [matrix["skills"][a]["category"] for a in assets]

    @property
    def group0(self):
        if not hasattr(self, "_group0"):
            self._group0 = load(self.dir / "matrices/group_0.json")
        return self._group0


def summarize_rows(rows):
    """Same fields the frozen matrix builder stored, plus the recorded details."""
    runs = len(rows)
    completed = sum(bool(r["completed"]) for r in rows)
    admitted = sum(bool(r["success"]) for r in rows)
    falls = sum(bool(r["fall"]) for r in rows)
    mpjpe = mean([(r.get("selection_metrics") or {}).get("mpjpe_m") for r in rows])
    velocity = mean([(r.get("selection_metrics") or {}).get("velocity_error_mps") for r in rows])
    tracking = mean([r.get("tracking_error_mean") for r in rows])
    slip = mean([r.get("foot_slip_mean_mps") for r in rows])
    joint = mean([r.get("joint_limit_violation_frame_ratio") for r in rows])
    return {"runs": runs, "completed_runs": completed, "admitted_runs": admitted,
            "falls": falls, "completion_rate": completed / runs if runs else 0.0,
            "fall_rate": falls / runs if runs else 0.0, "mpjpe_m": mpjpe,
            "velocity_error_mps": velocity, "tracking_error_mean": tracking,
            "foot_slip_mean_mps": slip,
            "joint_limit_violation_frame_ratio": joint,
            "compatible": admitted > 0, "status": "passed" if admitted else "failed"}


def build_records(rows_by_pair, assets, trackers):
    records = {}
    for asset in assets:
        records[asset] = {}
        for tracker in trackers:
            rows = rows_by_pair.get((asset, tracker)) or []
            if rows:
                records[asset][tracker] = summarize_rows(rows)
    return records


def category_priors(records, categories):
    """Aggregate exactly like CompatibilityMatrix.priors(category)."""
    buckets = defaultdict(lambda: defaultdict(lambda: {"runs": 0, "completed": 0, "falls": 0,
                                                       "tr": 0.0, "trn": 0, "sl": 0.0, "sln": 0,
                                                       "jl": 0.0, "jln": 0}))
    for asset, per_tracker in records.items():
        category = categories.get(asset, "unknown")
        for tracker, rec in per_tracker.items():
            n = rec.get("runs", 0)
            if n <= 0:
                continue
            a = buckets[category][tracker]
            a["runs"] += n
            a["completed"] += rec["completed_runs"]
            a["falls"] += rec["falls"]
            for field, total, count in (("tracking_error_mean", "tr", "trn"),
                                        ("foot_slip_mean_mps", "sl", "sln"),
                                        ("joint_limit_violation_frame_ratio", "jl", "jln")):
                value = rec.get(field)
                if value is not None and math.isfinite(value):
                    a[total] += value * n
                    a[count] += n
    priors = {}
    for category, per_tracker in buckets.items():
        priors[category] = {}
        for tracker, a in per_tracker.items():
            priors[category][tracker] = {
                "runs": a["runs"],
                "completion_rate": a["completed"] / a["runs"],
                "fall_rate": a["falls"] / a["runs"],
                "tracking_error_mean": a["tr"] / a["trn"] if a["trn"] else None,
                "foot_slip_mean_mps": a["sl"] / a["sln"] if a["sln"] else None,
                "joint_limit_violation_frame_ratio": a["jl"] / a["jln"] if a["jln"] else None,
            }
    return priors


def utility(rec, prior, mode="lcb"):
    """The exact routing utility, with the A1 rule switches applied."""
    n = rec.get("runs", 0)
    completed = rec.get("completed_runs", round(rec.get("completion_rate", 0.0) * n))
    admitted = rec.get("admitted_runs", completed)
    alpha = n / (n + PRIOR_STRENGTH) if n > 0 else 1.0
    prior = prior or {}
    completion = alpha * rec.get("completion_rate", 0.0) + (1.0 - alpha) * prior.get("completion_rate", 0.5)
    fall = alpha * rec.get("fall_rate", 0.0) + (1.0 - alpha) * prior.get("fall_rate", 0.25)

    def shrunk(field, fallback):
        value = rec.get(field)
        prior_value = prior.get(field)
        prior_value = fallback if prior_value is None else prior_value
        if value is None:
            return prior_value
        return alpha * value + (1.0 - alpha) * prior_value

    tracking = shrunk("tracking_error_mean", SCALES["tracking"])
    slip = shrunk("foot_slip_mean_mps", SCALES["slip"])
    joint = shrunk("joint_limit_violation_frame_ratio", SCALES["joint"])
    if mode == "point":
        success = admitted / n if n else 0.0
    else:
        success = wilson(admitted, n)
    missing = sum(rec.get(f) is None for f in ("tracking_error_mean", "foot_slip_mean_mps",
                                               "joint_limit_violation_frame_ratio")) / 3.0
    uncertainty = min(1.0, max(0.0, 1.0 - alpha, missing * 0.5))
    value = (WEIGHTS["success"] * success + WEIGHTS["completion"] * completion
             - WEIGHTS["fall"] * fall - WEIGHTS["uncertainty"] * uncertainty)
    if mode != "no_quality":
        value -= (WEIGHTS["tracking"] * min(1.0, tracking / SCALES["tracking"])
                  + WEIGHTS["slip"] * min(1.0, slip / SCALES["slip"])
                  + WEIGHTS["joint_limit"] * min(1.0, joint / SCALES["joint"]))
    return value


def available(rec):
    return bool(rec and rec.get("runs", 0) > 0 and rec.get("admitted_runs", 0) > 0)


def score_tracker(rule, tracker, assets, records, priors, categories):
    if any(tracker not in records.get(a, {}) for a in assets):
        return None
    if rule == "product":
        value = 1.0
        for asset in assets:
            rec = records[asset][tracker]
            value *= wilson(rec.get("admitted_runs", 0), rec.get("runs", 0))
        return value
    values = []
    mode = {"point": "point", "no_quality": "no_quality"}.get(rule, "lcb")
    for asset in assets:
        rec = records[asset][tracker]
        values.append(utility(rec, priors.get(categories[asset], {}).get(tracker, {}), mode=mode))
    if rule == "min":
        return min(values)
    return sum(values)


def choose(rule, assets, candidates, records, priors, categories, global_order=None):
    feasible = [t for t in candidates if all(available(records.get(a, {}).get(t)) for a in assets)]
    if not feasible:
        return None
    if rule == "global":
        return next(t for t in global_order if t in feasible)
    scores = {t: score_tracker(rule, t, assets, records, priors, categories) for t in feasible}
    return max(feasible, key=lambda t: (scores[t], t))


def success_counts(data, sequence_id, tracker, seeds=None):
    seeds = SEEDS if seeds is None else seeds
    return sum(1 for s in seeds if data.fixed.get((sequence_id, tracker, s), False))


def ssr(counts, tasks, lengths=LENGTHS):
    """tasks is the task_id -> task dict mapping."""
    total = len(tasks) * len(SEEDS)
    achieved = sum(counts.values())
    by_length = {}
    for length in lengths:
        ids = [t for t in tasks if tasks[t]["sequence_length"] == length]
        by_length[str(length)] = {"trials": len(ids) * len(SEEDS),
                                  "successes": sum(counts.get(t, 0) for t in ids),
                                  "ssr_percent": 100.0 * sum(counts.get(t, 0) for t in ids) / (len(ids) * len(SEEDS)) if ids else None}
    return {"trials": total, "successes": achieved,
            "ssr_percent": 100.0 * achieved / total if total else None,
            "by_length": by_length}


def paired_delta(base_counts, variant_counts, tasks, seed=20261022, iterations=2000,
                 randomizations=10000):
    ids = list(tasks)
    delta = np.array([(variant_counts.get(t, 0) - base_counts.get(t, 0)) / len(SEEDS)
                      for t in ids], dtype=float)
    strata = [np.array([i for i, t in enumerate(ids) if tasks[t]["sequence_length"] == length])
              for length in LENGTHS]
    rng = np.random.default_rng(seed)
    draws = np.array([delta[np.concatenate([rng.choice(ids_, len(ids_), replace=True) for ids_ in strata])].mean()
                      for _ in range(iterations)])
    signs = rng.choice([-1.0, 1.0], size=(randomizations, len(ids)))
    p = (1 + np.count_nonzero(np.abs((signs * delta).mean(axis=1)) >= abs(delta.mean()) - 1e-12)) / (randomizations + 1)
    by_length = {}
    for length, idx in zip(LENGTHS, strata):
        by_length[str(length)] = float(delta[idx].mean() * 100.0)
    return {"delta_pp": float(delta.mean() * 100.0),
            "ci95_pp": [float(x) for x in np.quantile(draws, [0.025, 0.975]) * 100.0],
            "p_two_sided": float(p), "by_length_delta_pp": by_length}


def holm(comparisons, key="p_two_sided"):
    running = 0.0
    for rank, item in enumerate(sorted(comparisons, key=lambda x: x[key])):
        running = max(running, min(1.0, (len(comparisons) - rank) * item[key]))
        item["holm_p"] = running


def a1(data):
    assets = sorted(data.group0["skills"])
    categories = {a: data.group0["skills"][a]["category"] for a in assets}
    rows = {(a, t): [r for r in data.validation[(a, t)] if r["group"] == 0] for a in assets for t in data.trackers}
    records = build_records(rows, assets, data.trackers)
    priors = category_priors(records, categories)

    # Validate the reimplementation against the frozen assignments (9-tracker rule).
    matrix = data.group0
    plans = {}
    for path in glob.glob(str(data.dir / "assignment_plans/0/*/tracker_plan.json")):
        task_id = Path(path).parent.name
        plan = load(path)
        plans[task_id] = plan
    mismatches = 0
    for task_id, plan in plans.items():
        assets_ = [s["asset_id"] for s in plan["segments"]]
        scores = defaultdict(float)
        feasible = set.intersection(*[set(s["candidate_trackers"]) for s in plan["segments"]])
        for segment in plan["segments"]:
            asset = segment["asset_id"]
            category = segment["category"]
            for tracker in feasible:
                scores[tracker] += utility(records[asset][tracker], priors[category].get(tracker, {}))
                if tracker == "gmt_g1":
                    scores[tracker] += 0.01
        best = min(feasible, key=lambda t: (-scores[t], t != "gmt_g1", t)) if feasible else None
        if best != plan["planned_tracker_path"][0]:
            mismatches += 1

    global_mean = {t: float(np.mean([utility(records[a][t], priors[categories[a]].get(t, {})) for a in assets]))
                   for t in data.trackers}
    global_order = sorted(data.pool, key=lambda t: (-global_mean[t], t))

    rules = {"global": "availability-filtered global ranking",
             "choreo": "sum of per-asset Wilson-LCB utility (CHOREO rule)",
             "point": "point estimate instead of Wilson lower bound",
             "no_quality": "remove tracking/slip/joint quality penalties",
             "product": "product of per-asset Wilson lower bounds",
             "min": "minimum per-asset utility instead of sum"}

    counts, chosen, failures = {}, {}, {}
    for rule in rules:
        counts[rule] = {}
        chosen[rule] = {}
        failures[rule] = 0
        for task_id, task in data.tasks.items():
            aid_list = data.task_assets(task_id)
            if aid_list is None:
                chosen[rule][task_id] = None
                failures[rule] += 1
                continue
            pick = choose(rule, aid_list, data.pool, records, priors, categories,
                          global_order=global_order)
            chosen[rule][task_id] = pick
            if pick is None:
                failures[rule] += 1
            counts[rule][task_id] = success_counts(data, task_id, pick) if pick else 0

    # Reimplemented CHOREO over the 9-tracker pool (category-filtered, gmt bonus).
    choreo9 = {}
    for task_id, plan in plans.items():
        assets_ = [s["asset_id"] for s in plan["segments"]]
        feasible = set.intersection(*[set(s["candidate_trackers"]) for s in plan["segments"]])
        scores = defaultdict(float)
        for segment in plan["segments"]:
            for tracker in feasible:
                scores[tracker] += utility(records[segment["asset_id"]][tracker],
                                           priors[segment["category"]].get(tracker, {}))
                if tracker == "gmt_g1":
                    scores[tracker] += 0.01
        pick = min(feasible, key=lambda t: (-scores[t], t != "gmt_g1", t)) if feasible else None
        choreo9[task_id] = success_counts(data, task_id, pick) if pick else 0
    for task_id in data.tasks:
        choreo9.setdefault(task_id, 0)
    choreo9_ssr = ssr(choreo9, data.tasks)

    actual = defaultdict(int)
    for (task_id, seed), episode in data.adaptive.items():
        if episode["success"]:
            actual[task_id] += 1
    actual_counts = {t: actual.get(t, 0) for t in data.tasks}

    table = {}
    for rule in rules:
        row = ssr(counts[rule], data.tasks)
        row["failures_no_available_tracker"] = failures[rule]
        row["chosen_trackers"] = dict(Counter(v for v in chosen[rule].values() if v))
        row["paired_vs_actual_choreo"] = paired_delta(actual_counts, counts[rule], data.tasks)
        row["paired_vs_choreo_rule_8"] = paired_delta(counts["choreo"], counts[rule], data.tasks)
        table[rule] = row
    holm([row["paired_vs_actual_choreo"] for row in table.values()])
    holm([row["paired_vs_choreo_rule_8"] for row in table.values()])

    # Sensitivity: one global tracker for every sequence (no per-sequence availability variant).
    order_only = {}
    for task_id in data.tasks:
        aid_list = data.task_assets(task_id)
        pick = None
        if aid_list is not None:
            pick = global_order[0] if all(available(records[a].get(global_order[0])) for a in aid_list) else None
        order_only[task_id] = success_counts(data, task_id, pick) if pick else 0

    return {
        "scope": "8-tracker pool excludes gmt_g1; test outcomes are lookup-only",
        "samples": {"fixed_trials": len(data.fixed), "adaptive_trials": len(data.adaptive),
                    "validation_records": data.validation_count,
                    "sequences": len(data.tasks), "seeds": SEEDS,
                    "trackers_8": data.pool, "trackers_9": data.trackers},
        "reimplementation_check": {"assigned_plans": len(plans), "tracker_mismatches": mismatches,
                                   "rule": "9-tracker category-filtered sum utility + 0.01 gmt bonus"},
        "global_ranking": [{"tracker": t, "mean_validation_utility": global_mean[t]} for t in
                           sorted(data.trackers, key=lambda t: -global_mean[t])],
        "choreo_rule_9_reimplemented": {"ssr": choreo9_ssr,
                                        "note": "category-filtered 9-tracker pool; validates against frozen assignments"},
        "actual_choreo": {"ssr": ssr(actual_counts, data.tasks), "source": "episodes/adaptive"},
        "single_global_tracker_sensitivity": {
            "tracker": global_order[0],
            "ssr": ssr(order_only, data.tasks)},
        "rules": table,
        "notes": [
            "Availability = runs>0 and admitted_runs>0 for every asset of the sequence.",
            "The 8-pool rules deliberately do not apply the planner's action-name category filter; "
            "they use validation availability only.",
        ],
    }


def a2(data):
    assets = sorted(data.group0["skills"])
    categories = {a: data.group0["skills"][a]["category"] for a in assets}
    rows = {(a, t): [r for r in data.validation[(a, t)] if r["group"] == 0] for a in assets for t in data.trackers}
    records = build_records(rows, assets, data.trackers)
    priors = category_priors(records, categories)
    pool = data.pool
    task_ids = list(data.tasks)

    single_ssr = {}
    for tracker in pool:
        counts = {task_id: success_counts(data, task_id, tracker) for task_id in task_ids}
        single_ssr[tracker] = ssr(counts, data.tasks)["ssr_percent"]

    def evaluate(subset):
        rule_counts, oracle_counts = {}, {}
        for task_id in task_ids:
            aid_list = data.task_assets(task_id)
            pick = None
            if aid_list is not None:
                pick = choose("choreo", aid_list, subset, records, priors, categories)
            rule_counts[task_id] = success_counts(data, task_id, pick) if pick else 0
            best = max(subset, key=lambda t: success_counts(data, task_id, t))
            oracle_counts[task_id] = success_counts(data, task_id, best)
        return (ssr(rule_counts, data.tasks)["ssr_percent"],
                ssr(oracle_counts, data.tasks)["ssr_percent"],
                sum(1 for v in rule_counts.values() if v == 0),
                max(single_ssr[t] for t in subset))

    from itertools import combinations
    by_size = {size: [] for size in range(1, len(pool) + 1)}
    subset_rows = []
    for size in range(1, len(pool) + 1):
        for subset in combinations(pool, size):
            rule_ssr, oracle_ssr, zero, best_single_ssr = evaluate(subset)
            by_size[size].append((subset, rule_ssr, oracle_ssr, zero, best_single_ssr))
            subset_rows.append({"size": size, "subset": list(subset), "rule_ssr_percent": rule_ssr,
                                "per_sequence_oracle_ssr_percent": oracle_ssr,
                                "best_single_tracker_ssr_percent": best_single_ssr,
                                "sequences_zero_success": zero})
    summary = {}
    for size, values in by_size.items():
        rule_values = [v[1] for v in values]
        oracle_values = [v[2] for v in values]
        best_single_values = [v[4] for v in values]
        summary[str(size)] = {
            "subsets": len(values),
            "rule_ssr_mean": float(np.mean(rule_values)),
            "rule_ssr_min": float(np.min(rule_values)),
            "rule_ssr_max": float(np.max(rule_values)),
            "best_single_tracker_ssr_mean": float(np.mean(best_single_values)),
            "best_single_tracker_ssr_min": float(np.min(best_single_values)),
            "best_single_tracker_ssr_max": float(np.max(best_single_values)),
            "best_single_minus_rule_mean_pp": float(np.mean(best_single_values) - np.mean(rule_values)),
            "per_sequence_oracle_ssr_mean": float(np.mean(oracle_values)),
            "per_sequence_oracle_ssr_min": float(np.min(oracle_values)),
            "per_sequence_oracle_ssr_max": float(np.max(oracle_values)),
            "per_sequence_oracle_minus_rule_mean_pp": float(np.mean(oracle_values) - np.mean(rule_values)),
        }
    loo = []
    full = next(iter(by_size[len(pool)]))
    full_rule, full_oracle, full_best = full[1], full[2], full[4]
    for omitted in pool:
        subset = tuple(t for t in pool if t != omitted)
        rule_ssr, oracle_ssr, zero, best_single_ssr = evaluate(subset)
        loo.append({"omitted": omitted, "subset": list(subset),
                    "rule_ssr_percent": rule_ssr,
                    "per_sequence_oracle_ssr_percent": oracle_ssr,
                    "best_single_tracker_ssr_percent": best_single_ssr,
                    "rule_delta_vs_full_pp": rule_ssr - full_rule,
                    "per_sequence_oracle_delta_vs_full_pp": oracle_ssr - full_oracle,
                    "best_single_delta_vs_full_pp": best_single_ssr - full_best,
                    "sequences_zero_success": zero})
    return {"scope": "all 255 nonempty subsets of the 8 non-GMT trackers",
            "samples": {"subsets": 255, "sequences": len(task_ids), "trials_per_subset": 2000},
            "single_tracker_ssr": single_ssr,
            "by_size": summary, "leave_one_out": loo, "subsets": subset_rows}


def a3(data):
    assets = sorted(data.group0["skills"])
    categories = {a: data.group0["skills"][a]["category"] for a in assets}
    task_ids = list(data.tasks)
    budgets = [1, 2, 3, 5]
    repeats = 20

    # Regret is against the best of the 8 fixed trackers on the independent test lookup.
    best_counts = {task_id: max(success_counts(data, task_id, t) for t in data.pool)
                   for task_id in task_ids}

    def evaluate(rows_by_pair, seed_tag):
        records = build_records(rows_by_pair, assets, data.trackers)
        priors = category_priors(records, categories)
        counts, regrets, picks = {}, [], {}
        for task_id in task_ids:
            aid_list = data.task_assets(task_id)
            pick = None
            if aid_list is not None:
                pick = choose("choreo", aid_list, data.pool, records, priors, categories)
            picks[task_id] = pick
            count = success_counts(data, task_id, pick) if pick else 0
            counts[task_id] = count
            regrets.append((best_counts[task_id] - count) / len(SEEDS) * 100.0)
        return {"ssr": ssr(counts, data.tasks), "regret_pp": float(np.mean(regrets)),
                "picks": picks}

    baselines = {}
    all_rows = {(a, t): data.validation[(a, t)] for a in assets for t in data.trackers}
    baselines["full_30_record_pool"] = evaluate(all_rows, "full")
    group0_rows = {(a, t): [r for r in data.validation[(a, t)] if r["group"] == 0]
                   for a in assets for t in data.trackers}
    baselines["group0_3_record_pool"] = evaluate(group0_rows, "group0")

    results = {}
    for budget in budgets:
        runs = []
        for repeat in range(repeats):
            rng = np.random.default_rng(2026102203 + 100000 * budget + repeat)
            sampled = {}
            for pair, rows_ in all_rows.items():
                idx = rng.choice(len(rows_), size=budget, replace=False)
                sampled[pair] = [rows_[i] for i in idx]
            runs.append(evaluate(sampled, f"{budget}_{repeat}"))
        ssrs = [r["ssr"]["ssr_percent"] for r in runs]
        regrets = [r["regret_pp"] for r in runs]
        # Stability: modal tracker share per sequence over the 20 repeats.
        mode_shares, assigned_shares, consensus, rejected = [], [], 0, 0
        for task_id in task_ids:
            choices = [r["picks"][task_id] for r in runs]
            if all(c is None for c in choices):
                rejected += 1
                continue
            non_null = [c for c in choices if c is not None]
            counts_ = Counter(non_null)
            mode_shares.append(100.0 * counts_.most_common(1)[0][1] / len(choices))
            assigned_shares.append(100.0 * counts_.most_common(1)[0][1] / len(non_null))
            if len(set(choices)) == 1:
                consensus += 1
        results[str(budget)] = {
            "rollouts_per_pair": budget, "repeats": repeats,
            "ssr_mean_percent": float(np.mean(ssrs)), "ssr_sd_percent": float(np.std(ssrs, ddof=1)),
            "ssr_min_percent": float(np.min(ssrs)), "ssr_max_percent": float(np.max(ssrs)),
            "regret_mean_pp": float(np.mean(regrets)), "regret_sd_pp": float(np.std(regrets, ddof=1)),
            "stability_mode_share_mean_percent": float(np.mean(mode_shares)) if mode_shares else None,
            "stability_mode_share_given_assigned_percent": float(np.mean(assigned_shares)) if assigned_shares else None,
            "stability_consensus_sequences": consensus,
            "stability_consensus_percent": 100.0 * consensus / len(task_ids),
            "sequences_always_rejected": rejected,
        }
    cost = {"validation_rollouts": data.validation_count,
            "validation_episode_seconds": load(data.dir / "assignments.json")["validation_episode_seconds"],
            "gpu_hours": 0.0}
    cost["cpu_hours_summed"] = cost["validation_episode_seconds"] / 3600.0
    # Wall clock and the group-0-only assignment evidence are recorded in episode timestamps.
    all_start, all_end, group0_start, group0_end = [], [], [], []
    group0_seconds = 0.0
    group0_rollouts = 0
    for path in glob.glob(str(data.dir / "episodes/validation/*/episode.json")):
        episode = load(path)
        start = datetime.fromisoformat(episode["start_time"])
        end = datetime.fromisoformat(episode["end_time"])
        all_start.append(start)
        all_end.append(end)
        if episode.get("group") == 0:
            group0_start.append(start)
            group0_end.append(end)
            group0_seconds += float(episode.get("duration") or 0.0)
            group0_rollouts += 1
    if all_start:
        wall = (max(all_end) - min(all_start)).total_seconds() / 3600.0
        cost["wall_clock_hours_all_groups"] = wall
        cost["effective_parallelism_all_groups"] = (cost["validation_episode_seconds"] / 3600.0 / wall
                                                     if wall else None)
    if group0_start:
        wall0 = (max(group0_end) - min(group0_start)).total_seconds() / 3600.0
        cost["group0"] = {"rollouts": group0_rollouts, "episode_seconds": group0_seconds,
                          "cpu_hours_summed": group0_seconds / 3600.0,
                          "wall_clock_hours": wall0,
                          "effective_parallelism": (group0_seconds / 3600.0 / wall0 if wall0 else None)}
    cost["note"] = ("Recorded execution was CPU-only; no GPU was used. The 2,727 group-0 rollouts "
                    "form the frozen assignment evidence; all 27,270 validation rollouts include the "
                    "10-group stability study. Summed episode time exceeds wall clock because workers "
                    "ran in parallel.")

    summary = {
        "scope": "downsample the 30 independent validation records per asset-tracker pair",
        "samples": {"pairs": len(all_rows), "records_per_pair": 30, "repeats": repeats,
                    "budgets": budgets, "sequences": len(task_ids), "seeds": SEEDS},
        "baselines": {k: {"ssr_percent": v["ssr"]["ssr_percent"],
                          "by_length": v["ssr"]["by_length"],
                          "regret_pp": v["regret_pp"]} for k, v in baselines.items()},
        "budgets": results,
        "evidence_cost": cost,
    }
    return summary


def rankdata(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(list(x)), rankdata(list(y))
    mx, my = np.mean(rx), np.mean(ry)
    num = np.sum((np.array(rx) - mx) * (np.array(ry) - my))
    den = math.sqrt(np.sum((np.array(rx) - mx) ** 2) * np.sum((np.array(ry) - my) ** 2))
    return float(num / den) if den else None


def auroc(scores, labels):
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ranks = rankdata(scores)
    rank_sum = sum(r for r, y in zip(ranks, labels) if y)
    return float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def a4(data):
    assets = sorted(data.group0["skills"])
    rows = {(a, t): data.validation[(a, t)] for a in assets for t in data.trackers}
    admission = {}
    for asset in assets:
        admission[asset] = {}
        for tracker in data.trackers:
            rec = summarize_rows(rows[(asset, tracker)])
            admission[asset][tracker] = rec["admitted_runs"] / rec["runs"]

    combos = []
    for task_id in data.tasks:
        aid_list = data.task_assets(task_id)
        if aid_list is None:
            continue
        for tracker in data.pool:
            predicted = float(np.prod([admission[a][tracker] for a in aid_list]))
            successes = success_counts(data, task_id, tracker)
            combos.append({"sequence_id": task_id, "sequence_length": data.tasks[task_id]["sequence_length"],
                           "tracker": tracker, "predicted": predicted,
                           "actual_ssr_percent": 100.0 * successes / len(SEEDS),
                           "successes": successes})
    predicted = np.array([c["predicted"] for c in combos])
    actual = np.array([c["actual_ssr_percent"] for c in combos])

    # Equal-count deciles by predicted score; ties may straddle a bin boundary.
    order = np.argsort(predicted, kind="stable")
    bins = []
    for b in range(10):
        idx = order[b * len(order) // 10:(b + 1) * len(order) // 10]
        if len(idx) == 0:
            continue
        bins.append({"decile": b + 1, "combos": int(len(idx)),
                     "predicted_min": float(predicted[idx].min()),
                     "predicted_max": float(predicted[idx].max()),
                     "predicted_mean": float(predicted[idx].mean()),
                     "actual_ssr_percent": float(actual[idx].mean()),
                     "actual_trials": int(len(idx) * len(SEEDS)),
                     "actual_successes": int(sum(c["successes"] for c in (combos[i] for i in idx)))})

    trial_scores, trial_labels = [], []
    for combo in combos:
        for seed in SEEDS:
            trial_scores.append(combo["predicted"])
            trial_labels.append(bool(data.fixed.get((combo["sequence_id"], combo["tracker"], seed), False)))

    unique_predicted = sorted(set(round(float(x), 12) for x in predicted))
    # Tie-aware calibration: one row per distinct predicted value (rounded to 6 dp).
    grouped = defaultdict(list)
    for combo in combos:
        grouped[round(combo["predicted"], 6)].append(combo)
    calibration = []
    for value in sorted(grouped):
        group = grouped[value]
        calibration.append({"predicted": value, "combos": len(group),
                            "trials": len(group) * len(SEEDS),
                            "successes": sum(c["successes"] for c in group),
                            "actual_ssr_percent": 100.0 * sum(c["successes"] for c in group) / (len(group) * len(SEEDS))})
    return {
        "scope": "8 trackers x 400 sequences, product of 30-record per-asset admission rates",
        "samples": {"combos": len(combos), "trials": len(trial_labels),
                    "sequences_without_assets": sum(1 for t in data.tasks if data.task_assets(t) is None),
                    "trackers": data.pool, "seeds": SEEDS},
        "overall": {"predicted_mean": float(predicted.mean()),
                    "actual_ssr_percent": float(actual.mean()),
                    "combos_with_predicted_1": int(np.sum(predicted >= 1.0 - 1e-12)),
                    "distinct_predicted_values": len(unique_predicted)},
        "deciles": bins,
        "tie_aware_calibration": calibration,
        "auroc_trial_level": auroc(trial_scores, trial_labels),
        "spearman_combo_level": spearman(predicted, actual),
        "notes": [f"AUROC uses {len(trial_labels)} trial-level binary outcomes "
                  f"({len(combos)} combos x {len(SEEDS)} seeds).",
                  f"Spearman uses {len(combos)} combo-level predicted/actual SSR pairs.",
                  "The 12 sequences with no frozen asset are excluded (no product can be formed).",
                  f"Equal-count deciles split the {int(np.sum(predicted >= 1.0 - 1e-12))} combos "
                  "with predicted=1.0 across deciles 7-10; use tie_aware_calibration for the "
                  "unambiguous bin at predicted=1.0."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--only", nargs="*", choices=["A1", "A2", "A3", "A4"], default=["A1", "A2", "A3", "A4"])
    args = parser.parse_args()
    data = Data(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    payloads = {}
    if "A1" in args.only:
        payloads["A1"] = a1(data)
    if "A2" in args.only:
        payloads["A2"] = a2(data)
    if "A3" in args.only:
        payloads["A3"] = a3(data)
    if "A4" in args.only:
        payloads["A4"] = a4(data)
    for name, payload in payloads.items():
        payload["provenance"] = {
            "script": str(Path(__file__).relative_to(ROOT)),
            "data_dir": str(args.data_dir),
            "fixed_logs": str(args.data_dir / "episodes/fixed"),
            "adaptive_logs": str(args.data_dir / "episodes/adaptive"),
            "validation_logs": str(args.data_dir / "episodes/validation"),
        }
        write(args.out_dir / f"{name}.json", payload)
        print(f"wrote {args.out_dir / (name + '.json')}")


if __name__ == "__main__":
    main()
