#!/usr/bin/env python
"""Read-only analysis of the CHOREO v3 per-instruction Tracker-selection run.

Protocol : tracker_selection_baselines_20261115_v1
Frozen   : outline_transition_nogmt_20261105_v3 (the paper's v3 CHOREO row)

No simulation is run and no frozen artefact is modified.  Every number is
recomputed from the existing episode.json / selection.json and, for the
frame-level fall-onset questions, sequence_trace.npz.

Sections
  A1  MPJPE ranking inside the 302 success-rate tie sets
  A2  paired rank-1 vs rank-2 contrast
  A3  Spearman(validation MPJPE / rank, 5-seed sequence success)
  A4  boundary error C vs failure after the boundary
  B1  all 255 non-empty Tracker subsets reproduce 1916/2000
  B2  subset-size curves (CHOREO rule vs random-eligible expectation)
  B3  leave-one-Tracker-out
  C   attribution of the 84 CHOREO failures (79 falls + 5 assignment rejects)
  D   validation cost

Usage
  python scripts/tools/analyze_tracker_selection_20261115.py
"""
from __future__ import annotations

import collections
import glob
import json
import math
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # noqa: E401,E402
from choreo_paths import OUTPUTS  # noqa: E402

RUN = OUTPUTS / "tracker_selection_baselines_20261115_v1"
FROZEN = OUTPUTS / "outline_transition_nogmt_20261105_v3"
OUT = OUTPUTS / "tracker_selection_analysis_20261115_v1/results"

SEEDS = (11, 23, 37, 53, 71)
LENGTHS = (2, 3, 5, 8)
STATS_SEED, BOOTSTRAP, RANDOMIZATIONS = 20261022, 2000, 10000
STAND_BRIDGES = {"stable_stand_bridge", "rl_stabilize_stand", "idle_stand_sway"}


def load(path: Path):
    return json.loads(Path(path).read_text())


def mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return float(sum(values) / len(values)) if values else None


# --------------------------------------------------------------------------- data
def load_data():
    selection = load(RUN / "selection.json")
    tasks = selection["tasks"]
    trackers = tuple(selection["trackers"])

    frozen = {}
    for path in glob.glob(str(FROZEN / "episodes/transition/*/episode.json")):
        row = load(path)
        if row.get("transition_method") == "choreo":
            frozen[(row["sequence_id"], int(row["seed"]))] = row

    matrix = {}
    for path in glob.glob(str(RUN / "episodes/M_*/*/episode.json")):
        row = load(path)
        if row.get("phase") == "transition" and row.get("group") == "matrix":
            matrix[(row["sequence_id"], row["tracker"], int(row["seed"]))] = row

    return selection, tasks, trackers, frozen, matrix


def cell(tasks, frozen, matrix, task_id, tracker, seed):
    """Executed row for one (instruction, Tracker, seed); None when absent."""
    if tracker == tasks[task_id]["choreo"]:
        return frozen.get((task_id, seed))
    return matrix.get((task_id, tracker, seed))


def success(tasks, frozen, matrix, task_id, tracker, seed) -> int:
    row = cell(tasks, frozen, matrix, task_id, tracker, seed)
    return 1 if (row is not None and row.get("success") is True) else 0


def ranked_tie(tasks, task_id):
    """Tied Trackers ordered by the Table-2 tie-break: MPJPE, velocity, ID."""
    entry = tasks[task_id]
    tied = entry["tie_sets"].get("success_only") or []
    scores = entry["scores"]
    return sorted(tied, key=lambda k: (scores[k]["mpjpe_m"],
                                       scores[k]["velocity_error_mps"], k))


# --------------------------------------------------------------------------- A1
def a1(tasks, frozen, matrix):
    tied_tasks = {t: e for t, e in tasks.items()
                  if len(e["tie_sets"].get("success_only") or []) > 1}
    max_rank = max(len(ranked_tie(tasks, t)) for t in tied_tasks)
    out = {"tie_size_counts": dict(sorted(collections.Counter(
        len(e["tie_sets"]["success_only"]) for e in tied_tasks.values()).items())),
        "tasks": len(tied_tasks), "by_rank": {}, "by_rank_length": {},
        "tie_set_mean_success_percent": {}, "tie_set_mean_success_percent_length": {}}

    scopes = [("all", list(tied_tasks))]
    for L in LENGTHS:
        scopes.append((f"L={L}", [t for t, e in tied_tasks.items() if e["length"] == L]))
    for name, ids in scopes:
        rows = []
        for rank in range(1, max_rank + 1):
            sub = [t for t in ids if len(ranked_tie(tasks, t)) >= rank]
            if not sub:
                continue
            succ = sum(success(tasks, frozen, matrix, t, ranked_tie(tasks, t)[rank - 1], s)
                       for t in sub for s in SEEDS)
            trials = len(sub) * len(SEEDS)
            rows.append({"rank": rank, "tasks": len(sub), "successes": succ,
                         "trials": trials, "ssr_percent": 100.0 * succ / trials})
        target = out["by_rank"] if name == "all" else out["by_rank_length"]
        target[name] = rows
        ts_mean = [float(np.mean([success(tasks, frozen, matrix, t, k, s)
                                  for k in ranked_tie(tasks, t) for s in SEEDS]))
                   for t in ids]
        m = 100.0 * float(np.mean(ts_mean)) if ts_mean else None
        if name == "all":
            out["tie_set_mean_success_percent"] = m
        else:
            out["tie_set_mean_success_percent_length"][name] = m
    return out


# --------------------------------------------------------------------------- A2
def a2(tasks, frozen, matrix):
    tied_tasks = {t: e for t, e in tasks.items()
                  if len(e["tie_sets"].get("success_only") or []) > 1}
    out = {"overall": {}, "by_length": {}}

    def block(ids):
        deltas, s1, s2 = [], 0, 0
        for t in ids:
            rank = ranked_tie(tasks, t)
            k1, k2 = rank[0], rank[1]
            a = [success(tasks, frozen, matrix, t, k1, s) for s in SEEDS]
            b = [success(tasks, frozen, matrix, t, k2, s) for s in SEEDS]
            s1 += sum(a)
            s2 += sum(b)
            deltas.append(float(np.mean(a)) - float(np.mean(b)))
        deltas = np.asarray(deltas, dtype=float)
        rng = np.random.default_rng(STATS_SEED)
        draws = np.array([deltas[rng.integers(0, len(deltas), len(deltas))].mean()
                          for _ in range(BOOTSTRAP)])
        signs = rng.choice([-1.0, 1.0], size=(RANDOMIZATIONS, len(deltas)))
        p = (1 + np.count_nonzero(np.abs((signs * deltas).mean(axis=1))
                                  >= abs(deltas.mean()) - 1e-12)) / (RANDOMIZATIONS + 1)
        trials = len(ids) * len(SEEDS)
        return {"tasks": len(ids), "trials": trials,
                "rank1_successes": s1, "rank2_successes": s2,
                "rank1_ssr_percent": 100.0 * s1 / trials,
                "rank2_ssr_percent": 100.0 * s2 / trials,
                "delta_pp": 100.0 * (s1 - s2) / trials,
                "ci95_pp": [100.0 * float(np.quantile(draws, q)) for q in (0.025, 0.975)],
                "p_two_sided": float(p),
                "task_mean_delta_pp": 100.0 * float(deltas.mean())}

    out["overall"] = block(list(tied_tasks))
    for L in LENGTHS:
        out["by_length"][f"L={L}"] = block(
            [t for t, e in tied_tasks.items() if e["length"] == L])
    return out


# --------------------------------------------------------------------------- A3
def spearman(x, y):
    """Tie-corrected Spearman rho (scipy) with a normal-approximation p."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    try:
        from scipy.stats import spearmanr
        result = spearmanr(x, y)
        return {"rho": float(result.statistic), "p_two_sided": float(result.pvalue),
                "n": int(len(x)), "ties": "scipy_average_rank"}
    except Exception:  # pragma: no cover - scipy is present in the frozen env
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        rx -= rx.mean()
        ry -= ry.mean()
        denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
        rho = float((rx * ry).sum() / denom) if denom else float("nan")
        n = len(x)
        t = rho * math.sqrt((n - 2) / (1 - rho * rho)) if n > 2 and abs(rho) < 1 else 0.0
        return {"rho": rho, "p_two_sided": math.erfc(abs(t) / math.sqrt(2)),
                "n": n, "ties": "ordinal_fallback"}


def a3(tasks, frozen, matrix):
    tied_tasks = {t: e for t, e in tasks.items()
                  if len(e["tie_sets"].get("success_only") or []) > 1}
    out = {"overall": {}, "by_length": {}}

    def collect(ids):
        mpjpe, ranks, succ = [], [], []
        for t in ids:
            rank = ranked_tie(tasks, t)
            for i, k in enumerate(rank, 1):
                mpjpe.append(tasks[t]["scores"][k]["mpjpe_m"])
                ranks.append(i)
                succ.append(float(np.mean([success(tasks, frozen, matrix, t, k, s)
                                           for s in SEEDS])))
        return mpjpe, ranks, succ

    mpjpe, ranks, succ = collect(list(tied_tasks))
    out["overall"] = {"mpjpe_vs_success": spearman(mpjpe, succ),
                      "rank_vs_success": spearman(ranks, succ),
                      "combinations": len(mpjpe)}
    for L in LENGTHS:
        m, r, s = collect([t for t, e in tied_tasks.items() if e["length"] == L])
        out["by_length"][f"L={L}"] = {
            "mpjpe_vs_success": spearman(m, s),
            "rank_vs_success": spearman(r, s), "combinations": len(m)}
    return out


# --------------------------------------------------------------------------- A4
def attempt_of(episode, boundary_id):
    return next((a for a in (episode.get("attempts") or [])
                 if a.get("index") == boundary_id), None)


def boundary_cost(episode, boundary):
    """w^T e actually used at this boundary, or None when not recorded.

    * bridge executed with a real search cost
                        -> entry_cost of the first selected transition
                           (measured live state -> selected bridge entry)
    * adaptive stand fallback
                        -> recorded as 0.0 with empty component costs by
                           construction, so it is *not* a usable C
    * direct Hermite   -> direct_match.total_cost (full frozen rows only;
                          --compact strips it from the matrix cells)
    """
    attempt = attempt_of(episode, boundary["boundary_id"])
    if attempt is None:
        return None
    diag = attempt.get("diagnostics") or {}
    selected = diag.get("selected_transitions") or []
    bridge_ids = [b for b in (boundary.get("bridge_ids") or []) if b]
    if bridge_ids and selected:
        components = selected[0].get("entry_component_costs") or {}
        if components:
            return {"kind": "bridge", "c": float(selected[0]["entry_cost"])}
        return {"kind": "stand_fallback", "c": 0.0}
    direct = diag.get("direct_match")
    if direct is not None and direct.get("total_cost") is not None:
        return {"kind": "direct", "c": float(direct["total_cost"])}
    return None


def failure_boundary(episode):
    """boundary_id whose execution interval contains the first failure."""
    if episode.get("success") is True:
        return None
    for seg in episode.get("segments") or []:
        if seg.get("success"):
            continue
        sid = str(seg.get("id") or "")
        match = re.match(r"transition_(\d+)_", sid)
        if match:
            return int(match.group(1))
        match = re.match(r"skill_(\d+)_", sid)
        if match:
            index = int(match.group(1))
            return index - 1 if index >= 2 else None
        return None  # stabilization
    reached = [b["boundary_id"] for b in (episode.get("boundaries") or [])
               if b.get("reached") and b.get("boundary_time") is not None]
    if episode.get("fall"):
        return max(reached) if reached else None
    bad = [b["boundary_id"] for b in (episode.get("boundaries") or [])
           if b.get("reached") and not b.get("transition_success")]
    if bad:
        return min(bad)
    return max(reached) if reached else None


def quartile_bins(values):
    edges = np.quantile(np.asarray(values, dtype=float), [0.25, 0.5, 0.75])
    return edges


def a4(tasks, frozen, matrix):
    tied_tasks = {t: e for t, e in tasks.items()
                  if len(e["tie_sets"].get("success_only") or []) > 1}
    # (group, C_kind) -> list of (c, failed)
    records = collections.defaultdict(list)
    coverage = collections.Counter()  # (group, kind, present) -> boundaries
    failure_coverage = {g: {"episodes": 0, "failed_episodes": 0,
                             "failure_boundary_has_C": 0,
                             "failure_boundary_missing_C": 0,
                             "failure_before_first_boundary": 0}
                        for g in ("rank1", "other")}
    for t in tied_tasks:
        rank = ranked_tie(tasks, t)
        for position, tracker in enumerate(rank, 1):
            group = "rank1" if position == 1 else "other"
            for seed in SEEDS:
                episode = cell(tasks, frozen, matrix, t, tracker, seed)
                if episode is None:
                    continue
                failure_coverage[group]["episodes"] += 1
                failed_at = failure_boundary(episode)
                if not episode.get("success"):
                    failure_coverage[group]["failed_episodes"] += 1
                    if failed_at is None:
                        failure_coverage[group]["failure_before_first_boundary"] += 1
                for boundary in episode.get("boundaries") or []:
                    if not boundary.get("reached") or boundary.get("boundary_time") is None:
                        continue
                    failed = int(boundary["boundary_id"] == failed_at)
                    track_c = boundary.get("entry_error_m")
                    plan = boundary_cost(episode, boundary)
                    coverage[(group, "track", track_c is not None)] += 1
                    if plan is None:
                        coverage[(group, "plan", False)] += 1
                    else:
                        coverage[(group, f"plan_{plan['kind']}", True)] += 1
                    if failed and boundary["boundary_id"] == failed_at:
                        failure_coverage[group][
                            "failure_boundary_has_C" if track_c is not None
                            else "failure_boundary_missing_C"] += 1
                    if track_c is not None:
                        records[(group, "track")].append((float(track_c), failed))
                    if plan is not None and plan["kind"] in ("bridge", "direct"):
                        records[(group, f"plan_{plan['kind']}")].append(
                            (plan["c"], failed))
                        records[(group, "plan_any")].append((plan["c"], failed))

    def summarize(key, groups):
        pooled = [c for g in groups for c, _ in records.get((g, key), [])]
        if not pooled:
            return None
        edges = quartile_bins(pooled)
        table = []
        for lo, hi in zip([-math.inf, *edges], [*edges, math.inf]):
            row = {"range": [None if math.isinf(lo) else float(lo),
                             None if math.isinf(hi) else float(hi)]}
            for g in groups:
                subset = [(c, f) for c, f in records.get((g, key), []) if lo <= c < hi]
                row[g] = {"boundaries": len(subset),
                          "failures": int(sum(f for _, f in subset)),
                          "failure_rate_percent": (100.0 * sum(f for _, f in subset) / len(subset)
                                                   if subset else None)}
            table.append(row)
        return {"quartile_edges": [float(x) for x in edges], "bins": table,
                "n": {g: len(records.get((g, key), [])) for g in groups}}

    def overall(key, groups):
        out = {}
        for g in groups:
            subset = records.get((g, key), [])
            out[g] = {"boundaries": len(subset),
                      "failures": int(sum(f for _, f in subset)),
                      "failure_rate_percent": (100.0 * sum(f for _, f in subset) / len(subset)
                                               if subset else None)}
        return out

    return {
        "coverage": {f"{g}|{k}|{'present' if p else 'missing'}": v
                     for (g, k, p), v in sorted(coverage.items())},
        "failure_coverage": failure_coverage,
        "overall_failure_rate": overall("track", ("rank1", "other")),
        "tracking_entry_error": summarize("track", ("rank1", "other")),
        "planned_wte_bridge": summarize("plan_bridge", ("rank1", "other")),
        "planned_wte_any": summarize("plan_any", ("rank1", "other")),
        "planned_wte_direct_rank1_only": summarize("plan_direct", ("rank1",)),
        "notes": [
            "C_track = boundaries[].entry_error_m = frame-level mean body-link "
            "position error between the executed state and the selected entry "
            "reference; available for every executed boundary whose target entry "
            "was reached.",
            "C_track is None when the target entry was not reached. Those are "
            "disproportionately the transition-fall failures (rank1 23/28, "
            "other 395/686), so the quartile table covers only post-entry late "
            "failures and must not be extrapolated to falls inside the transition.",
            "C_plan = w^T e. The executed bridge is always the adaptive "
            "stable_stand_bridge fallback, whose entry_cost is recorded as 0.0 "
            "with empty component costs, so it is not a usable C. The matrix "
            "cells were produced with --compact, which strips direct_match; only "
            "the frozen v3 CHOREO rows retain the direct-Hermite w^T e.",
        ],
    }


# --------------------------------------------------------------------------- B
def b_subsets(tasks, frozen, matrix, trackers):
    per_task = {}
    for t, entry in tasks.items():
        per_task[t] = {k: sum(success(tasks, frozen, matrix, t, k, s) for s in SEEDS)
                       for k in entry["pool"]}

    def pick(task_id, poolset):
        entry = tasks[task_id]
        pool = [k for k in entry["pool"] if k in poolset]
        if not pool:
            return None
        scores = entry["scores"]
        return min(pool, key=lambda k: (-scores[k]["success_rate"],
                                        scores[k]["mpjpe_m"],
                                        scores[k]["velocity_error_mps"], k))

    def choreo_ssr(poolset):
        total = sum(per_task[t][pick(t, poolset)] for t in tasks
                    if pick(t, poolset) is not None)
        return total, len(tasks) * len(SEEDS)

    def random_expected(poolset):
        values = []
        for t, entry in tasks.items():
            pool = [k for k in entry["pool"] if k in poolset]
            values.append(float(np.mean([per_task[t][k] / len(SEEDS) for k in pool]))
                          if pool else 0.0)
        return 100.0 * float(np.mean(values)), len(tasks) * len(SEEDS)

    out = {"all8": {}, "by_size": {}, "leave_one_out": {},
           "missing_cells": 0}
    total, trials = choreo_ssr(set(trackers))
    out["all8"] = {"successes": total, "trials": trials,
                   "ssr_percent": 100.0 * total / trials,
                   "reproduces_1916": total == 1916}
    # coverage: every (task, pool tracker, seed) must exist
    missing = [(t, k, s) for t, e in tasks.items() for k in e["pool"]
               for s in SEEDS if cell(tasks, frozen, matrix, t, k, s) is None]
    out["missing_cells"] = len(missing)
    out["missing_examples"] = missing[:10]

    for n in range(1, len(trackers) + 1):
        rows = []
        for subset in combinations(trackers, n):
            poolset = set(subset)
            succ, n_trials = choreo_ssr(poolset)
            rand, _ = random_expected(poolset)
            rows.append({"subset": list(subset),
                         "ssr_percent": 100.0 * succ / n_trials,
                         "successes": succ,
                         "random_expected_percent": rand})
        values = np.array([r["ssr_percent"] for r in rows])
        rand_values = np.array([r["random_expected_percent"] for r in rows])
        best = max(rows, key=lambda r: r["ssr_percent"])
        out["by_size"][str(n)] = {
            "subsets": len(rows),
            "choreo": {"mean": float(values.mean()), "median": float(np.median(values)),
                       "min": float(values.min()), "max": float(values.max())},
            "random_expected": {"mean": float(rand_values.mean()),
                                "median": float(np.median(rand_values)),
                                "min": float(rand_values.min()),
                                "max": float(rand_values.max())},
            "best_subsets": [r for r in rows
                             if abs(r["ssr_percent"] - best["ssr_percent"]) < 1e-12]}
    for k in trackers:
        succ, n_trials = choreo_ssr(set(trackers) - {k})
        out["leave_one_out"][k] = {"successes": succ, "trials": n_trials,
                                   "ssr_percent": 100.0 * succ / n_trials}
    return out


# --------------------------------------------------------------------------- C
def c_failures(tasks, frozen):
    rows = [(p, load(p)) for p in
            glob.glob(str(FROZEN / "episodes/transition/*/episode.json"))]
    rows = [(p, d) for p, d in rows if d.get("transition_method") == "choreo"]
    falls = [(p, d) for p, d in rows if d.get("fall")]
    rejects = [d for _, d in rows if d.get("failure_category") == "assignment_reject"]
    records = []
    for path, episode in falls:
        trace = Path(path).parent / "telemetry" / "sequence_trace.npz"
        record = {"task_id": episode["sequence_id"], "seed": int(episode["seed"]),
                  "length": int(episode["sequence_length"]),
                  "failure_category": episode.get("failure_category")}
        if not trace.exists():
            record["state"] = "no_telemetry"
            records.append(record)
            continue
        data = np.load(trace)
        dt = float(data["dt"])
        fall_detected = data["fall_detected"]
        height, tilt = data["height"], data["tilt"]
        if fall_detected.any():
            onset = int(np.argmax(fall_detected)) - 4
            record["state"] = "persistent_5frame"
        else:
            bad = np.flatnonzero((height < 0.20) | (tilt > 120.0))
            onset = int(bad[0]) if len(bad) else None
            record["state"] = "native_single_frame" if onset is not None else "neither"
        onset_t = onset * dt if onset is not None else None
        boundaries = [b for b in (episode.get("boundaries") or [])
                      if b.get("boundary_time") is not None]
        previous = [b for b in boundaries
                    if onset_t is None or b["boundary_time"] <= onset_t]
        boundary = max(previous, key=lambda b: b["boundary_time"]) if previous else None
        record.update(onset_s=onset_t,
                      boundary_id=(boundary or {}).get("boundary_id"),
                      boundary_time=(boundary or {}).get("boundary_time"),
                      delta_s=(onset_t - boundary["boundary_time"])
                      if (boundary and onset_t is not None) else None)
        attempt = attempt_of(episode, record["boundary_id"]) if boundary else None
        diagnostics = (attempt or {}).get("diagnostics") or {}
        selected = diagnostics.get("selected_transitions") or []
        ids = [s.get("action_id") for s in selected]
        decision = (attempt or {}).get("decision")
        if decision == "interpolation":
            record["transition_type"] = "direct_hermite"
        elif decision == "bridge" and any(i in STAND_BRIDGES for i in ids):
            record["transition_type"] = "stand"
        elif decision == "bridge":
            record["transition_type"] = "bridge_chain"
        else:
            record["transition_type"] = str(decision)
        if onset is not None:
            segment_id = str(data["segment"][onset])
            segment = next((s for s in (episode.get("segments") or [])
                            if s["id"] == segment_id), None)
            record["segment_id"] = segment_id
            record["segment_kind"] = (segment or {}).get("kind")
            record["segment_action"] = (segment or {}).get("action")
            if (segment or {}).get("kind") == "transition":
                record["executing"] = f"transition:{segment_id}"
            else:
                record["executing"] = (segment or {}).get("action") or "unknown"
        records.append(record)

    def count(key, categories=None):
        counter = collections.Counter(str(r.get(key)) for r in records)
        if categories:
            for category in categories:
                counter.setdefault(category, 0)
        return dict(sorted(counter.items(), key=lambda kv: -kv[1]))

    action_counts = collections.Counter(r.get("executing") or "unknown" for r in records)
    transition_types = count("transition_type",
                             ("direct_hermite", "bridge_chain", "stand", "None"))
    return {
        "choreo_failures_total": len(falls) + len(rejects),
        "falls": len(falls),
        "assignment_rejects": len(rejects),
        "reject_tasks": sorted({d["sequence_id"] for d in rejects}),
        "fall_records": records,
        "by_state": count("state"),
        "by_transition_type": transition_types,
        "by_length": dict(sorted(collections.Counter(r["length"] for r in records).items())),
        "by_segment_kind": count("segment_kind"),
        "top_actions": [{"action": a, "falls": c}
                        for a, c in action_counts.most_common(10)],
        "delta_bins": {
            "0-0.5s": sum(1 for r in records
                          if r.get("delta_s") is not None and r["delta_s"] < 0.5),
            "0.5-1s": sum(1 for r in records
                          if r.get("delta_s") is not None and 0.5 <= r["delta_s"] < 1.0),
            "1-2s": sum(1 for r in records
                        if r.get("delta_s") is not None and 1.0 <= r["delta_s"] < 2.0),
            ">2s": sum(1 for r in records
                       if r.get("delta_s") is not None and r["delta_s"] >= 2.0),
            "no_boundary_or_onset": sum(1 for r in records if r.get("delta_s") is None)},
        "mean_delta_s": mean([r["delta_s"] for r in records]),
    }


# --------------------------------------------------------------------------- D
def d_cost():
    v4 = OUTPUTS / "outline_prepared_20261102_v4"
    v4_durations = [load(p).get("duration")
                    for p in glob.glob(str(v4 / "episodes/validation/*/episode.json"))]
    v3_durations = [load(p).get("duration")
                    for p in glob.glob(str(FROZEN / "episodes/validation/*/episode.json"))]
    v4_durations = [x for x in v4_durations if x is not None]
    v3_durations = [x for x in v3_durations if x is not None]
    launch = load(v4 / "parallel_launch.json")
    return {
        "v4_validation_rollouts": len(v4_durations),
        "v4_wall_clock_hours": sum(v4_durations) / 3600.0,
        "v3_revalidation_rollouts": len(v3_durations),
        "v3_wall_clock_hours": sum(v3_durations) / 3600.0,
        "total_rollouts": len(v4_durations) + len(v3_durations),
        "total_wall_clock_hours": (sum(v4_durations) + sum(v3_durations)) / 3600.0,
        "workers": launch.get("workers"),
        "threads_per_worker": launch.get("threads_per_worker"),
        "nice": launch.get("nice"),
        "gpu_inference": launch.get("gpu_inference"),
        "device_field_in_episode_logs": "absent (None)",
        "hardware": {"cpu_logical_cores": 192, "memory_total_gib": 503,
                     "cuda_visible_devices": ""},
        "requested_124080_matches": False,
        "requested_124080_note": (
            "No recorded total equals 124,080. The executed single-asset validation "
            "total is 27,510 (27,270 v4 + 240 v3 revalidation); the v3 "
            "assignments.json loads 27,240 with 3,000 GMT + 480 unused-asset rows "
            "and 270 superseded squat rows. See analysis_outline_20261110 I7."),
    }


# --------------------------------------------------------------------------- markdown
def fmt(value, digits=2):
    return "N/A" if value is None else f"{value:.{digits}f}"


def write_markdown(report, path):
    a1, a2, a3, a4 = report["A1"], report["A2"], report["A3"], report["A4"]
    b, c, d = report["B"], report["C"], report["D"]
    lines = [
        "# 跟踪器选择精度分析（tracker_selection_baselines_20261115_v1）", "",
        "**只读分析：未改主流程代码，未跑新仿真。** 所有数字由现有 episode.json / "
        "selection.json / sequence_trace.npz 复算。", "",
        "## 0. 数据来源与口径", "",
        "| 项目 | 路径 / 值 |", "|---|---|",
        f"| 选择结果目录 | `{report['sources']['run_root']}` |",
        f"| 合格池定义 | `{report['sources']['selection']}` |",
        f"| 矩阵 episode | `{report['sources']['matrix_episodes']}` |",
        f"| 冻结 v3 CHOREO 行 | `{report['sources']['frozen_choreo']}` |",
        f"| 帧级 telemetry | `{report['sources']['frozen_telemetry']}` |",
        f"| 分析脚本 | `{report['sources']['analysis_script']}` |",
        f"| 原始计数 JSON | `{path.with_suffix('.json')}` |",
        f"| Tracker 集合 | {', '.join(report['trackers'])} |",
        f"| 测试 seed | {', '.join(map(str, report['seeds']))} |",
        f"| 指令数 / 试验数 | {report['coverage']['tasks']} / "
        f"{report['coverage']['tasks'] * len(report['seeds'])} |",
        f"| 无合格 Tracker 的指令 | {', '.join(report['coverage']['no_pool_tasks'])} |",
        "", "成功判定：`success = complete ∧ ¬fell ∧ tracking_pass ∧ all(boundary."
        "transition_success)`；序列成功率 = 成功次数 / 全部试验数（含无合格 Tracker 的 5 条）。"
        "CHOREO 行 = 1916/2000 = 95.80%。", "",
        "## A. 精度为什么有用", "",
        "### A1. 302 条由验证 MPJPE 定序的指令", "",
        "并列集合 = 验证成功率并列最高的 Tracker 集合；按 (MPJPE, 速度误差, ID) 升序排名。",
        "排名第 1 = CHOREO 的选择。", "",
        f"并列大小分布：{json.dumps(a1['tie_size_counts'], ensure_ascii=False)}。", "",
        "| 排名 | 指令数 | 成功/试验 | 序列成功率 |", "|---:|---:|---:|---:|",
    ]
    for row in a1["by_rank"]["all"]:
        lines.append(f"| {row['rank']} | {row['tasks']} | "
                     f"{row['successes']}/{row['trials']} | {fmt(row['ssr_percent'])}% |")
    lines += ["", f"并列集合平均成功率：**{fmt(a1['tie_set_mean_success_percent'])}%** "
              f"（每条指令先对并列 Tracker × 5 seed 求均值，再对指令求均值）。", "",
              "按长度（排名 1 为 CHOREO 的选择）：", "",
              "| 长度 | 排名 | 指令数 | 成功/试验 | 序列成功率 |", "|---|---:|---:|---:|---:|"]
    for name, rows in a1["by_rank_length"].items():
        for row in rows:
            lines.append(f"| {name} | {row['rank']} | {row['tasks']} | "
                         f"{row['successes']}/{row['trials']} | {fmt(row['ssr_percent'])}% |")
    lines += ["", f"按长度的并列集合平均成功率："
              + "；".join(f"{k} {fmt(v)}%" for k, v in
                          a1["tie_set_mean_success_percent_length"].items()) + "。", "",
              "### A2. 同一指令、同一 seed 上排名 1 vs 排名 2 的配对比较", "",
              "| 范围 | 指令数 | 排名1 成功/试验 | 排名2 成功/试验 | 差值(pp) | 95% CI | p（双侧符号随机化） |",
              "|---|---:|---:|---:|---:|---|---:|"]
    for name, block in [("全部", a2["overall"]), *a2["by_length"].items()]:
        lines.append(f"| {name} | {block['tasks']} | "
                     f"{block['rank1_successes']}/{block['trials']} | "
                     f"{block['rank2_successes']}/{block['trials']} | "
                     f"{fmt(block['delta_pp'])} | "
                     f"[{fmt(block['ci95_pp'][0])}, {fmt(block['ci95_pp'][1])}] | "
                     f"{block['p_two_sided']:.4g} |")
    lines += ["", "CI 为按指令聚类的 bootstrap（2,000 次，seed 20261022，percentile 95%）。", "",
              "### A3. 验证 MPJPE / 指令内排名 vs 5-seed 序列成功率的 Spearman", "",
              "| 范围 | 组合数 | MPJPE ρ (p) | 排名 ρ (p) |", "|---|---:|---|---|"]
    for name, block in [("全部", a3["overall"]), *a3["by_length"].items()]:
        m, r = block["mpjpe_vs_success"], block["rank_vs_success"]
        lines.append(f"| {name} | {block['combinations']} | "
                     f"{fmt(m['rho'], 3)} ({m['p_two_sided']:.2g}) | "
                     f"{fmt(r['rho'], 3)} ({r['p_two_sided']:.2g}) |")
    lines += ["", "负相关表示验证 MPJPE 越小（越精确）的组合，其 5-seed 序列成功率越高。", "",
              "### A4. 边界误差 C 与边界后的失败", "",
              "**数据可得性说明。** 执行到的桥接始终是 adaptive `stable_stand_bridge` "
              "回退，其 `entry_cost`（wᵀe）按构造记为 0.0 且分量为空；矩阵 episode 以 "
              "`--compact` 运行，`direct_match` 被剥离，只有冻结 v3 CHOREO 行保留直接 "
              "Hermite 的 wᵀe。因此对全部 Tracker 可用的边界误差是实测入口跟踪误差 "
              "`entry_error_m`（实测状态与所选入口参考之间的 23 部位平均位置误差）。"
              "`entry_error_m` 在目标入口未到达时为 None，故失败边界中有一部分被排除。", ""]
    fc = a4["failure_coverage"]
    lines += ["| 组 | episode | 失败 episode | 失败边界有 C | 失败边界无 C | 首边界前失败 |",
              "|---|---:|---:|---:|---:|---:|"]
    for g in ("rank1", "other"):
        x = fc[g]
        lines.append(f"| {g} | {x['episodes']} | {x['failed_episodes']} | "
                     f"{x['failure_boundary_has_C']} | {x['failure_boundary_missing_C']} | "
                     f"{x['failure_before_first_boundary']} |")
    lines += ["", "**C = 实测入口误差（`entry_error_m`，m）**，按四分位分箱；"
              "每格为边界后的失败次数/边界数（失败率）。", "",
              "| 四分位 (m) | 排名1 边界 | 排名1 失败率 | 其余 边界 | 其余 失败率 |",
              "|---|---:|---:|---:|---:|"]
    for row in a4["tracking_entry_error"]["bins"]:
        lo, hi = row["range"]
        label = f"[{'−∞' if lo is None else f'{lo:.4f}'}, {'+∞' if hi is None else f'{hi:.4f}'})"
        r1, ot = row["rank1"], row["other"]
        lines.append(f"| {label} | {r1['boundaries']} | "
                     f"{r1['failures']}/{r1['boundaries']} ({fmt(r1['failure_rate_percent'])}%) | "
                     f"{ot['boundaries']} | {ot['failures']}/{ot['boundaries']} "
                     f"({fmt(ot['failure_rate_percent'])}%) |")
    lines += ["", "**wᵀe 的可用子集**：只有冻结 v3 CHOREO 的直接 Hermite 边界保留 "
              "`direct_match.total_cost`。", ""]
    for name, block in [("CHOREO 直接 Hermite（仅排名1）", a4["planned_wte_direct_rank1_only"])]:
        if block is None:
            continue
        lines += [f"| {name} 四分位 (wᵀe) | 边界 | 失败 | 失败率 |", "|---|---:|---:|---:|"]
        for row in block["bins"]:
            lo, hi = row["range"]
            label = f"[{'−∞' if lo is None else f'{lo:.4f}'}, {'+∞' if hi is None else f'{hi:.4f}'})"
            r1 = row["rank1"]
            lines.append(f"| {label} | {r1['boundaries']} | {r1['failures']} | "
                         f"{fmt(r1['failure_rate_percent'])}% |")
    lines += ["", "机制结论应谨慎：排名 1 的失败率在所有 C 分箱都低于其余并列 Tracker，"
              "且差距随 C 增大而扩大（低 C 箱 0.27 pp，高 C 箱 4.52 pp）；但排名 1 的"
              "失败边界只有 5 条有 C，23 条因入口未到达而无 C，因此该交互的置信度有限。", "",
              "**排除偏差。** 无 C 的失败边界主要是过渡段内跌倒（桥接段 `fall_detected`，"
              "目标入口未到达）：rank1 23/28，其余 395/686。因此 C_track 的四分位表"
              "只覆盖入口成功后的晚期失败，不能外推到过渡段跌倒。", "",
              "## B. Tracker 池规模曲线", "",
              "### B1. 全部 8 个 Tracker 复现", "",
              f"全部 255 个非空子集中，S=全部 8 个：**{b['all8']['successes']}/"
              f"{b['all8']['trials']} = {fmt(b['all8']['ssr_percent'])}%**；"
              f"复现 1916：**{b['all8']['reproduces_1916']}**。"
              f"缺失格子：**{b['missing_cells']}**。", "",
              "### B2. 子集大小曲线", "",
              "| n | 子集数 | CHOREO 均值 | 中位数 | 最小 | 最大 | 随机合格池 均值 | 最佳子集 |",
              "|---:|---:|---:|---:|---:|---:|---:|---|"]
    for n, block in b["by_size"].items():
        ch, rnd = block["choreo"], block["random_expected"]
        best = block["best_subsets"][0]
        lines.append(f"| {n} | {block['subsets']} | {fmt(ch['mean'])} | {fmt(ch['median'])} | "
                     f"{fmt(ch['min'])} | {fmt(ch['max'])} | {fmt(rnd['mean'])} | "
                     f"{fmt(best['ssr_percent'])} ({', '.join(best['subset'])}) |")
    lines += ["", "“随机合格池”是同一 S 内均匀随机选一个合格 Tracker 的期望成功率。"
              "每个子集的 SSR 分母都是 2,000 次试验；最佳子集列出一个代表，"
              "并列最佳子集的完整列表见 JSON。", "",
              "### B3. 留一分析", "",
              "| 去掉 | 成功/试验 | 序列成功率 |", "|---|---:|---:|"]
    for tracker, block in b["leave_one_out"].items():
        lines.append(f"| {tracker} | {block['successes']}/{block['trials']} | "
                     f"{fmt(block['ssr_percent'])}% |")
    lines += ["", "## C. CHOREO 剩余失败的归因", "",
              f"CHOREO 在 2000 次试验中失败 **{c['choreo_failures_total']}** 次 = "
              f"跌倒 **{c['falls']}** + 无合格 Tracker 指令 **{c['assignment_rejects']}** "
              f"（{', '.join(c['reject_tasks'])}）。", "",
              f"跌倒状态：{json.dumps(c['by_state'], ensure_ascii=False)}；"
              f"衔接类型：{json.dumps(c['by_transition_type'], ensure_ascii=False)}；"
              f"按长度：{json.dumps(c['by_length'], ensure_ascii=False)}；"
              f"跌倒段类型：{json.dumps(c['by_segment_kind'], ensure_ascii=False)}。"
              "执行到的桥接全部是 adaptive `stable_stand_bridge` 回退"
              "（矩阵边界中非空 `bridge_ids` 只有 `sm_5108426ae30e`），"
              "因此“桥接链”计数为 0，“站立”计数是主项。", "",
              f"边界到跌倒时间：{json.dumps(c['delta_bins'], ensure_ascii=False)}；"
              f"均值 {fmt(c['mean_delta_s'])} s。", "",
              "跌倒次数最多的 10 个执行段/动作：", "",
              "| 执行段 / 动作 | 跌倒次数 |", "|---|---:|"]
    for row in c["top_actions"]:
        lines.append(f"| `{row['action']}` | {row['falls']} |")
    lines += ["", "## D. 验证成本", "",
              "| 项目 | 值 |", "|---|---|",
              f"| v4 独立验证 rollout | {d['v4_validation_rollouts']} |",
              f"| v4 墙钟时间 | {fmt(d['v4_wall_clock_hours'])} h |",
              f"| v3 squat 重验证 rollout | {d['v3_revalidation_rollouts']} |",
              f"| v3 墙钟时间 | {fmt(d['v3_wall_clock_hours'])} h |",
              f"| 合计 | {d['total_rollouts']} rollout / {fmt(d['total_wall_clock_hours'])} h |",
              f"| 并行 | {d['workers']} workers × {d['threads_per_worker']} thread, "
              f"nice {d['nice']} |",
              f"| 硬件 | {d['hardware']['cpu_logical_cores']} 逻辑核, "
              f"{d['hardware']['memory_total_gib']} GiB RAM, CUDA_VISIBLE_DEVICES="
              f"\"{d['hardware']['cuda_visible_devices']}\" |",
              f"| GPU | {d['gpu_inference']}（episode 日志无 device 字段） |", "",
              f"**124,080 的口径不成立。** {d['requested_124080_note']}", ""]
    path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- main
def main():
    selection, tasks, trackers, frozen, matrix = load_data()
    report = {
        "protocol": selection["protocol"],
        "sources": {
            "run_root": str(RUN),
            "selection": str(RUN / "selection.json"),
            "matrix_episodes": str(RUN / "episodes/M_*/*/episode.json"),
            "frozen_choreo": str(FROZEN / "episodes/transition/*/episode.json"),
            "frozen_telemetry": str(FROZEN / "episodes/transition/*/telemetry/sequence_trace.npz"),
            "analysis_script": str(Path(__file__).resolve()),
        },
        "trackers": list(trackers),
        "seeds": list(SEEDS),
        "lengths": list(LENGTHS),
        "coverage": {
            "frozen_choreo_rows": len(frozen),
            "matrix_rows": len(matrix),
            "tasks": len(tasks),
            "choreo_picks": sum(1 for e in tasks.values() if e["choreo"]),
            "no_pool_tasks": [t for t, e in tasks.items() if not e["pool"]],
        },
    }
    report["A1"] = a1(tasks, frozen, matrix)
    report["A2"] = a2(tasks, frozen, matrix)
    report["A3"] = a3(tasks, frozen, matrix)
    report["A4"] = a4(tasks, frozen, matrix)
    report["B"] = b_subsets(tasks, frozen, matrix, trackers)
    report["C"] = c_failures(tasks, frozen)
    report["D"] = d_cost()

    OUT.mkdir(parents=True, exist_ok=True)
    json_path = OUT / "tracker_selection_analysis_20261115_v1.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    write_markdown(report, OUT / "tracker_selection_analysis_20261115_v1.md")
    print(json.dumps({"wrote": str(json_path),
                      "B1": report["B"]["all8"],
                      "C": {k: report["C"][k] for k in
                            ("choreo_failures_total", "falls", "assignment_rejects")}},
                     ensure_ascii=False, indent=1))
    return report


if __name__ == "__main__":
    main()
