#!/usr/bin/env python
"""Tracker-selection baselines for the CHOREO v3 per-instruction Tracker table.

Review question: of CHOREO's +10.95 pp over the best fixed Tracker
(HoloMotion), how much comes from per-instruction selection itself and how
much from the scoring rule?  Each selector picks one Tracker per instruction
from the *same* eligible pool CHOREO v3 ranked (group-0 independent
validation, 1-of-3 admission per action intersected over the sequence, same
wave overlay and post-hoc g15/g19 exclusion); only the score differs:

  success_only     max  sum_i s_ik / n_ik     (pooled validation success rate)
  wilson_only      max  sum_i L(s_ik, n_ik)   (per-action one-sided Wilson lower
                                               bound, runtime z = 1.645, summed)
  random_eligible  uniform over the eligible pool

Exact ties are broken uniformly at random.  Every eligible (instruction,
Tracker) pair is executed for the five test seeds with the unchanged v3 CHOREO
pipeline (``run_transition_ablation.py episode`` via the guarded pool of
``run_mainline400_ablation.py``), so the expected success of each selector over
its own random choices is exact.  CHOREO's own picks reuse the frozen v3 rows;
a stratified sample of them is re-executed and must match bit for bit.

Commands: prepare | pool | analyze
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mainline400_ablation as ram  # noqa: E402
import run_transition_ablation as rta  # noqa: E402
from execution_runtime.tracker.registry import (  # noqa: E402
    DEFAULT_ROUTING_CONFIG, wilson_lower_bound)
from choreo_paths import OUTPUTS  # noqa: E402

ROOT, FROZEN, V4 = rta.ROOT, ram.FROZEN, ram.V4_REFERENCE
SEEDS, LENGTHS = rta.SEEDS, rta.LENGTHS
PROTOCOL = "tracker_selection_baselines_20261115_v1"
DEFAULT_ROOT = OUTPUTS / PROTOCOL
RULES = ("success_only", "wilson_only", "random_eligible")
WILSON_Z = float(DEFAULT_ROUTING_CONFIG["success_lcb_z"])
TRACKER_ALIAS = {"from_w1_g1": "hact_g1"}  # same checkpoint; v3 executes hact_g1
RECHECK_PER_LENGTH = 25
STATS_SEED, BOOTSTRAP, RANDOMIZATIONS = 20261022, 2000, 10000
FIXED_BASELINE = "fixed:holomotion_g1"  # best fixed row of the paper table (v4 run)
OUTCOME_FIELDS = ("status", "success", "completed", "fall", "reject", "failure_category",
                  "observed_frames", "executed_trackers")
ARMS = (FIXED_BASELINE, "random_eligible", "success_only", "wilson_only", "choreo")
METRICS = ("sequence_mpjpe_m", "sequence_velocity_error_m_s")


def mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(values) / len(values) if values else None


def frozen_inputs() -> tuple:
    return (rta.load(FROZEN / "assignments.json"), rta.load(FROZEN / "manifest.json")["trackers"],
            rta.load(FROZEN / "assets.json"), rta.load(FROZEN / "tasks.json"))


def group0_evidence(frozen: dict, trackers: list) -> dict:
    """Per-(asset, tracker) group-0 validation records exactly as v3 read them.

    Mirrors transition_nogmt_study_20261105_v3/build_assignments.py: v4
    independent validation, v3 re-validation replacing the re-entered squat
    asset, and the accepted single-action overlay as the only wave evidence.
    """
    revalidated = set(frozen["revalidated_assets"])
    wave = frozen["wave_evidence"]
    rows = [row for row in map(rta.load, glob.glob(str(V4 / "episodes/validation/*/episode.json")))
            if row["asset_id"] not in revalidated]
    rows += list(map(rta.load, glob.glob(str(FROZEN / "episodes/validation/*/episode.json"))))
    grouped = collections.defaultdict(list)
    for row in rows:
        tracker = TRACKER_ALIAS.get(row["tracker"], row["tracker"])
        if row["group"] == 0 and tracker in trackers and row["asset_id"] != wave["asset_id"]:
            grouped[(row["asset_id"], tracker)].append(row)
    records = {}
    for (asset, tracker), subset in grouped.items():
        if len(subset) != 3:
            raise ValueError(f"expected 3 group-0 repeats for {asset}/{tracker}, got {len(subset)}")
        metrics = [row.get("selection_metrics", row.get("metrics", {})) for row in subset]
        records[f"{asset}|{tracker}"] = {
            "runs": 3, "successes": sum(bool(row["success"]) for row in subset),
            "mpjpe_m": mean(m.get("mpjpe_m") for m in metrics),
            "velocity_error_mps": mean(m.get("velocity_error_mps") for m in metrics),
            "source": "v3_revalidation" if asset in revalidated else "v4_independent_validation",
        }
    overlay = rta.load(ROOT / wave["source"])["skills"][wave["asset_id"]]["trackers"]
    for tracker in wave["trackers"]:
        error = overlay[tracker].get("tracking_error_mean")
        records[f"{wave['asset_id']}|{tracker}"] = {
            "runs": 5, "successes": 5, "mpjpe_m": error, "velocity_error_mps": error,
            "source": "single_action_overlay"}
    return records


def selection_table(records: dict, frozen: dict, trackers: list, assets: dict, tasks: list) -> dict:
    """Eligible pool, per-rule scores and tie sets for every instruction.

    Raises unless the reimplemented CHOREO v3 rule reproduces the frozen
    group-0 pool, scores and pick of all 400 instructions.
    """
    group0 = frozen["groups"][0]
    excluded = {(e["asset_id"], e["tracker"]) for e in frozen["post_hoc_tracker_exclusions"]}
    table = {}
    for task in tasks:
        ids = [assets[action]["asset_id"] for action in task["actions"]]
        scores = {}
        for tracker in trackers:
            per = [records.get(f"{asset}|{tracker}") for asset in ids]
            if any(p is None or p["successes"] < 1 or (asset, tracker) in excluded
                   for asset, p in zip(ids, per)):
                continue
            mpjpe = mean(p["mpjpe_m"] for p in per)
            velocity = mean(p["velocity_error_mps"] for p in per)
            if mpjpe is None or velocity is None:
                continue  # v3 drops candidates without finite tracking metrics
            successes, runs = sum(p["successes"] for p in per), sum(p["runs"] for p in per)
            scores[tracker] = {
                "successes": successes, "runs": runs, "success_rate": successes / runs,
                "wilson_sum": math.fsum(wilson_lower_bound(p["successes"], p["runs"], z=WILSON_Z)
                                        for p in per),
                "per_action": [[p["successes"], p["runs"]] for p in per],
                "mpjpe_m": mpjpe, "velocity_error_mps": velocity}
        pool = sorted(scores)
        choreo = min(pool, key=lambda t: (-scores[t]["success_rate"], scores[t]["mpjpe_m"],
                                          scores[t]["velocity_error_mps"], t)) if pool else None
        tie = {}
        if pool:
            best = max(Fraction(scores[t]["successes"], scores[t]["runs"]) for t in pool)
            tie["success_only"] = [t for t in pool
                                   if Fraction(scores[t]["successes"], scores[t]["runs"]) == best]
            best = max(scores[t]["wilson_sum"] for t in pool)
            tie["wilson_only"] = [t for t in pool if scores[t]["wilson_sum"] == best]
            tie["random_eligible"] = list(pool)
        frozen_task = group0[task["task_id"]]
        expected = frozen_task.get("tracker")
        frozen_scores = {s["tracker"]: s for s in frozen_task.get("scores", [])}
        if choreo != expected or set(pool) != set(frozen_scores) or any(
                abs(scores[t][f] - frozen_scores[t][f]) > 1e-12
                for t in pool for f in ("success_rate", "mpjpe_m", "velocity_error_mps")):
            raise ValueError(f"{task['task_id']}: reimplementation differs from frozen group 0 "
                             f"(pick {choreo} vs {expected}; pool {pool} vs {sorted(frozen_scores)})")
        table[task["task_id"]] = {
            "length": int(task["sequence_length"]), "actions": task["actions"],
            "asset_ids": ids, "pool": pool, "choreo": choreo, "tie_sets": tie, "scores": scores}
    return table


def recheck_sample(table: dict) -> list:
    """Stratified (task, seed) sample of CHOREO picks re-executed against frozen v3."""
    sample = []
    for length in LENGTHS:
        ids = sorted((t for t, e in table.items() if e["length"] == length and e["choreo"]),
                     key=lambda t: hashlib.sha256(f"{PROTOCOL}|{t}".encode()).hexdigest())
        sample += [[t, SEEDS[i % len(SEEDS)]] for i, t in enumerate(ids[:RECHECK_PER_LENGTH])]
    return sample


def make_job(task: dict, tracker: str, seed: int, phase: str, role: str) -> dict:
    variant = f"M_{tracker}"
    return {**task, "missing_actions": [], "phase": phase, "variant": variant,
            "sequence_id": task["task_id"], "method": variant, "tracker": tracker,
            "seed": int(seed), "transition_method": "choreo", "protocol": PROTOCOL,
            "group": role, "intensity_mps": 0.0, "task_scope": "assigned"}


def build_jobs(run_root: Path, phase: str) -> list:
    """Matrix cells not covered by frozen v3 rows, plus the re-check sample.

    Order is seed-major and longest-first with all Trackers of a (task, seed)
    adjacent, so any completed prefix stays balanced across Trackers.
    """
    selection = rta.load(run_root / "selection.json")
    tasks = {t["task_id"]: t for t in rta.load(FROZEN / "tasks.json")}
    entries = selection["tasks"]
    jobs = []
    if phase.startswith("smoke"):
        # One short off-pick cell per Tracker plus two re-check cells.
        for tracker in selection["trackers"]:
            task_id = next((t for t, e in sorted(entries.items(), key=lambda kv: (kv[1]["length"], kv[0]))
                            if tracker in e["pool"] and tracker != e["choreo"]), None)
            if task_id is not None:
                jobs.append(make_job(tasks[task_id], tracker, SEEDS[0], phase, "matrix"))
        for task_id, seed in selection["recheck"][:2]:
            jobs.append(make_job(tasks[task_id], entries[task_id]["choreo"], seed, phase, "recheck"))
        return jobs
    for task_id, entry in entries.items():
        for tracker in entry["pool"]:
            if tracker != entry["choreo"]:
                jobs += [make_job(tasks[task_id], tracker, seed, phase, "matrix") for seed in SEEDS]
    for task_id, seed in selection["recheck"]:
        jobs.append(make_job(tasks[task_id], entries[task_id]["choreo"], seed, phase, "recheck"))
    return sorted(jobs, key=lambda j: (SEEDS.index(j["seed"]), -j["sequence_length"],
                                       j["task_id"], j["tracker"], j["group"]))


def materialize_tracker_variants(run_root: Path, trackers: list, protocol: str, scope: str) -> None:
    """One variant directory per Tracker holding the frozen v3 inputs unchanged."""
    profiles = run_root / "profiles"
    profiles.mkdir()
    for source in sorted((FROZEN / "profiles").glob("*.yaml")):
        shutil.copyfile(source, profiles / source.name)
    config = yaml.safe_load((FROZEN / "harness.yaml").read_text())
    config.setdefault("trackers", {})["profiles_dir"] = str(profiles)
    manifest = rta.load(FROZEN / "manifest.json")
    manifest.update(run_id=protocol, scope=scope,
                    runtime_code="current working tree; see plan.json code and provenance/")
    for tracker in trackers:
        vdir = rta.variant_dir(run_root, f"M_{tracker}")
        vdir.mkdir(parents=True)
        for name in ("skills.yaml", "assets.json", "transitions.yaml", "tasks.json"):
            shutil.copyfile(FROZEN / name, vdir / name)
        (vdir / "harness.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        rta.write(vdir / "manifest.json", {**manifest, "run_id": f"{protocol}:M_{tracker}"})
        rta.write(vdir / "variant.json", {"tracker": tracker, "transition_method": "choreo",
                                          "overrides": {}, "intensity_mps": 0.0})


def prepare(run_root: Path) -> None:
    if run_root.exists() and any(run_root.iterdir()):
        raise ValueError("prepare requires a new run root")
    frozen, trackers, assets, tasks = frozen_inputs()
    records = group0_evidence(frozen, trackers)
    table = selection_table(records, frozen, trackers, assets, tasks)
    run_root.mkdir(parents=True, exist_ok=True)
    materialize_tracker_variants(run_root, trackers, PROTOCOL, (
        "per-instruction Tracker selection baselines in simulation; CHOREO v3 resources"))
    rta.write(run_root / "evidence_group0.json", records)
    rta.write(run_root / "selection.json", {
        "protocol": PROTOCOL, "trackers": trackers, "wilson_z": WILSON_Z,
        "recheck": recheck_sample(table), "tasks": table})
    code = ram.provenance(run_root)
    this = Path(__file__).resolve()
    code["source_sha256"][str(this.relative_to(ROOT))] = ram.sha256_file(this)
    jobs = build_jobs(run_root, "transition")
    rta.write(run_root / "plan.json", {
        "protocol": PROTOCOL, "created_at": rta.now(), "frozen_run": str(FROZEN),
        "seeds": list(SEEDS), "trackers": trackers, "rules": {
            "choreo": "frozen v3 group 0: pooled success rate, mean MPJPE, mean velocity error, ID",
            "success_only": "max pooled validation success rate; exact ties uniform at random",
            "wilson_only": f"max sum over actions of Wilson lower bound (z={WILSON_Z}); "
                           "exact ties uniform at random",
            "random_eligible": "uniform over the eligible pool"},
        "eligible_pool": "frozen v3 group-0 candidates (identical for every rule)",
        "matrix_cells": sum(len(e["pool"]) for e in table.values()),
        "reused_frozen_cells": sum(bool(e["choreo"]) for e in table.values()),
        "planned_trials": len(jobs),
        "planned_by_role": dict(collections.Counter(j["group"] for j in jobs)),
        "planned_by_tracker": dict(collections.Counter(j["tracker"] for j in jobs)),
        "code": code})
    print(json.dumps({"run_root": str(run_root), "planned_trials": len(jobs),
                      "by_role": dict(collections.Counter(j["group"] for j in jobs))}))


def retire_errors(run_root: Path, jobs: list) -> int:
    """Move infrastructure-error episodes aside so the pool re-executes them."""
    moved = 0
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for job in jobs:
        directory = ram.episode_dir(run_root, job)
        path = directory / "episode.json"
        if path.exists() and rta.load(path).get("status") == "error":
            target = run_root / "retired_errors" / job["variant"] / f"{directory.name}.{stamp}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(directory), str(target))
            moved += 1
    return moved


def pool(args) -> None:
    run_root = args.run_root.resolve()
    if args.phase != "transition" and not args.phase.startswith("smoke"):
        raise ValueError("phase must be 'transition' or start with 'smoke'")
    jobs = build_jobs(run_root, args.phase)
    retired = retire_errors(run_root, jobs) if args.retry_errors else 0
    result = run_pool(run_root, jobs, args)
    print(json.dumps({"retired_errors": retired, **{k: result[k] for k in (
        "state", "done", "queued", "errors", "stop_reason")}}))


def run_pool(run_root: Path, jobs: list, args) -> dict:
    """CPU-only ram.pool over an explicit job list (it owns load/disk/STOP/code guards)."""
    ram.ordered_jobs = lambda *_args, **_kwargs: jobs
    return ram.pool(run_root, args.phase, sorted({job["variant"] for job in jobs}), [], 0,
                    args.cpu_workers, args.min_free_gib, 3072, None, SEEDS, args.max_load,
                    args.stagger_s)


# ----------------------------------------------------------------------------- analysis

def paired_contrast(tids: list, lengths: dict, a: dict, b: dict) -> dict:
    """Task-level paired delta a - b; same procedure as the paper's +10.95 pp.

    Length-stratified, sequence-clustered bootstrap (percentile 95% CI) and a
    two-sided sign-randomization test, one fresh generator per contrast.
    """
    rng = np.random.default_rng(STATS_SEED)
    delta = np.array([a[t] - b[t] for t in tids], dtype=float)
    strata = [np.array([i for i, t in enumerate(tids) if lengths[t] == L]) for L in LENGTHS]
    strata = [s for s in strata if len(s)]
    draws = [float(delta[np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])].mean())
             for _ in range(BOOTSTRAP)]
    signs = rng.choice([-1.0, 1.0], size=(RANDOMIZATIONS, len(tids)))
    p = (1 + np.count_nonzero(np.abs((signs * delta).mean(axis=1)) >= abs(delta.mean()) - 1e-12)) \
        / (RANDOMIZATIONS + 1)
    return {"tasks": len(tids), "delta_pp": float(delta.mean() * 100),
            "ci95_pp": [float(np.quantile(draws, q) * 100) for q in (0.025, 0.975)],
            "p_two_sided": float(p),
            "by_length_delta_pp": {str(L): (float(np.mean(d) * 100) if d else None)
                                   for L in LENGTHS
                                   for d in [[a[t] - b[t] for t in tids if lengths[t] == L]]}}


def holm(items: list) -> None:
    running = 0.0
    for rank, item in enumerate(sorted(items, key=lambda x: x["p_two_sided"])):
        running = max(running, min(1.0, (len(items) - rank) * item["p_two_sided"]))
        item["holm_p"] = running


def fixed_baseline_rows() -> dict:
    """(task, seed) -> success of the paper's best fixed Tracker row (v4 run)."""
    rows = {}
    with (V4 / "results/raw_formal_episodes.jsonl").open() as handle:
        for line in handle:
            if f'"{FIXED_BASELINE}"' not in line:
                continue
            row = json.loads(line)
            if row.get("method") == FIXED_BASELINE:
                rows[(row["sequence_id"], int(row["seed"]))] = row
    return rows


def analyze(run_root: Path) -> dict:
    selection = rta.load(run_root / "selection.json")
    entries = selection["tasks"]
    frozen = ram.load_reference("ref_full")
    executed, recheck = {}, {}
    for path in glob.glob(str(run_root / "episodes/M_*/*/episode.json")):
        row = rta.load(path)
        if row.get("phase") != "transition":
            continue
        key = (row["sequence_id"], row["tracker"], int(row["seed"]))
        (recheck if row.get("group") == "recheck" else executed)[key] = row

    # Re-executed CHOREO picks must reproduce the frozen v3 rows.
    recheck_rows = []
    for task_id, seed in selection["recheck"]:
        row = recheck.get((task_id, entries[task_id]["choreo"], seed))
        ref = frozen[(task_id, seed)]
        if row is None:
            recheck_rows.append({"task_id": task_id, "seed": seed, "state": "missing"})
            continue
        same = all(row.get(f) == ref.get(f) for f in OUTCOME_FIELDS) and all(
            (row.get("metrics") or {}).get(m) == (ref.get("metrics") or {}).get(m)
            for m in ("sequence_mpjpe_m", "sequence_velocity_error_m_s"))
        recheck_rows.append({"task_id": task_id, "seed": seed,
                             "state": "match" if same else "mismatch"})

    def cell(task_id, tracker, seed):
        if tracker == entries[task_id]["choreo"]:
            return frozen[(task_id, seed)]
        return executed.get((task_id, tracker, seed))

    missing, errors = [], []
    for task_id, entry in entries.items():
        for tracker in entry["pool"]:
            for seed in SEEDS:
                row = cell(task_id, tracker, seed)
                if row is None:
                    missing.append([task_id, tracker, seed])
                elif row.get("status") == "error":
                    errors.append([task_id, tracker, seed, row.get("failure_category")])

    all_ids = [t["task_id"] for t in rta.load(FROZEN / "tasks.json")]  # paper bootstrap order
    lengths = {t: entries[t]["length"] for t in all_ids}
    fixed = fixed_baseline_rows()
    # The v4 fixed rows lack the wave asset and use the old squat_back entry
    # contract (analysis_outline_20261110 I1); the second scope removes both.
    differs = {ram.WAVE_ACTION} | {v["action"] for v in rta.load(
        FROZEN / "assignments.json")["revalidated_assets"].values()}
    scopes = {
        "all400": ("all 400 instructions; the paper's Table 2 scope", all_ids),
        "common_noSquat": (f"instructions without {sorted(differs)}: identical assets and entry "
                           "contracts in the v4 fixed run and the v3 pipeline",
                           [t for t in all_ids if not differs & set(entries[t]["actions"])]),
    }

    def choice_set(arm, entry):
        if arm == "choreo":
            return [entry["choreo"]] if entry["choreo"] else []
        return entry["tie_sets"].get(arm, [])

    def draws(arm, task_id, seed):
        """(weight, row) pairs realizing one arm on one (task, seed); weights sum to 1."""
        if arm == FIXED_BASELINE:
            return [(1.0, fixed.get((task_id, seed)))]
        trackers = choice_set(arm, entries[task_id])
        if not trackers:
            return [(1.0, None)]  # no eligible Tracker: assignment reject counts as failure
        return [(1.0 / len(trackers), cell(task_id, k, seed)) for k in trackers]

    def summarize(arm, ids):
        succ, fall, values = {}, {}, collections.defaultdict(list)
        for task_id in ids:
            s_seed, f_seed = [], []
            for seed in SEEDS:
                pairs = draws(arm, task_id, seed)
                s_seed.append(sum(w * bool(r and r.get("success") is True) for w, r in pairs))
                f_seed.append(sum(w * bool(r and r.get("fall") is True) for w, r in pairs))
                for w, r in pairs:
                    for metric in METRICS:
                        value = ((r or {}).get("metrics") or {}).get(metric)
                        if value is not None and math.isfinite(value):
                            values[(metric, lengths[task_id])].append((w, value))
                            values[metric].append((w, value))
            succ[task_id], fall[task_id] = float(np.mean(s_seed)), float(np.mean(f_seed))

        def weighted(key):
            pairs = values[key]
            return sum(w * v for w, v in pairs) / sum(w for w, _ in pairs) if pairs else None

        row = {
            "tasks": len(ids), "trials": len(ids) * len(SEEDS),
            "expected_successes": sum(succ.values()) * len(SEEDS),
            "ssr_percent": 100.0 * float(np.mean(list(succ.values()))),
            "fall_rate_percent": 100.0 * float(np.mean(list(fall.values()))),
            "by_length_ssr_percent": {str(L): 100.0 * float(np.mean(
                [succ[t] for t in ids if lengths[t] == L])) for L in LENGTHS},
            "by_length_fall_rate_percent": {str(L): 100.0 * float(np.mean(
                [fall[t] for t in ids if lengths[t] == L])) for L in LENGTHS},
            # Episode means over rows with finite metrics (observed prefixes of
            # failed rows included, unobserved/blocked rows excluded).
            **{metric: weighted(metric) for metric in METRICS},
            "by_length_metrics": {metric: {str(L): weighted((metric, L)) for L in LENGTHS}
                                  for metric in METRICS}}
        if arm != FIXED_BASELINE:
            assigned = [t for t in ids if entries[t]["pool"]]
            share = collections.Counter()
            for t in assigned:
                for k in choice_set(arm, entries[t]):
                    share[k] += 1.0 / len(choice_set(arm, entries[t]))
            row["expected_tracker_choices"] = dict(share.most_common())
            row["mean_choice_set_size"] = float(np.mean(
                [len(choice_set(arm, entries[t])) for t in assigned]))
            row["agreement_with_choreo_percent"] = 100.0 * float(np.mean(
                [(entries[t]["choreo"] in choice_set(arm, entries[t]))
                 / len(choice_set(arm, entries[t])) for t in assigned]))
        return row, succ

    def evaluate(ids):
        rows, per_task = {}, {}
        for arm in ARMS:
            rows[arm], per_task[arm] = summarize(arm, ids)

        def contrast(a, b):
            return {"contrast": f"{a} - {b}",
                    **paired_contrast(ids, lengths, per_task[a], per_task[b])}

        vs_choreo = [contrast("choreo", rule) for rule in RULES]
        decomposition = [contrast("random_eligible", FIXED_BASELINE),
                         contrast("success_only", "random_eligible"),
                         contrast("choreo", "success_only")]
        holm(vs_choreo)
        holm(decomposition)
        return {"tasks": len(ids), "rows": rows, "total_vs_fixed": contrast("choreo", FIXED_BASELINE),
                "paired_vs_choreo": vs_choreo, "decomposition_vs_fixed": decomposition,
                "per_task_expected_success": per_task}

    summary = {
        "protocol": PROTOCOL, "analyzed_at": rta.now(), "complete": not missing,
        "analysis_script_sha256": ram.sha256_file(Path(__file__).resolve()),
        "matrix": {"cells": sum(len(e["pool"]) for e in entries.values()) * len(SEEDS),
                   "missing": len(missing), "errors": len(errors),
                   "missing_examples": missing[:10], "error_examples": errors[:10]},
        "recheck": {"planned": len(recheck_rows),
                    **collections.Counter(r["state"] for r in recheck_rows),
                    "mismatches": [r for r in recheck_rows if r["state"] == "mismatch"]},
        "fixed_baseline": {"method": FIXED_BASELINE,
                           "source": str(V4 / "results/raw_formal_episodes.jsonl")},
        "wilson_equals_success_choice_sets": all(
            set(choice_set("wilson_only", e)) == set(choice_set("success_only", e))
            for e in entries.values()),
        "scopes": {name: {"definition": text, **evaluate(ids)}
                   for name, (text, ids) in scopes.items()},
        "notes": [
            "Expected values integrate each selector's random tie-break/draw exactly over the "
            "executed eligible matrix; physical trials are the five frozen test seeds.",
            "The reject instruction sequence_3_089_v0 has no eligible Tracker and fails for every "
            "selector (5/2000 trials).",
            "Fixed HoloMotion comes from the v4 run used in the paper table; CHOREO and all "
            "selectors come from the v3 pipeline (see analysis_outline_20261110 I1).",
            "Holm families: paired_vs_choreo (3) and decomposition_vs_fixed (3), per scope.",
        ],
    }
    out = run_root / "results"
    rta.write(out / "selection_baselines.json", summary)
    write_markdown(summary, out / "selection_baselines.md")
    return summary


def write_markdown(s: dict, path: Path) -> None:
    def f(v, d=2):
        return "N/A" if v is None else f"{v:.{d}f}"

    names = {FIXED_BASELINE: "固定 HoloMotion（表2，v4）", "random_eligible": "合格池内随机",
             "success_only": "仅验证成功率", "wilson_only": "仅 Wilson 下界",
             "choreo": "CHOREO（表2，v3 冻结）"}
    same = "完全相同" if s["wilson_equals_success_choice_sets"] else "不同"
    lines = [f"# 跟踪器选择基线（{s['protocol']}）", "",
             f"矩阵 {s['matrix']['cells']} 格：缺失 {s['matrix']['missing']}，错误 "
             f"{s['matrix']['errors']}；CHOREO 复核 {s['recheck'].get('match', 0)}/"
             f"{s['recheck']['planned']} 逐字段一致；仅 Wilson 与仅成功率的选择集合{same}。"]
    for scope, block in s["scopes"].items():
        lines += ["", f"## {scope}（{block['tasks']} 条指令 × 5 seed）", "", block["definition"], "",
                  "| 方法 | L=2 | L=3 | L=5 | L=8 | SSR | 跌倒率 | MPJPE(m) | 速度误差(m/s) | 与CHOREO同选 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm, row in block["rows"].items():
            b = row["by_length_ssr_percent"]
            agree = row.get("agreement_with_choreo_percent")
            agree = "—" if agree is None or arm == "choreo" else f"{f(agree, 1)}%"
            lines.append(f"| {names[arm]} | " + " | ".join(f(b[str(L)], 1) for L in LENGTHS)
                         + f" | {f(row['ssr_percent'])}% | {f(row['fall_rate_percent'])}% | "
                         f"{f(row['sequence_mpjpe_m'], 4)} | "
                         f"{f(row['sequence_velocity_error_m_s'], 4)} | {agree} |")
        lines += ["", "| 对比 | Δ(pp) | 95% CI | p | Holm p |", "|---|---:|---|---:|---:|"]
        for item in [block["total_vs_fixed"], *block["paired_vs_choreo"],
                     *block["decomposition_vs_fixed"]]:
            lo, hi = item["ci95_pp"]
            lines.append(f"| {item['contrast']} | {f(item['delta_pp'])} | [{f(lo)}, {f(hi)}] | "
                         f"{item['p_two_sided']:.4g} | {f(item.get('holm_p'), 4)} |")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    run = sub.add_parser("pool")
    run.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    run.add_argument("--phase", default="transition")
    run.add_argument("--cpu-workers", type=int, default=96)
    run.add_argument("--min-free-gib", type=float, default=15.0)
    run.add_argument("--max-load", type=float, default=0.0)
    run.add_argument("--stagger-s", type=float, default=1.0)
    run.add_argument("--retry-errors", action="store_true",
                     help="re-execute episodes whose status is 'error' (infrastructure)")
    ana = sub.add_parser("analyze")
    ana.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.run_root.resolve())
    elif args.command == "pool":
        pool(args)
    else:
        summary = analyze(args.run_root.resolve())
        print(json.dumps({k: summary[k] for k in ("complete", "matrix", "recheck")}, indent=1))


if __name__ == "__main__":
    main()
