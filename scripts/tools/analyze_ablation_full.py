#!/usr/bin/env python
"""Summarise the full Part B run (phase == transition) and test the paired
differences against frozen Full CHOREO / between methods.

Data:   outputs/transition_ablation_20261110_v1/episodes/<variant>/*/episode.json
        outputs/outline_prepared_20261102_v4/episodes/adaptive/*/episode.json
Output: outputs/transition_ablation_20261110_v1/full_report.json

No simulation is started.  All rates are descriptive; paired tests are exact
McNemar on discordant trials and a sequence-clustered, length-stratified
bootstrap for the confidence interval.
"""
import argparse
from collections import Counter, defaultdict
import glob
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "outputs/transition_ablation_20261110_v1"
DEFAULT_FROZEN = ROOT / "outputs/outline_prepared_20261102_v4"
LENGTHS = (2, 3, 5, 8)


def load_rows(run_root):
    out = defaultdict(dict)
    for path in glob.glob(str(run_root / "episodes" / "*" / "*" / "episode.json")):
        row = json.loads(Path(path).read_text())
        if row.get("phase") != "transition":
            continue
        out[row["variant"]][(row["sequence_id"], row["seed"])] = row
    return out


def frozen_rows(frozen_root):
    out = {}
    for path in glob.glob(str(frozen_root / "episodes/adaptive/*/episode.json")):
        row = json.loads(Path(path).read_text())
        out[(row["sequence_id"], row["seed"])] = row
    return out


def mcnemar_exact(gains, losses):
    n = gains + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(gains, losses) + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def paired_bootstrap(rows, iterations=2000, seed=20261022):
    """rows: list of dicts with task_id, length, diff (variant - reference)."""
    by_task = defaultdict(list)
    length_by_task = {}
    for row in rows:
        by_task[row["task_id"]].append(row["diff"])
        length_by_task[row["task_id"]] = row["length"]
    strata = []
    for length in LENGTHS:
        ids = [task for task in by_task if length_by_task[task] == length]
        if ids:
            strata.append(sorted(ids))
    rng = random.Random(seed)
    draws = []
    for _ in range(iterations):
        picked = [task for ids in strata for task in rng.choices(ids, k=len(ids))]
        values = [d for task in picked for d in by_task[task]]
        draws.append(100.0 * sum(values) / len(values))
    draws.sort()

    def quantile(p):
        index = (len(draws) - 1) * p
        lo = int(math.floor(index))
        hi = min(lo + 1, len(draws) - 1)
        frac = index - lo
        return draws[lo] * (1 - frac) + draws[hi] * frac

    diffs = [d for values in by_task.values() for d in values]
    return {
        "delta_pp": 100.0 * sum(diffs) / len(diffs),
        "ci95_pp": [quantile(0.025), quantile(0.975)],
        "iterations": iterations,
        "seed": seed,
        "clustered_by_sequence": True,
        "stratified_by_length": True,
    }


def paired(variant, reference, name, ref_name):
    """Paired comparison on keys where both rows exist and are not blocked."""
    shared = [
        key for key in variant
        if key in reference
        and variant[key].get("status") != "blocked"
        and reference[key].get("status") != "blocked"
    ]
    rows = []
    gains = losses = 0
    for key in shared:
        a = bool(variant[key].get("success"))
        b = bool(reference[key].get("success"))
        gains += a and not b
        losses += b and not a
        rows.append({
            "task_id": variant[key]["sequence_id"],
            "length": int(variant[key]["sequence_length"]),
            "diff": int(a) - int(b),
        })
    return {
        "variant": name,
        "reference": ref_name,
        "shared_trials": len(shared),
        "variant_successes": sum(bool(variant[k].get("success")) for k in shared),
        "reference_successes": sum(bool(reference[k].get("success")) for k in shared),
        "gains": gains,
        "losses": losses,
        "net": gains - losses,
        "mcnemar_exact_p": mcnemar_exact(gains, losses),
        **paired_bootstrap(rows),
    }


def counts(rows):
    vals = list(rows.values())
    durations = [r["duration"] for r in vals
                 if r.get("duration") and r.get("status") != "blocked"]
    return {
        "trials": len(vals),
        "completed": sum(r.get("status") == "completed" for r in vals),
        "blocked": sum(r.get("status") == "blocked" for r in vals),
        "successes": sum(r.get("success") is True for r in vals),
        "falls": sum(r.get("fall") is True for r in vals),
        "mean_duration_s": sum(durations) / len(durations) if durations else None,
        "perturbation_events": sum(
            1 for r in vals for s in (r.get("segments") or [])
            if (s.get("diagnostics") or {}).get("perturbation_event")
        ),
    }


def by_length(rows):
    out = {}
    for length in LENGTHS:
        sub = [r for r in rows.values() if int(r["sequence_length"]) == length]
        out[str(length)] = {
            "trials": len(sub),
            "successes": sum(r.get("success") is True for r in sub),
            "falls": sum(r.get("fall") is True for r in sub),
        }
    return out


def switch_checks(rows):
    attempts = [a for r in rows.values() for a in (r.get("attempts") or [])]
    selected = Counter()
    for attempt in attempts:
        for transition in (attempt.get("diagnostics") or {}).get(
                "selected_transitions") or []:
            selected[transition.get("action_id")] += 1
    return {
        "attempts": len(attempts),
        "decisions": dict(Counter(a.get("decision") for a in attempts)),
        "reasons": dict(Counter(a.get("reason") for a in attempts)),
        "selected_transition_actions": dict(selected),
        "nominal_marked_attempts": sum(
            1 for a in attempts
            if (a.get("diagnostics") or {}).get("nominal_state_transition") is True
        ),
        "reanchor_nominal_attempts": sum(
            1 for a in attempts
            if (a.get("diagnostics") or {}).get("reanchor_state_source")
            == "previous_segment_reference_nominal_endpoint"
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN / "full_report.json")
    args = parser.parse_args()

    variants = load_rows(args.run_root)
    frozen = frozen_rows(args.frozen)
    frozen_map = {
        key: {"success": bool(row.get("success")),
              "status": row.get("status"),
              "sequence_length": int(row["sequence_length"]),
              "sequence_id": row["sequence_id"]}
        for key, row in frozen.items()
    }

    report = {
        "scope": "full Part B run, phase == transition",
        "samples": {"variants": len(variants),
                    "episodes": sum(len(v) for v in variants.values())},
        "variants": {name: {**counts(rows), "by_length": by_length(rows)}
                     for name, rows in sorted(variants.items())},
        "switch_checks": {name: switch_checks(rows)
                          for name, rows in sorted(variants.items())},
    }

    b1 = {}
    for name in ("B1a", "B1b", "B1c", "B1d"):
        if name not in variants:
            continue
        entry = paired(variants[name], frozen_map, name, "frozen_full_choreo")
        row = report["variants"][name]
        entry["successes_2000_denominator"] = row["successes"]
        entry["ssr_2000_percent"] = 100.0 * row["successes"] / 2000
        entry["ssr_shared_percent"] = 100.0 * entry["variant_successes"] / entry["shared_trials"]
        entry["reference_ssr_shared_percent"] = (
            100.0 * entry["reference_successes"] / entry["shared_trials"])
        b1[name] = entry
    report["B1_vs_frozen"] = b1

    b2 = {}
    for intensity in ("0p3", "0p6", "0p9"):
        methods = {m: f"B2_{m}_{intensity}" for m in
                   ("choreo", "B1a", "fixed_stand_bridge", "fixed_hermite")}
        block = {}
        for method, name in methods.items():
            if name not in variants:
                continue
            row = report["variants"][name]
            entry = {"counts": row}
            entry["ssr_executable_percent"] = (
                100.0 * row["successes"] / (row["trials"] - row["blocked"])
                if row["trials"] > row["blocked"] else None)
            if method != "choreo":
                entry["vs_choreo"] = paired(
                    variants[name], variants[methods["choreo"]], method, "choreo")
            block[method] = entry
        b2[intensity] = block
    report["B2_by_intensity"] = b2

    b3 = {}
    for name in ("B3_direct", "B3_fixed_stand_bridge"):
        if name not in variants:
            continue
        row = report["variants"][name]
        b3[name] = {
            "counts": row,
            "ssr_executable_percent": 100.0 * row["successes"] / (row["trials"] - row["blocked"]),
        }
    if "B3_direct" in variants and "B3_fixed_stand_bridge" in variants:
        b3["paired"] = paired(
            variants["B3_fixed_stand_bridge"], variants["B3_direct"],
            "fixed_stand_bridge", "direct")
    report["B3"] = b3

    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
