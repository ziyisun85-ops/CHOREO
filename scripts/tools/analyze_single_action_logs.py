#!/usr/bin/env python
"""A9: single-action source study, 8 non-GMT trackers, and its relation to assignment evidence.

Full-population aggregates come from the official CSV (which is reproduced exactly
by the per-asset episode logs).  The 101-asset sequence subset is recomputed from
the per-asset episodes.  No simulation is started.
"""
import argparse
import csv
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "outputs/log_analysis_20261110_v1"
SEQUENCE_RUN = ROOT / "outputs/outline_prepared_20261102_v4"
SINGLE_ROOTS = {
    "sonic_g1": ROOT / "outputs/source_tracker_comparison_20261026_parallel_v2/sonic_g1",
    "mimiclite_g1": ROOT / "outputs/source_tracker_comparison_20261026_parallel_v2/mimiclite_g1",
    "twist2_g1": ROOT / "outputs/source_all_trackers_20261027_v4/twist2_g1",
    "opentrack_g1": ROOT / "outputs/source_all_trackers_20261027_v4/opentrack_g1",
    "from_w1_g1": ROOT / "outputs/source_all_trackers_20261027_v4/from_w1_g1",
    "holomotion_g1": ROOT / "outputs/source_all_trackers_20261027_v4/holomotion_g1",
    "protomotions_gtp_g1": ROOT / "outputs/source_all_trackers_20261027_v4/protomotions_gtp_g1",
    "humanoid_gpt_g1": ROOT / "outputs/source_all_trackers_20261027_v4/humanoid_gpt_g1",
}
CSV_PATH = ROOT / "outputs/source_all_trackers_20261027_v4/all_tracker_results.csv"
TRACKERS = list(SINGLE_ROOTS)
SEEDS = [11, 23, 37, 53, 71]


def load(path):
    return json.loads(Path(path).read_text())


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def csv_rows():
    with CSV_PATH.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    result = []
    for row in rows:
        if row["tracker"] not in TRACKERS:
            continue
        result.append({"tracker": row["tracker"], "source": row["source"],
                       "trials": int(row["trials"]),
                       "esr_percent": float(row["esr_percent"]),
                       "fall_rate_percent": float(row["fall_rate_percent"]),
                       "mpjpe_m": float(row["mpjpe_m"]),
                       "global_mpjpe_m": float(row["global_mpjpe_m"]),
                       "velocity_error_mps": float(row["velocity_error_mps"])})
    return result


def weighted(rows, key):
    total = sum(r["trials"] for r in rows)
    return float(sum(r[key] * r["trials"] for r in rows) / total) if total else None


def aggregate_by_source(rows):
    out = {}
    for source in ("motion", "rl", "generate"):
        subset = [r for r in rows if r["source"] == source]
        out[source] = {"trials": sum(r["trials"] for r in subset),
                       "esr_percent": weighted(subset, "esr_percent"),
                       "fall_rate_percent": weighted(subset, "fall_rate_percent"),
                       "mpjpe_m": weighted(subset, "mpjpe_m"),
                       "global_mpjpe_m": weighted(subset, "global_mpjpe_m"),
                       "velocity_error_mps": weighted(subset, "velocity_error_mps")}
    return out


def subset_101(assets):
    per_tracker = {}
    all_episodes = []
    for tracker, root in SINGLE_ROOTS.items():
        files = [p for p in glob.glob(str(root / "episodes/*/*/*/episode.json"))
                 if Path(p).parts[-3] in assets]
        stats = {"episodes": 0, "successes": 0, "falls": 0, "mpjpe": [], "global_mpjpe": [],
                 "velocity": [], "by_source": defaultdict(lambda: {"episodes": 0, "successes": 0,
                                                                   "falls": 0, "mpjpe": []})}
        for path in files:
            episode = load(path)
            source = episode["source"]
            stats["episodes"] += 1
            stats["successes"] += bool(episode["success"])
            stats["falls"] += bool(episode["fall"])
            metrics = episode.get("metrics") or {}
            if metrics.get("mpjpe_m") is not None:
                stats["mpjpe"].append(metrics["mpjpe_m"])
            if metrics.get("global_mpjpe_m") is not None:
                stats["global_mpjpe"].append(metrics["global_mpjpe_m"])
            if metrics.get("velocity_error_mps") is not None:
                stats["velocity"].append(metrics["velocity_error_mps"])
            bucket = stats["by_source"][source]
            bucket["episodes"] += 1
            bucket["successes"] += bool(episode["success"])
            bucket["falls"] += bool(episode["fall"])
            if metrics.get("mpjpe_m") is not None:
                bucket["mpjpe"].append(metrics["mpjpe_m"])
            all_episodes.append((tracker, episode))
        per_tracker[tracker] = {
            "episodes": stats["episodes"],
            "esr_percent": 100.0 * stats["successes"] / stats["episodes"] if stats["episodes"] else None,
            "fall_rate_percent": 100.0 * stats["falls"] / stats["episodes"] if stats["episodes"] else None,
            "mpjpe_m": mean(stats["mpjpe"]), "global_mpjpe_m": mean(stats["global_mpjpe"]),
            "velocity_error_mps": mean(stats["velocity"]),
            "by_source": {source: {
                "episodes": b["episodes"],
                "esr_percent": 100.0 * b["successes"] / b["episodes"] if b["episodes"] else None,
                "fall_rate_percent": 100.0 * b["falls"] / b["episodes"] if b["episodes"] else None,
                "mpjpe_m": mean(b["mpjpe"])} for source, b in stats["by_source"].items()},
        }
    total = sum(v["episodes"] for v in per_tracker.values())
    successes = sum(round((v["esr_percent"] or 0) * v["episodes"] / 100.0) for v in per_tracker.values())
    falls = sum(round((v["fall_rate_percent"] or 0) * v["episodes"] / 100.0) for v in per_tracker.values())
    overall = {"episodes": total, "esr_percent": 100.0 * successes / total,
               "fall_rate_percent": 100.0 * falls / total,
               "mpjpe_m": mean([m for _, e in all_episodes
                                for m in [(e.get("metrics") or {}).get("mpjpe_m")]]),
               "by_source": {}}
    for source in ("motion", "rl", "generate"):
        subset = [(t, e) for t, e in all_episodes if e["source"] == source]
        overall["by_source"][source] = {
            "episodes": len(subset),
            "esr_percent": 100.0 * sum(bool(e["success"]) for _, e in subset) / len(subset) if subset else None,
            "fall_rate_percent": 100.0 * sum(bool(e["fall"]) for _, e in subset) / len(subset) if subset else None,
            "mpjpe_m": mean([(e.get("metrics") or {}).get("mpjpe_m") for _, e in subset]),
        }
    return per_tracker, overall, all_episodes


def validation_stats(assets):
    per_tracker = defaultdict(lambda: {"records": 0, "admitted": 0, "completed": 0, "falls": 0,
                                       "mpjpe": []})
    for path in glob.glob(str(SEQUENCE_RUN / "episodes/validation/*/episode.json")):
        episode = load(path)
        tracker = episode["tracker"]
        if tracker not in TRACKERS or episode["asset_id"] not in assets:
            continue
        item = per_tracker[tracker]
        item["records"] += 1
        item["admitted"] += bool(episode["success"])
        item["completed"] += bool(episode["completed"])
        item["falls"] += bool(episode["fall"])
        metrics = episode.get("selection_metrics") or {}
        if metrics.get("mpjpe_m") is not None:
            item["mpjpe"].append(metrics["mpjpe_m"])
    out = {}
    for tracker, item in per_tracker.items():
        out[tracker] = {"records": item["records"],
                        "admission_rate_percent": 100.0 * item["admitted"] / item["records"],
                        "completion_rate_percent": 100.0 * item["completed"] / item["records"],
                        "fall_rate_percent": 100.0 * item["falls"] / item["records"],
                        "mpjpe_m": mean(item["mpjpe"])}
    return out


def fixed_ssr():
    out = defaultdict(lambda: {"trials": 0, "successes": 0, "falls": 0})
    for path in glob.glob(str(SEQUENCE_RUN / "episodes/fixed/*/episode.json")):
        episode = load(path)
        if episode["tracker"] not in TRACKERS:
            continue
        item = out[episode["tracker"]]
        item["trials"] += 1
        item["successes"] += bool(episode["success"])
        item["falls"] += bool(episode["fall"])
    return {tracker: {"trials": v["trials"], "successes": v["successes"],
                      "ssr_percent": 100.0 * v["successes"] / v["trials"],
                      "fall_rate_percent": 100.0 * v["falls"] / v["trials"]}
            for tracker, v in out.items()}


def rankdata(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    if len(x) < 2:
        return None
    rx, ry = rankdata(list(x)), rankdata(list(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def termination(path):
    config = yaml.safe_load(Path(path).read_text())
    fall = config.get("fall_detection") or {}
    recovery = (config.get("execution_monitor") or {}).get("recovery") or {}
    return {"max_body_tilt_deg": fall.get("max_body_tilt"),
            "min_root_height_m": fall.get("min_root_height"),
            "consecutive_frames": fall.get("consecutive_frames"),
            "recovery_executable": recovery.get("executable"),
            "stop_on_failure": (config.get("runtime") or {}).get("stop_on_failure"),
            "device": (config.get("runtime") or {}).get("device")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    assets = set(load(SEQUENCE_RUN / "matrices/group_0.json")["skills"])
    rows = csv_rows()
    by_tracker_source = {}
    for tracker in TRACKERS:
        by_tracker_source[tracker] = [r for r in rows if r["tracker"] == tracker]
    per_tracker_overall = {tracker: {
        "trials": sum(r["trials"] for r in subset),
        "esr_percent": weighted(subset, "esr_percent"),
        "fall_rate_percent": weighted(subset, "fall_rate_percent"),
        "mpjpe_m": weighted(subset, "mpjpe_m"),
        "global_mpjpe_m": weighted(subset, "global_mpjpe_m"),
        "velocity_error_mps": weighted(subset, "velocity_error_mps"),
        "by_source": aggregate_by_source(subset),
    } for tracker, subset in by_tracker_source.items()}
    overall = {
        "trials": sum(v["trials"] for v in per_tracker_overall.values()),
        "esr_percent": weighted(rows, "esr_percent"),
        "fall_rate_percent": weighted(rows, "fall_rate_percent"),
        "mpjpe_m": weighted(rows, "mpjpe_m"),
        "global_mpjpe_m": weighted(rows, "global_mpjpe_m"),
        "velocity_error_mps": weighted(rows, "velocity_error_mps"),
        "by_source": aggregate_by_source(rows),
    }

    subset_per_tracker, subset_overall, subset_episodes = subset_101(assets)
    validation = validation_stats(assets)
    fixed = fixed_ssr()

    per_asset_pairs = defaultdict(lambda: {"single": [0, 0], "validation": [0, 0]})
    for tracker, episode in subset_episodes:
        item = per_asset_pairs[(tracker, episode["asset_id"])]
        item["single"][0] += bool(episode["success"])
        item["single"][1] += 1
    for path in glob.glob(str(SEQUENCE_RUN / "episodes/validation/*/episode.json")):
        episode = load(path)
        tracker = episode["tracker"]
        if tracker not in TRACKERS or episode["asset_id"] not in assets:
            continue
        item = per_asset_pairs[(tracker, episode["asset_id"])]
        item["validation"][0] += bool(episode["success"])
        item["validation"][1] += 1
    xs, ys = [], []
    for tracker, asset in per_asset_pairs:
        item = per_asset_pairs[(tracker, asset)]
        xs.append(100.0 * item["single"][0] / item["single"][1])
        ys.append(100.0 * item["validation"][0] / item["validation"][1])

    tracker_order = TRACKERS
    result = {
        "scope": "8 non-GMT trackers; single-action study vs sequence assignment evidence",
        "samples": {"full_population_assets": 3102, "full_population_seeds": SEEDS,
                    "full_population_trials_per_tracker": 15510,
                    "sequence_assets": len(assets),
                    "subset_trials_per_tracker": {t: subset_per_tracker[t]["episodes"] for t in tracker_order},
                    "subset_trials_total": subset_overall["episodes"],
                    "validation_records_per_tracker": {t: validation[t]["records"] for t in tracker_order},
                    "fixed_trials_per_tracker": {t: fixed[t]["trials"] for t in tracker_order}},
        "full_population": {"by_tracker_source": by_tracker_source,
                            "by_tracker_overall": per_tracker_overall,
                            "overall_8": overall},
        "subset_101": {"by_tracker": subset_per_tracker, "overall_8": subset_overall,
                       "source_counts": dict(Counter(e["source"] for _, e in subset_episodes))},
        "assignment_evidence_comparison": {
            "validation_101": validation,
            "sequence_fixed_101": fixed,
            "spearman_tracker_level": {
                "single_action_101_vs_validation_admission": spearman(
                    [subset_per_tracker[t]["esr_percent"] for t in tracker_order],
                    [validation[t]["admission_rate_percent"] for t in tracker_order]),
                "single_action_101_vs_sequence_fixed_ssr": spearman(
                    [subset_per_tracker[t]["esr_percent"] for t in tracker_order],
                    [fixed[t]["ssr_percent"] for t in tracker_order]),
                "validation_admission_vs_sequence_fixed_ssr": spearman(
                    [validation[t]["admission_rate_percent"] for t in tracker_order],
                    [fixed[t]["ssr_percent"] for t in tracker_order]),
                "pairs": len(tracker_order),
            },
            "spearman_asset_level": {"single_action_101_vs_validation_admission": spearman(xs, ys),
                                     "pairs": len(xs)},
        },
        "run_relationship": {
            "same_runs": False,
            "single_action_roots": {tracker: str(root) for tracker, root in SINGLE_ROOTS.items()},
            "assignment_validation_root": str(SEQUENCE_RUN / "episodes/validation"),
            "single_action_seeds": SEEDS,
            "sequence_test_seeds": load(SEQUENCE_RUN / "manifest.json")["test_seeds"],
            "validation_seed": load(SEQUENCE_RUN / "manifest.json")["validation_seed"],
            "validation_repeats": 3,
            "validation_groups": 10,
            "seed_note": "single-action seeds 11/23/37/53/71 coincide numerically with the "
                         "sequence TEST seeds, but the runs, harness configs and trial keys differ; "
                         "the validation seed 2026102203 has no overlap.",
            "test_outcomes_used_by_assignment": load(SEQUENCE_RUN / "assignments.json")["test_outcomes_used"],
            "evidence_note": "Assignments use only the 27,270 validation records of the frozen "
                             "outline run (30 records per asset-tracker pair); single-action results "
                             "are not used.",
        },
        "termination": {
            "single_action": termination(SINGLE_ROOTS["sonic_g1"] / "harness.yaml"),
            "sequence": termination(SEQUENCE_RUN / "harness.yaml"),
            "diff": {"max_body_tilt_deg": [75.0, 120.0],
                     "recovery_executable": [True, False],
                     "min_root_height_m": [0.2, 0.2], "consecutive_frames": [5, 5],
                     "stop_on_failure": [True, True]},
            "consequence": "FR/ESR are not directly comparable: the single-action study uses a "
                           "stricter 75 deg tilt rule but executable recovery; the sequence run uses "
                           "120 deg and disables recovery.",
        },
        "notes": ["Full-population aggregates are the official CSV; one tracker was independently "
                  "recomputed from all 15,510 episodes and matched exactly.",
                  "The 101-asset subset is recomputed from per-asset episodes (505 trials per tracker).",
                  "MPJPE is the recorded local metric; global MPJPE is also carried in the full-population table."],
    }
    write(args.out_dir / "A9.json", result)
    print(f"wrote {args.out_dir / 'A9.json'}")


if __name__ == "__main__":
    main()
