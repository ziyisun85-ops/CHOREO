#!/usr/bin/env python
"""Table 2 fixed-Tracker rows on the CHOREO v3 pipeline.

The paper's Table 2 takes its eight fixed-Tracker rows from the v4 run
(``outputs/outline_prepared_20261102_v4``) and CHOREO from the v3 run.  The
two runs' inputs differ only in the actions whose ``skills.yaml`` entry changed
(``diffusion_wave_right_hand`` had no v4 asset; ``squat_back`` changed its
source/entry), and on the instructions without those actions every overlapping
v3 cell reproduces the v4 fixed row exactly.  This study re-executes the eight
fixed Trackers on the instructions containing a changed action (x 5 seeds) with
the current code and the v3 frozen inputs, then splices them with the v4 rows of
the remaining instructions, so every Table 2 row comes from the v3 pipeline.

Commands: prepare | pool | analyze
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_tracker_selection_baselines as tsb  # noqa: E402
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # noqa: E401,E402
from choreo_paths import OUTPUTS  # noqa: E402

rta, ram = tsb.rta, tsb.ram
ROOT, FROZEN, V4, SEEDS, LENGTHS = tsb.ROOT, tsb.FROZEN, tsb.V4, tsb.SEEDS, tsb.LENGTHS
PROTOCOL = "fixed_trackers_v3_changed_actions_20261115_v1"
DEFAULT_ROOT = OUTPUTS / PROTOCOL
COMPARED = ("success", "fall", "status", "observed_frames")


def changed_actions() -> list:
    """Actions whose inputs differ between v4 and v3; all other inputs must match."""
    s4 = yaml.safe_load((V4 / "skills.yaml").read_text())["skills"]
    s3 = yaml.safe_load((FROZEN / "skills.yaml").read_text())["skills"]
    changed = sorted(k for k in set(s4) | set(s3) if s4.get(k) != s3.get(k))
    a4, a3 = rta.load(V4 / "assets.json"), rta.load(FROZEN / "assets.json")
    ident = lambda a, k: ((a.get(k) or {}).get("asset_id"), (a.get(k) or {}).get("fingerprint"))
    extra = sorted(k for k in set(a4) | set(a3) if ident(a4, k) != ident(a3, k) and k not in changed)
    actions = lambda path: {t["task_id"]: t["actions"] for t in rta.load(path)}
    if extra or actions(V4 / "tasks.json") != actions(FROZEN / "tasks.json") or \
            yaml.safe_load((V4 / "transitions.yaml").read_text()) != \
            yaml.safe_load((FROZEN / "transitions.yaml").read_text()):
        raise ValueError(f"v4/v3 inputs differ beyond skills {changed}: assets {extra}")
    return changed


def prepare(run_root: Path) -> None:
    if run_root.exists() and any(run_root.iterdir()):
        raise ValueError("prepare requires a new run root")
    changed = changed_actions()
    trackers = rta.load(FROZEN / "manifest.json")["trackers"]
    subset = [t["task_id"] for t in rta.load(FROZEN / "tasks.json") if set(changed) & set(t["actions"])]
    run_root.mkdir(parents=True, exist_ok=True)
    tsb.materialize_tracker_variants(run_root, trackers, PROTOCOL, (
        "Table 2 fixed-Tracker rows re-run on changed-action instructions; CHOREO v3 resources"))
    code = ram.provenance(run_root)
    this = Path(__file__).resolve()
    code["source_sha256"][str(this.relative_to(ROOT))] = ram.sha256_file(this)
    plan = {"protocol": PROTOCOL, "created_at": rta.now(), "frozen_run": str(FROZEN),
            "v4_run": str(V4), "changed_actions": changed, "trackers": trackers,
            "seeds": list(SEEDS), "subset_task_ids": subset, "code": code}
    rta.write(run_root / "plan.json", plan)
    plan["planned_trials"] = len(build_jobs(run_root, "transition"))
    rta.write(run_root / "plan.json", plan)
    print(json.dumps({"run_root": str(run_root), "changed_actions": changed,
                      "instructions": len(subset), "planned_trials": plan["planned_trials"]}))


def build_jobs(run_root: Path, phase: str) -> list:
    plan = rta.load(run_root / "plan.json")
    tasks = {t["task_id"]: t for t in rta.load(FROZEN / "tasks.json")}
    ids = plan["subset_task_ids"]
    if phase.startswith("smoke"):
        # The shortest instruction per changed action, every Tracker, one seed.
        picks = sorted({min((t for t in ids if action in tasks[t]["actions"]),
                            key=lambda t: (tasks[t]["sequence_length"], t))
                        for action in plan["changed_actions"]})
        return [tsb.make_job(tasks[t], k, SEEDS[0], phase, "fixed")
                for t in picks for k in plan["trackers"]]
    jobs = [tsb.make_job(tasks[t], k, s, phase, "fixed")
            for t in ids for k in plan["trackers"] for s in SEEDS]
    return sorted(jobs, key=lambda j: (SEEDS.index(j["seed"]), -j["sequence_length"],
                                       j["task_id"], j["tracker"]))


def pool(args) -> None:
    run_root = args.run_root.resolve()
    if args.phase != "transition" and not args.phase.startswith("smoke"):
        raise ValueError("phase must be 'transition' or start with 'smoke'")
    jobs = build_jobs(run_root, args.phase)
    retired = tsb.retire_errors(run_root, jobs) if args.retry_errors else 0
    result = tsb.run_pool(run_root, jobs, args)
    print(json.dumps({"retired_errors": retired, **{k: result[k] for k in (
        "state", "done", "queued", "errors", "stop_reason")}}))


# ----------------------------------------------------------------------------- analysis

def load_v4_fixed(trackers: list) -> dict:
    rows = {}
    with (V4 / "results/raw_formal_episodes.jsonl").open() as handle:
        for line in handle:
            if '"fixed:' not in line:
                continue
            row = json.loads(line)
            tracker = tsb.TRACKER_ALIAS.get(row.get("tracker"), row.get("tracker"))
            if str(row.get("method") or "").startswith("fixed:") and tracker in trackers:
                rows[(row["sequence_id"], tracker, int(row["seed"]))] = row
    return rows


def existing_v3_cells() -> dict:
    """v3 cells already executed: selection-baseline matrix plus frozen CHOREO picks."""
    selection = rta.load(tsb.DEFAULT_ROOT / "selection.json")["tasks"]
    frozen = ram.load_reference("ref_full")
    cells = {}
    for path in glob.glob(str(tsb.DEFAULT_ROOT / "episodes/M_*/*/episode.json")):
        row = rta.load(path)
        if row.get("phase") == "transition":
            cells[(row["sequence_id"], row["tracker"], int(row["seed"]))] = row
    for task_id, entry in selection.items():
        if entry["choreo"]:
            for seed in SEEDS:
                cells[(task_id, entry["choreo"], seed)] = frozen[(task_id, seed)]
    return cells


def same(a: dict, b: dict) -> bool:
    return all(a.get(f) == b.get(f) for f in COMPARED) and all(
        (a.get("metrics") or {}).get(m) == (b.get("metrics") or {}).get(m) for m in tsb.METRICS)


def describe(rows: dict, ids: list, lengths: dict) -> dict:
    """SSR, fall rate and episode-mean errors of one deterministic arm."""
    def block(sel):
        trials = [rows.get((t, s)) for t in sel for s in SEEDS]
        out = {"trials": len(trials),
               "successes": sum(bool(r and r.get("success") is True) for r in trials),
               "falls": sum(bool(r and r.get("fall") is True) for r in trials)}
        out["ssr_percent"] = 100.0 * out["successes"] / len(trials)
        out["fall_rate_percent"] = 100.0 * out["falls"] / len(trials)
        for metric in tsb.METRICS:
            values = [((r or {}).get("metrics") or {}).get(metric) for r in trials]
            values = [v for v in values if v is not None and math.isfinite(v)]
            out[metric] = float(np.mean(values)) if values else None
        return out
    return {"all": block(ids),
            "by_length": {str(L): block([t for t in ids if lengths[t] == L]) for L in LENGTHS}}


def analyze(run_root: Path) -> dict:
    plan = rta.load(run_root / "plan.json")
    trackers, subset = plan["trackers"], set(plan["subset_task_ids"])
    tasks = rta.load(FROZEN / "tasks.json")
    ids = [t["task_id"] for t in tasks]  # paper bootstrap order
    lengths = {t["task_id"]: int(t["sequence_length"]) for t in tasks}
    new = {}
    for path in glob.glob(str(run_root / "episodes/M_*/*/episode.json")):
        row = rta.load(path)
        if row.get("phase") == "transition":
            new[(row["sequence_id"], row["tracker"], int(row["seed"]))] = row
    v4 = load_v4_fixed(trackers)
    keys = [(t, k, s) for t in subset for k in trackers for s in SEEDS]
    missing = [list(key) for key in keys if key not in new]
    errors = [list(key) for key in keys if key in new and new[key].get("status") == "error"]

    # Determinism: re-executed cells that the v3 pipeline had already run.
    existing = existing_v3_cells()
    overlap = [key for key in keys if key in new and key in existing]
    mismatched = [list(key) for key in overlap if not same(new[key], existing[key])]
    # Premise: outside the subset the v4 fixed rows equal the v3 pipeline.
    outside = [key for key in existing if key[0] not in subset and key in v4]
    outside_mismatch = [list(key) for key in outside if not same(existing[key], v4[key])]

    spliced = {k: {(t, s): (new.get((t, k, s)) if t in subset else v4.get((t, k, s)))
                   for t in ids for s in SEEDS} for k in trackers}
    original = {k: {(t, s): v4.get((t, k, s)) for t in ids for s in SEEDS} for k in trackers}
    rows = {k: {"v3_spliced": describe(spliced[k], ids, lengths),
                "v4_table2": describe(original[k], ids, lengths),
                "subset_v3": describe(spliced[k], sorted(subset), lengths),
                "subset_v4": describe(original[k], sorted(subset), lengths)} for k in trackers}

    def task_success(table):
        return {t: float(np.mean([bool(table.get((t, s)) and table[(t, s)].get("success") is True)
                                  for s in SEEDS])) for t in ids}

    frozen = ram.load_reference("ref_full")
    choreo = {t: float(np.mean([frozen[(t, s)].get("success") is True for s in SEEDS])) for t in ids}
    fixed_task = {k: task_success(spliced[k]) for k in trackers}
    best = max(trackers, key=lambda k: (rows[k]["v3_spliced"]["all"]["ssr_percent"], k))

    def contrast(name, a, b, sel=ids):
        return {"contrast": name, **tsb.paired_contrast(sel, lengths, a, b)}

    headline = [contrast(f"choreo - fixed:{best}", choreo, fixed_task[best])]
    for L in LENGTHS:
        sel = [t for t in ids if lengths[t] == L]
        best_l = max(trackers, key=lambda k: (rows[k]["v3_spliced"]["by_length"][str(L)]["ssr_percent"], k))
        headline.append(contrast(f"L={L}: choreo - fixed:{best_l}", choreo, fixed_task[best_l], sel))
    tsb.holm(headline)

    baselines = rta.load(tsb.DEFAULT_ROOT / "results/selection_baselines.json")
    expected = baselines["scopes"]["all400"]["per_task_expected_success"]
    decomposition = [
        contrast(f"random_eligible - fixed:{best}", expected["random_eligible"], fixed_task[best]),
        contrast("success_only - random_eligible", expected["success_only"], expected["random_eligible"]),
        contrast("choreo - success_only", choreo, expected["success_only"])]
    tsb.holm(decomposition)
    summary = {
        "protocol": PROTOCOL, "analyzed_at": rta.now(), "complete": not missing,
        "analysis_script_sha256": ram.sha256_file(Path(__file__).resolve()),
        "changed_actions": plan["changed_actions"], "subset_instructions": len(subset),
        "executed": {"planned": len(keys), "missing": len(missing), "errors": len(errors),
                     "missing_examples": missing[:10], "error_examples": errors[:10]},
        "determinism_recheck": {"overlap": len(overlap), "mismatched": len(mismatched),
                                "examples": mismatched[:10]},
        "outside_subset_v4_equals_v3": {"compared": len(outside), "mismatched": len(outside_mismatch),
                                        "examples": outside_mismatch[:10]},
        "best_fixed_v3": best, "rows": rows, "paired_choreo_vs_best_fixed": headline,
        "decomposition_vs_best_fixed": decomposition,
        "notes": ["Every fixed row = v3 re-execution on the changed-action instructions + "
                  "v4 rows elsewhere (verified identical to the v3 pipeline where they overlap).",
                  "Holm families: headline contrasts (5) and decomposition (3)."],
    }
    out = run_root / "results"
    rta.write(out / "fixed_rows_v3.json", summary)
    write_markdown(summary, out / "fixed_rows_v3.md")
    return summary


def write_markdown(s: dict, path: Path) -> None:
    def f(v, d=2):
        return "N/A" if v is None else f"{v:.{d}f}"

    lines = [f"# Table 2 固定 Tracker 行（v3 流程，{s['protocol']}）", "",
             f"重跑 {s['subset_instructions']} 条含 {s['changed_actions']} 的指令："
             f"{s['executed']['planned']} 次，缺失 {s['executed']['missing']}，错误 {s['executed']['errors']}；"
             f"与已有 v3 格子重叠 {s['determinism_recheck']['overlap']} 次，不一致 "
             f"{s['determinism_recheck']['mismatched']}；其余指令 v4=v3 核对 "
             f"{s['outside_subset_v4_equals_v3']['compared']} 次，不一致 "
             f"{s['outside_subset_v4_equals_v3']['mismatched']}。", "",
             "| Tracker | L=2 | L=3 | L=5 | L=8 | All | All（原表2） | MPJPE All | 速度误差 All | 跌倒率 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, row in s["rows"].items():
        new, old = row["v3_spliced"], row["v4_table2"]
        lines.append(f"| {k} | " + " | ".join(f(new["by_length"][str(L)]["ssr_percent"]) for L in LENGTHS)
                     + f" | {f(new['all']['ssr_percent'])} | {f(old['all']['ssr_percent'])} | "
                     f"{f(new['all']['sequence_mpjpe_m'], 4)} | "
                     f"{f(new['all']['sequence_velocity_error_m_s'], 4)} | "
                     f"{f(new['all']['fall_rate_percent'])} |")
    lines += ["", "| 对比 | Δ(pp) | 95% CI | p | Holm p |", "|---|---:|---|---:|---:|"]
    for item in s["paired_choreo_vs_best_fixed"] + s["decomposition_vs_best_fixed"]:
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
    run.add_argument("--retry-errors", action="store_true")
    ana = sub.add_parser("analyze")
    ana.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.run_root.resolve())
    elif args.command == "pool":
        pool(args)
    else:
        summary = analyze(args.run_root.resolve())
        print(json.dumps({k: summary[k] for k in (
            "complete", "executed", "determinism_recheck", "outside_subset_v4_equals_v3",
            "best_fixed_v3")}, indent=1))


if __name__ == "__main__":
    main()
