#!/usr/bin/env python
"""Aggregate the CHOREO v3 mainline-400 ablation/robustness study.  No simulation.

All rows share the v3 provenance:
  - reused: Full CHOREO from outputs/outline_transition_nogmt_20261105_v3
  - executed: B1a-B1d, A_wo_compat, A_wo_continuity, and 16 robustness cells
  - every rate, paired difference and CI uses the paper denominator of
    2000 (400 sequences x 5 seeds); the 1 sequence without a feasible
    tracker (sequence_3_089_v0, 5 trials) counts as a failure in every arm.
  - robustness: all 16 cells are freshly executed with the frozen v3
    per-sequence tracker routing; every tracker worker applies the same
    last-second boundary velocity impulse.
  - any runtime-error row marks the summary incomplete (it must be re-run).

Statistics (same estimators as analyze_ablation_full.py):
- Paired contrasts on identical (sequence, seed) keys: exact two-sided
  McNemar; 95% CI from a sequence-clustered, length-stratified bootstrap
  (2000 draws, seed 20261022); Holm within each family.
- Robustness drop: SR(0) - SR(0.9) per method, and its difference from
  CHOREO's drop, both paired with bootstrap CIs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import glob
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_ablation_full import mcnemar_exact, paired_bootstrap  # noqa: E402
import run_mainline400_ablation as plan  # noqa: E402

LENGTHS = (2, 3, 5, 8)
TOTAL_TRIALS = 400 * len(plan.SEEDS)
ABLATION_LABELS = {
    "Full": "Full CHOREO",
    "B1a": "名义状态规划（B1a）",
    "B1b": "无桥接检索（B1b）",
    "B1c": "无自适应决策（B1c）",
    "B1d": "无站姿兜底（B1d）",
    "wo_compat": "w/o Compatibility（静态入口）",
    "wo_continuity": "w/o Continuity",
}
METHOD_LABELS = {
    "choreo": "CHOREO",
    "B1a": "CHOREO-名义状态",
    "fixed_stand_bridge": "固定站姿桥接",
    "fixed_hermite": "固定 Hermite",
}
SOURCES = {
    "ref_full": "CHOREO v3 冻结参照",
}


def load_new(run_root: Path, phase: str) -> tuple:
    rows: dict = defaultdict(dict)
    duplicates = Counter()
    for path in glob.glob(str(run_root / "episodes" / "*" / "*" / "episode.json")):
        row = json.loads(Path(path).read_text())
        if row.get("phase") != phase:
            continue
        key = (row["sequence_id"], int(row["seed"]))
        duplicates[row["variant"]] += key in rows[row["variant"]]
        rows[row["variant"]][key] = row
    return rows, {k: v for k, v in duplicates.items() if v}


def arm_rows(arm: str, new: dict) -> dict:
    return plan.load_reference(arm) if arm in plan.REFERENCES else new.get(arm, {})


def executable(row) -> bool:
    return row.get("status") != "blocked"


def mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def pct(num, den):
    return 100.0 * num / den if den else None


def describe(rows: dict, keys) -> dict:
    sub = [rows[k] for k in keys if k in rows]
    ex = [r for r in sub if executable(r)]
    out = {
        "keys": len(keys), "present": len(sub), "executable": len(ex),
        "errors": sum(r.get("status") == "error" for r in ex),
        "timeouts": sum(r.get("failure_category") == "timeout" for r in ex),
        "successes": sum(r.get("success") is True for r in ex),
        "falls": sum(r.get("fall") is True for r in ex),
    }
    out["sr_percent"] = pct(out["successes"], out["executable"])
    out["fall_rate_percent"] = pct(out["falls"], out["executable"])
    out["by_length"] = {}
    for length in LENGTHS:
        part = [r for r in ex if int(r["sequence_length"]) == length]
        succ = sum(r.get("success") is True for r in part)
        out["by_length"][str(length)] = {
            "executable": len(part), "successes": succ, "sr_percent": pct(succ, len(part)),
            "falls": sum(r.get("fall") is True for r in part)}
    boundaries = [b for r in ex for b in (r.get("boundaries") or [])]
    out["boundaries"] = {
        "planned": len(boundaries),
        "attempted": sum(bool(b.get("attempted")) for b in boundaries),
        "transition_success": sum(bool(b.get("transition_success")) for b in boundaries),
    }
    out["boundaries"]["success_percent_of_planned"] = pct(
        out["boundaries"]["transition_success"], out["boundaries"]["planned"])
    metrics = [r.get("metrics") or {} for r in ex]
    out["secondary"] = {
        name: mean(m.get(name) for m in metrics)
        for name in ("sequence_mpjpe_m", "transition_mpjpe_m",
                     "transition_velocity_error_m_s", "sequence_velocity_error_m_s")}
    attempts = [a for r in ex for a in (r.get("attempts") or [])]
    out["decisions"] = dict(Counter(a.get("decision") for a in attempts))
    out["decision_reasons"] = dict(Counter(a.get("reason") for a in attempts).most_common(8))
    out["perturbation_events"] = sum(
        1 for r in ex for s in (r.get("segments") or [])
        if (s.get("diagnostics") or {}).get("perturbation_event"))
    out["code_digests"] = sorted({str(r.get("code_digest")) for r in sub})
    out["devices"] = dict(Counter(str(r.get("device") or "cpu (pre-device-field)") for r in sub))
    out["trackers"] = dict(Counter(str(r.get("tracker") or r.get("assigned_tracker")) for r in ex))
    return out


def paired(variant: dict, reference: dict, keys) -> dict:
    keys = [k for k in keys if k in variant and k in reference
            and executable(variant[k]) and executable(reference[k])]
    gains = losses = 0
    diffs = []
    for key in keys:
        a = variant[key].get("success") is True
        b = reference[key].get("success") is True
        gains += a and not b
        losses += b and not a
        diffs.append({"task_id": key[0], "length": int(variant[key]["sequence_length"]),
                      "diff": int(a) - int(b)})
    if not diffs:
        return {"shared": 0}
    return {
        "shared": len(keys),
        "variant_successes": sum(variant[k].get("success") is True for k in keys),
        "reference_successes": sum(reference[k].get("success") is True for k in keys),
        "gains": gains, "losses": losses, "net": gains - losses,
        "mcnemar_exact_p": mcnemar_exact(gains, losses),
        **paired_bootstrap(diffs),
    }


def by_length_delta(variant: dict, reference: dict, keys) -> dict:
    out = {}
    for length in LENGTHS:
        sub = [k for k in keys if k in variant and int(variant[k]["sequence_length"]) == length]
        res = paired(variant, reference, sub)
        out[str(length)] = {k: res.get(k) for k in (
            "shared", "gains", "losses", "net", "delta_pp", "ci95_pp", "mcnemar_exact_p")}
    return out


def holm(results: list) -> None:
    valid = sorted((r for r in results if r.get("mcnemar_exact_p") is not None),
                   key=lambda r: r["mcnemar_exact_p"])
    running = 0.0
    for index, item in enumerate(valid):
        running = max(running, min(1.0, (len(valid) - index) * item["mcnemar_exact_p"]))
        item["holm_p"] = running


def drop_rows(low: dict, high: dict, keys) -> dict:
    """(sequence, seed) -> success(0) - success(0.9) for one method."""
    return {
        k: {"task_id": k[0], "length": int(low[k]["sequence_length"]),
            "diff": int(low[k].get("success") is True) - int(high[k].get("success") is True)}
        for k in keys
        if k in low and k in high and executable(low[k]) and executable(high[k])}


def scope_keys(scope: str) -> list:
    return [(task, seed) for task in plan.task_scope(scope) for seed in plan.SEEDS]


def planned_keys() -> tuple:
    """All 400 sequences x seeds (the paper's /2000 denominator) and their lengths."""
    tasks = json.loads((plan.FROZEN / "tasks.json").read_text())
    lengths = {t["task_id"]: int(t["sequence_length"]) for t in tasks}
    return [(task, seed) for task in sorted(lengths) for seed in plan.SEEDS], lengths


def fill_planned(rows: dict, keys, lengths: dict) -> dict:
    """Every planned key; trials without a feasible tracker count as failures.

    The unassigned sequence fails in every arm, so it adds no discordant pair
    to McNemar but keeps every rate and paired difference on the /2000 scale.
    """
    out = {}
    for key in keys:
        row = rows.get(key)
        if row is None or row.get("status") == "blocked":
            row = {"sequence_id": key[0], "seed": key[1],
                   "sequence_length": lengths[key[0]], "status": "unassigned_failure",
                   "success": False, "fall": False}
        out[key] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=plan.DEFAULT_ROOT)
    parser.add_argument("--phase", default="transition", help="smoke phases are debug-only")
    parser.add_argument("--out-name", default="results")
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    new, duplicates = load_new(run_root, args.phase)
    expected = {name: spec["planned_trials"] for name, spec in plan.VARIANTS.items()
                if spec["group"] != "check"}
    records = {name: len(new.get(name, {})) for name in expected}
    # A runtime error (e.g. a SIGKILLed worker) is not an outcome: it must be
    # re-run, never silently scored as a failure.
    runtime_errors = {}
    for name in expected:
        count = sum(r.get("status") == "error" for r in new.get(name, {}).values())
        if count:
            runtime_errors[name] = count
    all_keys, lengths = planned_keys()
    summary = {
        "run_root": str(run_root), "phase": args.phase,
        "complete": all(records[n] == expected[n] for n in expected) and not runtime_errors,
        "records": records, "expected": expected, "duplicates": duplicates,
        "runtime_errors": runtime_errors,
        "denominator": {
            "trials": len(all_keys),
            "rule": "400 sequences x 5 seeds; the sequence without a feasible tracker "
                    "(sequence_3_089_v0, 5 trials) counts as a failure in every arm",
        },
        "sources": SOURCES,
    }
    arms = {arm: fill_planned(arm_rows(arm, new), all_keys, lengths)
            for arm in set(plan.ABLATION_ROWS.values()) | set(plan.ROBUST_GRID.values())}

    akeys = all_keys
    ablation = {"keys": len(akeys), "rows": {}, "contrasts": {}}
    full = arms[plan.ABLATION_ROWS["Full"]]
    for label, arm in plan.ABLATION_ROWS.items():
        row = describe(arms[arm], akeys)
        row["arm"] = arm
        row["sr_percent_of_2000"] = pct(row["successes"], TOTAL_TRIALS)
        ablation["rows"][label] = row
        if label != "Full":
            res = paired(arms[arm], full, akeys)
            res["by_length"] = by_length_delta(arms[arm], full, akeys)
            ablation["contrasts"][label] = res
    holm(list(ablation["contrasts"].values()))
    summary["ablation"] = ablation

    rkeys = all_keys
    robustness = {"keys": len(rkeys), "cells": {}, "contrasts": {}, "drops": {}}
    for (method, intensity), arm in plan.ROBUST_GRID.items():
        robustness["cells"][f"{method}@{intensity}"] = {"arm": arm, **describe(arms[arm], rkeys)}
    contrasts = []
    for intensity in (0.0, *plan.INTENSITIES):
        ref = arms[plan.ROBUST_GRID[("choreo", intensity)]]
        for method in plan.ROBUST_METHODS[1:]:
            target = arms[plan.ROBUST_GRID[(method, intensity)]]
            res = paired(target, ref, rkeys)
            res["by_length"] = by_length_delta(target, ref, rkeys)
            robustness["contrasts"][f"{method}@{intensity}"] = res
            contrasts.append(res)
    holm(contrasts)
    drops = {m: drop_rows(arms[plan.ROBUST_GRID[(m, 0.0)]], arms[plan.ROBUST_GRID[(m, 0.9)]], rkeys)
             for m in plan.ROBUST_METHODS}
    for method in plan.ROBUST_METHODS:
        entry = {"drop_pp": paired_bootstrap(list(drops[method].values()))} if drops[method] else {}
        did = [{**row, "diff": row["diff"] - drops["choreo"][key]["diff"]}
               for key, row in drops[method].items() if key in drops["choreo"]]
        if method != "choreo" and did:
            entry["drop_minus_choreo_drop_pp"] = paired_bootstrap(did)
        robustness["drops"][method] = entry
    summary["robustness"] = robustness

    out = run_root / args.out_name
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    write_tables(summary, out)
    print(json.dumps({"complete": summary["complete"], "records": records,
                      "duplicates": duplicates, "runtime_errors": runtime_errors},
                     ensure_ascii=False))


def fmt(value, digits=2):
    return "N/A" if value is None else f"{value:.{digits}f}"


def fmt_p(p):
    return "N/A" if p is None else (f"{p:.2e}" if p < 1e-3 else f"{p:.3f}")


def ci(res):
    if not res or not res.get("ci95_pp"):
        return "N/A"
    lo, hi = res["ci95_pp"]
    return f"[{lo:+.2f}, {hi:+.2f}]"


def write_tables(s: dict, out: Path) -> None:
    if s.get("runtime_errors"):
        tag = f"（存在 {sum(s['runtime_errors'].values())} 条运行错误，需补跑，结果不可用）"
    else:
        tag = "" if s["complete"] else "（未完成，部分结果）"
    a = s["ablation"]
    lines = [
        f"# 消融实验（CHOREO v3，主线 400 序列 × 5 seed，CPU）{tag}", "",
        f"分母：{a['keys']}（400 条序列 × 5 seed）。无可行 Tracker 的 1 条序列"
        "（sequence_3_089_v0，5 条记录）在每组都计为失败；分长度每组 500 条。"
        "配对比较同样在这 2000 个 (序列, seed) 上进行，该序列两侧均为失败，不产生不一致对。", "",
        "| 组 | 来源 | L=2 | L=3 | L=5 | L=8 | SR（/2000） | 跌倒率 | Δpp vs Full | 95% CI | McNemar p | Holm p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for label, name in ABLATION_LABELS.items():
        d = a["rows"][label]
        res = a["contrasts"].get(label, {})
        source = SOURCES.get(d["arm"], "本次新跑（v3）")
        bl = d["by_length"]
        lines.append(
            f"| {name} | {source} | " + " | ".join(
                fmt(pct(bl[str(L)]["successes"], 100 * len(plan.SEEDS)), 1) for L in LENGTHS)
            + f" | **{fmt(d['sr_percent'])}%** ({d['successes']}/{d['executable']}) | "
            f"{fmt(d['fall_rate_percent'], 1)}% | "
            + ("—" if label == "Full" else fmt(res.get("delta_pp")))
            + f" | {'—' if label == 'Full' else ci(res)} | "
            f"{'—' if label == 'Full' else fmt_p(res.get('mcnemar_exact_p'))} | "
            f"{'—' if label == 'Full' else fmt_p(res.get('holm_p'))} |")
    (out / "ablation_table.md").write_text("\n".join(lines) + "\n")

    r = s["robustness"]
    lines = [
        f"# 鲁棒性实验（边界前水平速度冲击，CHOREO v3，冻结 Tracker 路由，CPU）{tag}", "",
        f"分母：{r['keys']}（400 条序列 × 5 seed；sequence_3_089_v0 的 5 条记录计为失败）。"
        "0/0.3/0.6/0.9 m/s 全部为本次新跑，四种方法使用同一份代码与同一套 CHOREO 冻结路由。", "",
        "| 方法 | 0 m/s | 0.3 m/s | 0.6 m/s | 0.9 m/s | 跌倒率 0→0.9 | 下降 0→0.9 (pp) | 比 CHOREO 多降 (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, label in METHOD_LABELS.items():
        cells = [r["cells"][f"{method}@{i}"] for i in (0.0, *plan.INTENSITIES)]
        drop = r["drops"].get(method, {})
        did = drop.get("drop_minus_choreo_drop_pp")
        lines.append(
            f"| {label} | " + " | ".join(
                f"{fmt(c.get('sr_percent'), 1)}% ({c.get('successes')}/{c.get('executable')})" for c in cells)
            + f" | {fmt(cells[0].get('fall_rate_percent'), 1)}% → {fmt(cells[-1].get('fall_rate_percent'), 1)}%"
            + f" | {fmt((drop.get('drop_pp') or {}).get('delta_pp'), 1)} {ci(drop.get('drop_pp'))}"
            + f" | {'—' if not did else fmt(did.get('delta_pp'), 1) + ' ' + ci(did)} |")
    lines += ["", "| 对比（同强度 vs CHOREO） | Δpp | 95% CI | gains/losses | McNemar p | Holm p |",
              "|---|---:|---|---:|---:|---:|"]
    for key, res in r["contrasts"].items():
        method, intensity = key.split("@")
        lines.append(
            f"| {METHOD_LABELS[method]} @ {intensity} m/s | {fmt(res.get('delta_pp'))} | {ci(res)} | "
            f"{res.get('gains')}/{res.get('losses')} | {fmt_p(res.get('mcnemar_exact_p'))} | "
            f"{fmt_p(res.get('holm_p'))} |")
    (out / "robustness_table.md").write_text("\n".join(lines) + "\n")

    with (out / "per_arm.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["table", "row", "arm", "executable", "errors", "successes", "sr_percent",
                         "falls", "fall_rate_percent", *[f"sr_L{L}" for L in LENGTHS],
                         "boundary_success_percent", "sequence_mpjpe_m", "transition_mpjpe_m",
                         "transition_velocity_error_m_s"])
        tables = [("ablation", label, d) for label, d in s["ablation"]["rows"].items()]
        tables += [("robustness", key, d) for key, d in s["robustness"]["cells"].items()]
        for table, label, d in tables:
            writer.writerow([table, label, d.get("arm"), d["executable"], d["errors"], d["successes"],
                             d["sr_percent"], d["falls"], d["fall_rate_percent"],
                             *[d["by_length"][str(L)]["sr_percent"] for L in LENGTHS],
                             d["boundaries"]["success_percent_of_planned"],
                             d["secondary"]["sequence_mpjpe_m"], d["secondary"]["transition_mpjpe_m"],
                             d["secondary"]["transition_velocity_error_m_s"]])


if __name__ == "__main__":
    main()
