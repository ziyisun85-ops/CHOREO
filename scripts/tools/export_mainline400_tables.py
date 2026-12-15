#!/usr/bin/env python3
"""Export the CHOREO v3 ablation/robustness summary to a paper-table workbook.

Reads ``results/summary.json`` from
``scripts/tools/analyze_mainline400_ablation.py`` and writes
``results/paper_tables.xlsx`` with one sheet per paper table.

Usage
-----
    python scripts/tools/export_mainline400_tables.py \
        --run-root $CHOREO_OUTPUTS/mainline400_choreov3_ablation_robustness_20261113_v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # noqa: E401,E402
from choreo_paths import OUTPUTS  # noqa: E402

ROW_ORDER = ["Full", "B1a", "B1b", "B1c", "B1d", "wo_compat", "wo_continuity"]
LABELS = {
    "Full": "Full CHOREO",
    "B1a": "w/o nominal-state planning",
    "B1b": "w/o bridge retrieval",
    "B1c": "w/o adaptive decision",
    "B1d": "w/o stand fallback",
    "wo_compat": "w/o live-entry matching (Compatibility)",
    "wo_continuity": "w/o continuity scoring",
}
METHODS = ["choreo", "B1a", "fixed_stand_bridge", "fixed_hermite"]
METHOD_LABELS = {
    "choreo": "CHOREO",
    "B1a": "CHOREO w/o nominal state",
    "fixed_stand_bridge": "Fixed stand bridge",
    "fixed_hermite": "Fixed Hermite",
}
INTENSITIES = (0.0, 0.3, 0.6, 0.9)
LENGTHS = ("2", "3", "5", "8")


def ablation_sheet(summary: dict) -> pd.DataFrame:
    rows = []
    ablation = summary["ablation"]
    for key in ROW_ORDER:
        row = ablation["rows"][key]
        con = ablation["contrasts"].get(key, {})
        item = {
            "Group": key,
            "Label": LABELS[key],
            "Source": "CHOREO v3 frozen" if key == "Full" else "new run",
            "Successes": row["successes"],
            "Trials": row["executable"],
            "SR_pct": round(row["sr_percent"], 4),
            "Fall_rate_pct": round(row["fall_rate_percent"], 4),
        }
        for length in LENGTHS:
            item[f"L{length}_SR_pct"] = round(
                row["by_length"][length]["sr_percent"], 4
            )
        if con:
            item.update(
                {
                    "Delta_pp_vs_Full": round(con["delta_pp"], 4),
                    "CI95_low_pp": round(con["ci95_pp"][0], 4),
                    "CI95_high_pp": round(con["ci95_pp"][1], 4),
                    "Gains": con["gains"],
                    "Losses": con["losses"],
                    "McNemar_p": con["mcnemar_exact_p"],
                    "Holm_p": con["holm_p"],
                }
            )
        rows.append(item)
    return pd.DataFrame(rows)


def by_length_sheet(summary: dict) -> pd.DataFrame:
    rows = []
    for key in ROW_ORDER[1:]:
        con = summary["ablation"]["contrasts"][key]
        item = {"Group": key, "Label": LABELS[key]}
        for length in LENGTHS:
            cell = con["by_length"][length]
            item[f"L{length}_delta_pp"] = round(cell["delta_pp"], 4)
            item[f"L{length}_McNemar_p"] = cell["mcnemar_exact_p"]
        rows.append(item)
    return pd.DataFrame(rows)


def robustness_curves(summary: dict) -> pd.DataFrame:
    rows = []
    robustness = summary["robustness"]
    for method in METHODS:
        item = {"Method": method, "Label": METHOD_LABELS[method]}
        for intensity in INTENSITIES:
            cell = robustness["cells"][f"{method}@{intensity}"]
            item[f"SR_{intensity}_pct"] = round(cell["sr_percent"], 4)
            item[f"Fall_{intensity}_pct"] = round(cell["fall_rate_percent"], 4)
        drop = robustness["drops"].get(method, {}).get("drop_pp", {})
        if drop:
            item["Drop_0_to_0.9_pp"] = round(drop["delta_pp"], 4)
            item["Drop_CI95_low_pp"] = round(drop["ci95_pp"][0], 4)
            item["Drop_CI95_high_pp"] = round(drop["ci95_pp"][1], 4)
        delta = robustness["drops"].get(method, {}).get(
            "drop_minus_choreo_drop_pp"
        )
        if delta:
            item["Drop_minus_CHOREO_pp"] = round(delta["delta_pp"], 4)
            item["Drop_minus_CHOREO_CI95_low_pp"] = round(delta["ci95_pp"][0], 4)
            item["Drop_minus_CHOREO_CI95_high_pp"] = round(delta["ci95_pp"][1], 4)
        rows.append(item)
    return pd.DataFrame(rows)


def robustness_contrasts(summary: dict) -> pd.DataFrame:
    rows = []
    for method in METHODS[1:]:
        for intensity in INTENSITIES:
            con = summary["robustness"]["contrasts"][f"{method}@{intensity}"]
            rows.append(
                {
                    "Method": method,
                    "Label": METHOD_LABELS[method],
                    "Intensity_m_s": intensity,
                    "Delta_pp_vs_CHOREO": round(con["delta_pp"], 4),
                    "CI95_low_pp": round(con["ci95_pp"][0], 4),
                    "CI95_high_pp": round(con["ci95_pp"][1], 4),
                    "Gains": con["gains"],
                    "Losses": con["losses"],
                    "McNemar_p": con["mcnemar_exact_p"],
                    "Holm_p": con["holm_p"],
                }
            )
    return pd.DataFrame(rows)


def metadata_sheet(run_root: Path, summary: dict) -> pd.DataFrame:
    plan_path = run_root / "plan.json"
    status_path = run_root / "pool_transition_status.json"
    plan = json.loads(plan_path.read_text()) if plan_path.is_file() else {}
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    records = summary.get("records", {})
    expected = summary.get("expected", {})
    items = [
        ("Protocol", run_root.name),
        ("Run root", str(run_root)),
        ("Phase", summary.get("phase")),
        ("Complete", summary.get("complete")),
        ("Records total (formal)", sum(records.values())),
        ("Expected total (formal)", sum(expected.values())),
        ("Code digest", status.get("code_digest")),
        ("Full source", summary.get("sources", {}).get("ref_full")),
        ("Denominator", (summary.get("denominator") or {}).get("trials")),
        ("Denominator rule", (summary.get("denominator") or {}).get("rule")),
        ("Runtime errors", json.dumps(summary.get("runtime_errors") or {})),
        ("Seeds", ", ".join(str(x) for x in plan.get("seeds", []))),
        ("Task scopes", json.dumps(plan.get("task_scopes", {}), ensure_ascii=False)),
        ("Device", plan.get("device")),
        ("Tracker scope", plan.get("tracker")),
        ("Perturbation seed", 20261110),
        ("Perturbation", "one horizontal velocity impulse in the last 1 s before each boundary; 0/0.3/0.6/0.9 m/s"),
        ("Statistics", "exact McNemar; paired bootstrap clustered by sequence, stratified by length, 2000 draws, seed 20261022; Holm within family"),
        ("Notes", "Full row is the frozen CHOREO v3 arm, not rerun. Robustness uses CHOREO's frozen per-sequence tracker routing; no tracker is forced."),
    ]
    return pd.DataFrame(items, columns=["Item", "Value"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root",
        type=Path,
        default=OUTPUTS / "mainline400_choreo_routing_ablation_robustness_20261114_v1",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    summary_path = run_root / "results" / "summary.json"
    summary = json.loads(summary_path.read_text())
    if not summary.get("complete"):
        raise SystemExit("summary.json is not complete; refusing to export")

    out = args.out or run_root / "results" / "paper_tables.xlsx"
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        metadata_sheet(run_root, summary).to_excel(
            writer, sheet_name="metadata", index=False
        )
        ablation_sheet(summary).to_excel(
            writer, sheet_name="ablation_overall", index=False
        )
        by_length_sheet(summary).to_excel(
            writer, sheet_name="ablation_by_length", index=False
        )
        robustness_curves(summary).to_excel(
            writer, sheet_name="robustness_curves", index=False
        )
        robustness_contrasts(summary).to_excel(
            writer, sheet_name="robustness_contrasts", index=False
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
