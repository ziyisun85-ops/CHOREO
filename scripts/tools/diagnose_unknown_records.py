#!/usr/bin/env python
"""Explain why ``unknown`` categories and failed matrix records persist.

The frozen group-0 matrix labels an asset with ``_action_category(action_id)``,
a keyword heuristic over the action name.  Validation execution never rewrites
that label.  This script separates three different facts that are easy to
confuse:

  executed    : the tracker has runs > 0 on the asset
  succeeded   : at least one run was admitted (admitted_runs > 0)
  quality     : the frozen matrix marked status == "passed"; the archived
                quality gate is foot_slip <= 0.20 and
                joint_limit_violation_frame_ratio <= 0.001

It then lists the 21 ``unknown`` assets and the raw-success / quality-passed
tracker counts, and attributes the quality failures to slip or joint limit.

Data:   outputs/outline_prepared_20261102_v4/matrices/group_0.json
Output: outputs/log_analysis_20261110_v1/unknown_records.json
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MATRIX = ROOT / "outputs/outline_prepared_20261102_v4/matrices/group_0.json"
DEFAULT_OUT = ROOT / "outputs/log_analysis_20261110_v1/unknown_records.json"
SLIP_LIMIT = 0.20
JOINT_LIMIT = 0.001


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    skills = json.loads(args.matrix.read_text())["skills"]
    category_counts = Counter(entry["category"] for entry in skills.values())

    per_tracker = defaultdict(lambda: {"assets": 0, "executed": 0,
                                       "succeeded": 0, "quality_passed": 0})
    unknown_assets = []
    quality_failed = []
    for asset, entry in skills.items():
        action = entry["action_id"]
        category = entry["category"]
        raw = quality = executed = 0
        for tracker, record in entry["trackers"].items():
            stats = per_tracker[tracker]
            stats["assets"] += 1
            runs = int(record.get("runs", 0) or 0)
            admitted = int(record.get("admitted_runs", 0) or 0)
            if runs > 0:
                executed += 1
                stats["executed"] += 1
            if admitted > 0:
                raw += 1
                stats["succeeded"] += 1
            if record.get("status") == "passed":
                quality += 1
                stats["quality_passed"] += 1
            elif admitted > 0:
                slip = float(record.get("foot_slip_mean_mps") or 0.0)
                joint = float(record.get("joint_limit_violation_frame_ratio") or 0.0)
                quality_failed.append({
                    "asset_id": asset,
                    "action_id": action,
                    "tracker_id": tracker,
                    "admitted_runs": admitted,
                    "foot_slip_mean_mps": slip,
                    "joint_limit_violation_frame_ratio": joint,
                    "slip_over_limit": slip > SLIP_LIMIT,
                    "joint_over_limit": joint > JOINT_LIMIT,
                })
        if category == "unknown":
            unknown_assets.append({
                "asset_id": asset,
                "action_id": action,
                "executed_trackers": executed,
                "raw_success_trackers": raw,
                "quality_passed_trackers": quality,
            })

    causes = Counter(
        "joint" if row["joint_over_limit"] and not row["slip_over_limit"]
        else "slip" if row["slip_over_limit"] and not row["joint_over_limit"]
        else "both" if row["joint_over_limit"] and row["slip_over_limit"]
        else "neither"
        for row in quality_failed
    )
    report = {
        "scope": "frozen group_0 matrix; category label vs execution record",
        "samples": {
            "assets": len(skills),
            "trackers": len(per_tracker),
            "asset_tracker_pairs": sum(per_tracker[t]["assets"] for t in per_tracker),
            "unknown_assets": len(unknown_assets),
        },
        "category_counts": dict(category_counts),
        "quality_gate": {
            "source": "archived tracker_attempt_admitted: completed, not fall, "
                      "foot_slip_mean_mps <= 0.20, joint_limit ratio <= 0.001",
            "quality_failed_pairs_with_raw_success": len(quality_failed),
            "causes": dict(causes),
        },
        "per_tracker": {
            tracker: {
                **stats,
                "raw_success_percent": 100.0 * stats["succeeded"] / stats["assets"],
                "quality_pass_percent": 100.0 * stats["quality_passed"] / stats["assets"],
            }
            for tracker, stats in sorted(per_tracker.items())
        },
        "unknown_assets": sorted(unknown_assets, key=lambda row: row["action_id"]),
        "quality_failed_pairs": quality_failed,
        "notes": [
            "unknown is a name-heuristic label from _action_category(action_id), "
            "not a missing execution record.",
            "All 909 asset-tracker pairs have runs=3 in the frozen group-0 matrix; "
            "the split is between raw success and the archived quality gate.",
            "The current tracker_attempt_admitted treats slip/limit as scoring-only; "
            "the frozen matrix status still reflects the old hard gate.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({
        "samples": report["samples"],
        "category_counts": report["category_counts"],
        "quality_gate": report["quality_gate"],
        "per_tracker": report["per_tracker"],
        "unknown_assets": report["unknown_assets"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
