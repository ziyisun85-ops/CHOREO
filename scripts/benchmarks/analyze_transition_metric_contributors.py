#!/usr/bin/env python3
"""Rank paired boundary contributions where CHOREO trails transition baselines."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any


METRICS = (
    "delta_q_rad",
    "delta_qdot_rad_s",
    "root_position_jump_m",
    "root_velocity_jump_m_s",
    "contact_state_change_rate",
    "mean_jerk_rad_s3",
    "foot_slip_m_s",
)
BASELINES = (
    "direct",
    "fixed_hermite",
    "fixed_stand_bridge",
    "motion_matching",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def boundary_map(row: dict[str, Any], metric: str) -> dict[int, dict[str, Any]]:
    return {
        int(boundary["boundary_index"]): boundary
        for boundary in row.get("boundaries") or []
        if boundary.get("attempted") and boundary.get(metric) is not None
    }


def analyze(records: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    by_method = {
        method: {
            str(row["task_id"]): row
            for row in records
            if row.get("method") == method
        }
        for method in (*BASELINES, "choreo")
    }
    comparisons: dict[str, Any] = {}
    for baseline in BASELINES:
        common_tasks = sorted(set(by_method[baseline]) & set(by_method["choreo"]))
        metric_payload: dict[str, Any] = {}
        for metric in METRICS:
            paired: list[dict[str, Any]] = []
            for task_id in common_tasks:
                base = boundary_map(by_method[baseline][task_id], metric)
                ours = boundary_map(by_method["choreo"][task_id], metric)
                for index in sorted(set(base) & set(ours)):
                    improvement = float(base[index][metric]) - float(ours[index][metric])
                    paired.append({
                        "task_id": task_id,
                        "sequence_length": int(by_method["choreo"][task_id]["sequence_length"]),
                        "boundary_index": index,
                        "from_action_id": str(ours[index].get("from_action_id") or ""),
                        "to_action_id": str(ours[index].get("to_action_id") or ""),
                        "baseline_value": float(base[index][metric]),
                        "choreo_value": float(ours[index][metric]),
                        "improvement": improvement,
                    })

            grouped: dict[str, list[float]] = defaultdict(list)
            targets: dict[str, list[float]] = defaultdict(list)
            sources: dict[str, list[float]] = defaultdict(list)
            for item in paired:
                grouped[f"{item['from_action_id']} -> {item['to_action_id']}"] .append(
                    float(item["improvement"])
                )
                targets[item["to_action_id"]].append(float(item["improvement"]))
                sources[item["from_action_id"]].append(float(item["improvement"]))

            def rank(groups: dict[str, list[float]]) -> list[dict[str, Any]]:
                rows = [
                    {
                        "key": key,
                        "count": len(values),
                        "mean_improvement": fmean(values),
                        "total_improvement": sum(values),
                    }
                    for key, values in groups.items()
                ]
                return sorted(rows, key=lambda row: row["total_improvement"])[:top_k]

            metric_payload[metric] = {
                "paired_boundaries": len(paired),
                "baseline_mean": fmean(item["baseline_value"] for item in paired),
                "choreo_mean": fmean(item["choreo_value"] for item in paired),
                "mean_improvement": fmean(item["improvement"] for item in paired),
                "worst_boundaries": sorted(
                    paired, key=lambda item: item["improvement"]
                )[:top_k],
                "worst_action_pairs": rank(grouped),
                "worst_target_actions": rank(targets),
                "worst_source_actions": rank(sources),
            }
        comparisons[baseline] = metric_payload
    return {"comparisons": comparisons}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()
    result = analyze(load_jsonl(args.raw), args.top_k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output)}))


if __name__ == "__main__":
    main()
