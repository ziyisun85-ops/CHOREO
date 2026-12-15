"""Paired statistical analysis for the frozen Table 3 transition benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
METHODS = ("direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching", "choreo")
METRICS = {
    "delta_q_rad": "Delta q (rad)",
    "delta_qdot_rad_s": "Delta qdot (rad/s)",
    "mean_jerk_rad_s3": "Mean Jerk (rad/s^3)",
    "foot_slip_m_s": "Foot Slip (m/s)",
    "root_position_jump_m": "Root position jump (m)",
    "root_velocity_jump_m_s": "Root velocity jump (m/s)",
    "contact_state_change_rate": "Contact-state change rate",
}
BOUNDARY_SUCCESS_METRICS = {
    "switch_success": "Switch SR",
    "target_sustain_success": "Continue SR",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def missing_asset(row: dict[str, Any]) -> bool:
    return str(row.get("failure_message") or "").startswith("missing_frozen_trajectory:")


def success(row: dict[str, Any]) -> bool:
    actions = list(row.get("action_successes") or [])
    boundaries = list(row.get("boundaries") or [])
    return bool(
        len(actions) == int(row["sequence_length"])
        and all(actions)
        and len(boundaries) == int(row["sequence_length"]) - 1
        and all(
            boundary.get("attempted")
            and boundary.get("target_correct")
            and boundary.get("transition_success")
            for boundary in boundaries
        )
    )


def exact_mcnemar_p(baseline: np.ndarray, choreo: np.ndarray) -> float:
    baseline_only = int(np.sum(baseline & ~choreo))
    choreo_only = int(np.sum(~baseline & choreo))
    discordant = baseline_only + choreo_only
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, index) for index in range(0, min(baseline_only, choreo_only) + 1))
    return min(1.0, 2.0 * tail / (2.0**discordant))


def bootstrap_ci(values: np.ndarray, iterations: int, rng: np.random.Generator) -> tuple[float, float]:
    if not len(values):
        return float("nan"), float("nan")
    indices = rng.integers(0, len(values), size=(iterations, len(values)))
    samples = np.mean(values[indices], axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def sign_flip_p(values: np.ndarray, iterations: int, rng: np.random.Generator) -> float:
    if not len(values) or np.allclose(values, 0.0):
        return 1.0
    observed = abs(float(np.mean(values)))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(iterations, len(values)))
    permuted = np.abs(np.mean(signs * values[None, :], axis=1))
    return float((1 + np.sum(permuted >= observed)) / (iterations + 1))


def holm_adjust(rows: list[dict[str, Any]]) -> None:
    order = sorted(range(len(rows)), key=lambda index: float(rows[index]["p_value"]))
    running = 0.0
    count = len(rows)
    for rank, index in enumerate(order):
        adjusted = min(1.0, (count - rank) * float(rows[index]["p_value"]))
        running = max(running, adjusted)
        rows[index]["p_value_holm"] = running
    for row in rows:
        row["significant_0_05"] = bool(
            float(row["ci95_low"]) > 0.0 and float(row["p_value_holm"]) < 0.05
        )


def analyze(records: list[dict[str, Any]], iterations: int, seed: int) -> list[dict[str, Any]]:
    missing_tasks = {row["task_id"] for row in records if missing_asset(row)}
    by_method = {
        method: {
            row["task_id"]: row
            for row in records
            if row.get("method") == method and row["task_id"] not in missing_tasks
        }
        for method in METHODS
    }
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for baseline in METHODS[:-1]:
        common_tasks = sorted(set(by_method[baseline]) & set(by_method["choreo"]))
        for length in (2, 3, 5, 8):
            task_ids = [
                task_id for task_id in common_tasks
                if int(by_method[baseline][task_id]["sequence_length"]) == length
            ]
            base = np.asarray([success(by_method[baseline][task_id]) for task_id in task_ids], dtype=bool)
            ours = np.asarray([success(by_method["choreo"][task_id]) for task_id in task_ids], dtype=bool)
            differences = ours.astype(float) - base.astype(float)
            low, high = bootstrap_ci(differences, iterations, rng)
            rows.append({
                "baseline": baseline,
                "scope": f"{length}-action",
                "metric": "Sequence SR",
                "direction": "higher",
                "paired_units": len(task_ids),
                "baseline_value": float(np.mean(base)) if len(base) else float("nan"),
                "choreo_value": float(np.mean(ours)) if len(ours) else float("nan"),
                "improvement": float(np.mean(differences)) if len(differences) else float("nan"),
                "ci95_low": low,
                "ci95_high": high,
                "p_value": exact_mcnemar_p(base, ours),
            })

        for key, label in BOUNDARY_SUCCESS_METRICS.items():
            base_task_values = np.asarray([
                np.mean([
                    bool(item.get(key))
                    for item in by_method[baseline][task_id].get("boundaries") or []
                ])
                for task_id in common_tasks
            ], dtype=np.float64)
            choreo_task_values = np.asarray([
                np.mean([
                    bool(item.get(key))
                    for item in by_method["choreo"][task_id].get("boundaries") or []
                ])
                for task_id in common_tasks
            ], dtype=np.float64)
            differences = choreo_task_values - base_task_values
            low, high = bootstrap_ci(differences, iterations, rng)
            rows.append({
                "baseline": baseline,
                "scope": "all expected boundaries",
                "metric": label,
                "direction": "higher",
                "paired_units": len(common_tasks),
                "paired_boundaries": sum(
                    len(by_method[baseline][task_id].get("boundaries") or [])
                    for task_id in common_tasks
                ),
                "baseline_value": float(np.mean(base_task_values)),
                "choreo_value": float(np.mean(choreo_task_values)),
                "improvement": float(np.mean(differences)),
                "ci95_low": low,
                "ci95_high": high,
                "p_value": sign_flip_p(differences, iterations, rng),
            })

        base_fall = np.asarray([
            bool(by_method[baseline][task_id].get("fall")) for task_id in common_tasks
        ], dtype=bool)
        choreo_fall = np.asarray([
            bool(by_method["choreo"][task_id].get("fall")) for task_id in common_tasks
        ], dtype=bool)
        fall_improvements = base_fall.astype(float) - choreo_fall.astype(float)
        low, high = bootstrap_ci(fall_improvements, iterations, rng)
        rows.append({
            "baseline": baseline,
            "scope": "eligible episodes",
            "metric": "Fall Rate",
            "direction": "lower",
            "paired_units": len(common_tasks),
            "baseline_value": float(np.mean(base_fall)),
            "choreo_value": float(np.mean(choreo_fall)),
            "improvement": float(np.mean(fall_improvements)),
            "ci95_low": low,
            "ci95_high": high,
            "p_value": exact_mcnemar_p(choreo_fall, base_fall),
        })

        for key, label in METRICS.items():
            paired_by_task: dict[str, list[float]] = {}
            for task_id in common_tasks:
                baseline_boundaries = {
                    int(item["boundary_index"]): item
                    for item in by_method[baseline][task_id].get("boundaries") or []
                    if item.get("attempted") and item.get(key) is not None
                }
                choreo_boundaries = {
                    int(item["boundary_index"]): item
                    for item in by_method["choreo"][task_id].get("boundaries") or []
                    if item.get("attempted") and item.get(key) is not None
                }
                common_boundaries = sorted(set(baseline_boundaries) & set(choreo_boundaries))
                if common_boundaries:
                    paired_by_task[task_id] = [
                        float(baseline_boundaries[index][key])
                        - float(choreo_boundaries[index][key])
                        for index in common_boundaries
                    ]
            task_differences = np.asarray(
                [np.mean(values) for values in paired_by_task.values()], dtype=np.float64
            )
            low, high = bootstrap_ci(task_differences, iterations, rng)
            base_values: list[float] = []
            choreo_values: list[float] = []
            for task_id in paired_by_task:
                base_map = {
                    int(item["boundary_index"]): item
                    for item in by_method[baseline][task_id]["boundaries"]
                    if item.get("attempted") and item.get(key) is not None
                }
                ours_map = {
                    int(item["boundary_index"]): item
                    for item in by_method["choreo"][task_id]["boundaries"]
                    if item.get("attempted") and item.get(key) is not None
                }
                for boundary_index in sorted(set(base_map) & set(ours_map)):
                    base_values.append(float(base_map[boundary_index][key]))
                    choreo_values.append(float(ours_map[boundary_index][key]))
            rows.append({
                "baseline": baseline,
                "scope": "common measured boundaries",
                "metric": label,
                "direction": "lower",
                "paired_units": len(task_differences),
                "paired_boundaries": len(base_values),
                "baseline_value": float(np.mean(base_values)) if base_values else float("nan"),
                "choreo_value": float(np.mean(choreo_values)) if choreo_values else float("nan"),
                "improvement": float(np.mean(task_differences)) if len(task_differences) else float("nan"),
                "ci95_low": low,
                "ci95_high": high,
                "p_value": sign_flip_p(task_differences, iterations, rng),
            })
    holm_adjust(rows)
    return rows


def write_outputs(rows: list[dict[str, Any]], output_dir: Path, metadata: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": metadata, "comparisons": rows}
    (output_dir / "table3_significance.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    columns = sorted({key for row in rows for key in row})
    with (output_dir / "table3_significance.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Table 3 Paired Significance",
        "",
        "Positive improvement always favors CHOREO. Confidence intervals resample canonical tasks; metric tests use task-clustered paired boundary differences. Holm correction covers every reported comparison.",
        "",
        "| Baseline | Scope | Metric | N | Improvement | 95% CI | Holm p | Significant |",
        "|---|---|---|---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        lines.append(
            "| {baseline} | {scope} | {metric} | {paired_units} | {improvement:.6f} | "
            "[{ci95_low:.6f}, {ci95_high:.6f}] | {p_value_holm:.6g} | {sig} |".format(
                **row, sig="yes" if row["significant_0_05"] else "no"
            )
        )
    (output_dir / "table3_significance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT / "experiments/transition/outputs_table3_v7/raw_trials.jsonl",
    )
    parser.add_argument(
        "--choreo-raw",
        type=Path,
        help="optional candidate CHOREO JSONL that replaces CHOREO rows in --raw",
    )
    parser.add_argument(
        "--exclude-task-manifest",
        type=Path,
        help="development-split manifest whose task_ids are excluded from inference",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260726)
    args = parser.parse_args()
    raw_path = args.raw if args.raw.is_absolute() else ROOT / args.raw
    output_dir = args.output_dir or raw_path.parent / "results" / "significance"
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    records = load_jsonl(raw_path)
    choreo_path = None
    if args.choreo_raw:
        choreo_path = args.choreo_raw if args.choreo_raw.is_absolute() else ROOT / args.choreo_raw
        records = [row for row in records if row.get("method") != "choreo"] + [
            row for row in load_jsonl(choreo_path) if row.get("method") == "choreo"
        ]
    exclusion_path = None
    excluded_task_ids: set[str] = set()
    if args.exclude_task_manifest:
        exclusion_path = (
            args.exclude_task_manifest
            if args.exclude_task_manifest.is_absolute()
            else ROOT / args.exclude_task_manifest
        )
        excluded_task_ids = set(
            json.loads(exclusion_path.read_text(encoding="utf-8")).get("task_ids") or []
        )
        records = [row for row in records if row.get("task_id") not in excluded_task_ids]
    rows = analyze(records, args.bootstrap_iterations, args.seed)
    write_outputs(rows, output_dir, {
        "raw_path": str(raw_path.relative_to(ROOT)),
        "raw_records": len(records),
        "choreo_raw_path": str(choreo_path.relative_to(ROOT)) if choreo_path else None,
        "excluded_task_manifest": (
            str(exclusion_path.relative_to(ROOT)) if exclusion_path else None
        ),
        "excluded_development_tasks": len(excluded_task_ids),
        "bootstrap_iterations": args.bootstrap_iterations,
        "seed": args.seed,
    })
    print(json.dumps({"comparisons": len(rows), "output_dir": str(output_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
