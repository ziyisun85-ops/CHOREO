#!/usr/bin/env python3
"""Validate the falsifiable multi-tracker-versus-single-GMT comparison.

This is intentionally stricter than a conventional mean-score comparison.
It rejects a positive claim whenever a matched task regresses, an added fall is
observed, the multi arm degenerates to a single controller, or the paired
primary endpoint is not statistically positive.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "multi_tracker_v1"
TRACKER_CONFIG = ROOT / "experiments/transition/config/tracker_aware_vchg_v1.yaml"
DEFAULT_TASK_MANIFEST = ROOT / "experiments/transition/config/fair_transition_tasks_130.json"
LENGTHS = (2, 3, 5, 8)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def output_path(output_dir: Path) -> Path:
    return output_dir if output_dir.is_absolute() else ROOT / output_dir


def criteria_from(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    criteria = dict(payload.get("paired_superiority") or {})
    if not criteria:
        raise ValueError(f"paired_superiority is missing from {path}")
    return criteria


def task_ids_from(path: Path) -> list[str]:
    payload = read_json(path)
    task_ids = [str(value) for value in list(payload.get("task_ids") or [])]
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError(f"task manifest must contain unique task_ids: {path}")
    return task_ids


def exact_mcnemar_one_sided(wins: int, losses: int) -> float:
    """Exact one-sided binomial tail for multi-tracker > single-GMT."""
    discordant = wins + losses
    if discordant == 0:
        return 1.0
    return sum(
        math.comb(discordant, value) * 0.5**discordant
        for value in range(wins, discordant + 1)
    )


def bootstrap_ci(
    differences: np.ndarray, *, iterations: int, seed: int
) -> tuple[float, float]:
    if differences.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, differences.size, size=(iterations, differences.size))
    means = differences[samples].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def success(record: dict[str, Any]) -> bool:
    return bool(record.get("sequence_success", False))


def fall(record: dict[str, Any]) -> bool:
    return bool(record.get("fall", False))


def actual_tracker_ids(record: dict[str, Any]) -> set[str]:
    return {
        str(value)
        for value in list(record.get("actual_tracker_path") or [])
        if str(value)
    }


def actual_switches(record: dict[str, Any]) -> int:
    path = [str(value) for value in list(record.get("actual_tracker_path") or [])]
    return sum(left != right for left, right in zip(path, path[1:]))


def pair_rows(rows: list[dict[str, Any]], errors: list[str]) -> dict[str, dict[str, Any]]:
    paired: dict[str, dict[str, Any]] = {}
    for row in rows:
        task_id = str(row.get("task_id") or "")
        if not task_id:
            errors.append("missing_task_id")
            continue
        if task_id in paired:
            errors.append(f"duplicate_task_id:{task_id}")
            continue
        control = dict(row.get("single_gmt") or {})
        multi = dict(row.get("multi_tracker") or {})
        if not control or not multi:
            errors.append(f"missing_arm:{task_id}")
            continue
        paired[task_id] = {"pair": row, "control": control, "multi": multi}
    return paired


def validate(
    output_dir: Path,
    *,
    criteria_config: Path = TRACKER_CONFIG,
    task_manifest: Path = DEFAULT_TASK_MANIFEST,
) -> dict[str, Any]:
    output_dir = output_path(output_dir)
    criteria_config = (
        criteria_config if criteria_config.is_absolute() else ROOT / criteria_config
    )
    task_manifest = task_manifest if task_manifest.is_absolute() else ROOT / task_manifest
    criteria = criteria_from(criteria_config)
    rows = read_jsonl(output_dir / "raw_pairs.jsonl")
    comparison_manifest_path = output_dir / "comparison_manifest.json"
    comparison_manifest = (
        read_json(comparison_manifest_path) if comparison_manifest_path.is_file() else {}
    )
    errors: list[str] = []
    expected = task_ids_from(task_manifest)
    paired = pair_rows(rows, errors)
    expected_set = set(expected)
    observed_set = set(paired)
    if observed_set != expected_set:
        errors.append(f"incomplete_or_wrong_task_set:{len(observed_set)}/{len(expected_set)}")

    control_tracker = str(criteria.get("control_tracker_id") or "gmt_g1")
    resource_or_runtime: list[str] = []
    regressions: list[str] = []
    added_falls: list[str] = []
    improvements: list[str] = []
    by_length: dict[int, dict[str, int]] = defaultdict(
        lambda: {"tasks": 0, "control_successes": 0, "multi_successes": 0, "wins": 0, "losses": 0, "added_falls": 0, "actual_switches": 0}
    )
    multi_trackers: set[str] = set()
    total_switches = 0
    differences: list[float] = []

    for task_id in expected:
        item = paired.get(task_id)
        if item is None:
            continue
        pair = item["pair"]
        control = item["control"]
        multi = item["multi"]
        length = int(pair.get("sequence_length") or control.get("sequence_length") or multi.get("sequence_length") or 0)
        if length not in LENGTHS:
            errors.append(f"unexpected_sequence_length:{task_id}:{length}")
            continue
        summary = by_length[length]
        summary["tasks"] += 1
        for arm_name, record in (("single_gmt", control), ("multi_tracker", multi)):
            if str(record.get("protocol") or "") != PROTOCOL:
                errors.append(f"wrong_protocol:{arm_name}:{task_id}")
            if str(record.get("execution_device") or "") != "cpu":
                errors.append(f"wrong_device:{arm_name}:{task_id}")
            if str(record.get("failure_category") or "") in {
                "resource_failure",
                "runtime_failure",
            }:
                resource_or_runtime.append(f"{arm_name}:{task_id}")
            if list(record.get("predicted_action_ids") or []) != list(pair.get("predicted_action_ids") or []):
                errors.append(f"prompt_plan_mismatch:{arm_name}:{task_id}")
        if list(control.get("asset_ids") or []) != list(multi.get("asset_ids") or []):
            errors.append(f"asset_mismatch:{task_id}")
        if actual_tracker_ids(control) - {control_tracker}:
            errors.append(f"control_used_non_gmt:{task_id}")
        control_success = success(control)
        multi_success = success(multi)
        summary["control_successes"] += int(control_success)
        summary["multi_successes"] += int(multi_success)
        difference = int(multi_success) - int(control_success)
        differences.append(float(difference))
        if difference > 0:
            improvements.append(task_id)
            summary["wins"] += 1
        elif difference < 0:
            regressions.append(task_id)
            summary["losses"] += 1
        if fall(multi) and not fall(control):
            added_falls.append(task_id)
            summary["added_falls"] += 1
        switch_count = actual_switches(multi)
        total_switches += switch_count
        summary["actual_switches"] += switch_count
        multi_trackers.update(actual_tracker_ids(multi))

    wins = len(improvements)
    losses = len(regressions)
    p_value = exact_mcnemar_one_sided(wins, losses)
    bootstrap_low, bootstrap_high = bootstrap_ci(
        np.asarray(differences, dtype=np.float64),
        iterations=int(criteria.get("bootstrap_iterations", 10_000)),
        seed=int(criteria.get("bootstrap_seed", 20260726)),
    )
    alpha = float(criteria.get("alpha", 0.05))
    lengths_missing_switch = [
        length for length in LENGTHS if by_length[length]["actual_switches"] == 0
    ]
    lengths_regressed = [
        length
        for length in LENGTHS
        if by_length[length]["multi_successes"] < by_length[length]["control_successes"]
    ]
    lengths_without_improvement = [
        length for length in LENGTHS if by_length[length]["wins"] == 0
    ]

    conditions = {
        "complete_130_task_pairing": not errors and len(paired) == len(expected),
        "zero_resource_runtime_failures": not resource_or_runtime,
        "single_gmt_control_only": not any(
            item.startswith("control_used_non_gmt:") for item in errors
        ),
        "multi_has_required_distinct_actual_trackers": len(multi_trackers)
        >= int(criteria.get("minimum_distinct_actual_trackers", 3)),
        "multi_has_required_actual_switches": total_switches
        >= int(criteria.get("minimum_actual_cross_tracker_switches", 5)),
        "actual_switch_per_sequence_length": not lengths_missing_switch,
        "no_task_regressions": not regressions,
        "no_added_falls": not added_falls,
        "noninferior_sr_per_sequence_length": not lengths_regressed,
        "improvement_per_sequence_length": not lengths_without_improvement,
        "minimum_strict_task_improvements": wins
        >= int(criteria.get("minimum_strict_task_improvements", 5)),
        "exact_mcnemar_positive": p_value < alpha,
        "paired_bootstrap_lower_bound_positive": bool(bootstrap_low > 0.0),
        "multi_integration_validated": bool(
            (comparison_manifest.get("multi_integration_validation") or {}).get(
                "integration_validation_allowed", False
            )
        ),
    }
    proven = all(conditions.values())
    return {
        "protocol": PROTOCOL,
        "report_kind": "paired_multi_tracker_vs_single_gmt",
        "validated_at": dt.datetime.now().astimezone().isoformat(),
        "output_dir": str(output_dir),
        "criteria_config": str(criteria_config),
        "task_manifest": str(task_manifest),
        "expected_tasks": len(expected),
        "observed_pairs": len(paired),
        "errors": errors,
        "resource_or_runtime_failures": resource_or_runtime,
        "outcomes": {
            "multi_wins": wins,
            "multi_losses": losses,
            "ties": len(differences) - wins - losses,
            "task_regressions": regressions,
            "added_falls": added_falls,
            "distinct_actual_multi_trackers": sorted(multi_trackers),
            "actual_cross_tracker_switches": total_switches,
            "lengths_without_actual_switch": lengths_missing_switch,
            "lengths_with_sr_regression": lengths_regressed,
            "lengths_without_improvement": lengths_without_improvement,
            "per_sequence_length": {str(key): value for key, value in sorted(by_length.items())},
        },
        "primary_endpoint": {
            "name": "paired_sequence_success_multi_minus_single_gmt",
            "exact_one_sided_mcnemar_p": p_value,
            "paired_bootstrap_95_ci": [bootstrap_low, bootstrap_high],
            "bootstrap_iterations": int(criteria.get("bootstrap_iterations", 10_000)),
        },
        "conditions": conditions,
        "verdict": "superiority_proven" if proven else "superiority_not_proven",
        "formal_mainline_changed": False,
    }


def write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir = output_path(output_dir)
    destination = output_dir / "paired_superiority_validation.json"
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    endpoint = dict(payload["primary_endpoint"])
    outcomes = dict(payload["outcomes"])
    lines = [
        "# Multi-Tracker vs Single-GMT Paired Validation",
        "",
        f"- Verdict: `{payload['verdict']}`",
        f"- Paired tasks: {payload['observed_pairs']}/{payload['expected_tasks']}",
        f"- Wins / losses / ties: {outcomes['multi_wins']} / {outcomes['multi_losses']} / {outcomes['ties']}",
        f"- Actual multi trackers: {outcomes['distinct_actual_multi_trackers']}",
        f"- Actual cross-tracker switches: {outcomes['actual_cross_tracker_switches']}",
        f"- Exact one-sided McNemar p: {endpoint['exact_one_sided_mcnemar_p']}",
        f"- Paired bootstrap 95% CI: {endpoint['paired_bootstrap_95_ci']}",
        "",
        "## Acceptance conditions",
        "",
    ]
    for name, passed in payload["conditions"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'}: {name}")
    if payload["errors"]:
        lines.extend(["", "## Validation errors", ""])
        lines.extend(f"- {value}" for value in payload["errors"])
    (output_dir / "paired_superiority_validation.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--criteria-config", type=Path, default=TRACKER_CONFIG)
    parser.add_argument("--task-manifest", type=Path, default=DEFAULT_TASK_MANIFEST)
    parser.add_argument(
        "--allow-not-proven",
        action="store_true",
        help="Write an audit report without treating an unmet superiority claim as a command failure.",
    )
    args = parser.parse_args()
    payload = validate(
        args.output_dir,
        criteria_config=args.criteria_config,
        task_manifest=args.task_manifest,
    )
    write_report(args.output_dir, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["verdict"] == "superiority_proven" or args.allow_not_proven else 1


if __name__ == "__main__":
    raise SystemExit(main())
