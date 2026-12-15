#!/usr/bin/env python3
"""Validate a completed or smoke ``multi_tracker_v1`` integration run.

This validator deliberately separates overall task success from cross-tracker
admission: a complete 130-task run preserves every physical failure, while a
real switch is accepted only when it uses an exact pairwise-admitted asset
route and its source, handoff, and immediate target segments all pass the
existing tracker quality gate.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "multi_tracker_v1"
TASK_MANIFEST = ROOT / "experiments/transition/config/fair_transition_tasks_130.json"
TRACKER_CONFIG = ROOT / "experiments/transition/config/tracker_aware_vchg_v1.yaml"


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def pairwise_artifact_is_admitted(relative_path: str) -> bool:
    path = ROOT / relative_path
    if not path.is_file():
        return False
    try:
        payload = read_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return bool(payload.get("integration_entry_allowed", False))


def route_key(route: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(route.get("source_asset_id") or ""),
        str(route.get("target_asset_id") or ""),
        str(route.get("source_tracker_id") or ""),
        str(route.get("target_tracker_id") or ""),
    )


def quality_admitted(reports: list[dict[str, Any]]) -> bool:
    attempts = [
        attempt
        for report in reports
        for attempt in list(report.get("attempts") or [])
    ]
    return bool(attempts) and all(
        bool(attempt.get("quality_admitted", False)) for attempt in attempts
    )


def validate(output_dir: Path, *, allow_incomplete: bool = False) -> dict[str, Any]:
    raw_path = output_dir / "raw_trials.jsonl"
    run_manifest_path = output_dir / "run_manifest.json"
    if not raw_path.is_file() or not run_manifest_path.is_file():
        raise FileNotFoundError("integration output requires raw_trials.jsonl and run_manifest.json")
    manifest = read_json(run_manifest_path)
    config = yaml.safe_load(TRACKER_CONFIG.read_text(encoding="utf-8")) or {}
    routes = list((config.get("tracker_routing") or {}).get("validated_handoff_routes") or [])
    admitted_routes = {
        route_key(route): route
        for route in routes
        if isinstance(route, dict)
        and all(route_key(route))
        and pairwise_artifact_is_admitted(str(route.get("pairwise_validation") or ""))
    }
    route_config_errors = []
    for route in routes:
        if not isinstance(route, dict) or not all(route_key(route)):
            route_config_errors.append("invalid_validated_handoff_route")
        elif route_key(route) not in admitted_routes:
            route_config_errors.append(
                "unadmitted_pairwise_artifact:" + "->".join(route_key(route))
            )

    expected_ids = list(read_json(TASK_MANIFEST).get("task_ids") or [])
    rows = read_jsonl(raw_path)
    errors: list[str] = list(route_config_errors)
    resource_failures: list[str] = []
    runtime_failures: list[str] = []
    quality_failures: list[str] = []
    route_failures: list[str] = []
    task_ids: list[str] = []
    actual_switches = 0
    admitted_switches = 0
    switch_pairs: dict[str, int] = {}

    if manifest.get("protocol") != PROTOCOL:
        errors.append("run_manifest_wrong_protocol")
    if manifest.get("device") != "cpu" or manifest.get("methods") != ["choreo"]:
        errors.append("run_manifest_not_cpu_choreo")
    if not bool(manifest.get("tracker_aware", False)):
        errors.append("run_manifest_not_tracker_aware")

    for row in rows:
        task_id = str(row.get("task_id") or "")
        task_ids.append(task_id)
        if row.get("protocol") != PROTOCOL:
            errors.append(f"wrong_protocol:{task_id}")
        if row.get("execution_device") != "cpu":
            errors.append(f"wrong_device:{task_id}")
        if not bool(row.get("tracker_aware", False)):
            errors.append(f"not_tracker_aware:{task_id}")
        failure_category = str(row.get("failure_category") or "")
        if failure_category == "resource_failure":
            resource_failures.append(task_id)
        elif failure_category == "runtime_failure":
            runtime_failures.append(task_id)
        reports = list(row.get("tracker_segment_reports") or [])
        for index in range(1, len(reports)):
            source = str(reports[index - 1].get("executed_tracker") or "")
            target = str(reports[index].get("executed_tracker") or "")
            if not source or not target or source == target:
                continue
            actual_switches += 1
            source_asset = str(reports[index].get("source_asset_id") or "")
            target_asset = str(reports[index].get("target_asset_id") or "")
            key = (source_asset, target_asset, source, target)
            readable = f"{task_id}:{source}->{target}:{source_asset}->{target_asset}"
            switch_pairs[f"{source}->{target}"] = switch_pairs.get(f"{source}->{target}", 0) + 1
            if key not in admitted_routes:
                route_failures.append("unadmitted_route:" + readable)
                continue
            handoff = reports[index]
            if not bool(handoff.get("switch_requested", False)):
                route_failures.append("switch_not_requested:" + readable)
            if not bool(handoff.get("switch_execution_started", False)):
                route_failures.append("switch_not_started:" + readable)
            if not bool(handoff.get("switch_executed", False)):
                route_failures.append("switch_not_executed:" + readable)
            if not bool(handoff.get("switch_completed", False)):
                route_failures.append("switch_not_completed:" + readable)
            if not bool((handoff.get("warm_start") or {}).get("committed", False)):
                route_failures.append("warm_start_not_committed:" + readable)
            # The source skill, target bridge/transition, and first target
            # skill are the actual controlled handoff path.  A later action
            # belongs to a different boundary and is not silently folded into
            # this route-level admission check.
            path_reports = reports[index - 1 : min(len(reports), index + 2)]
            if not quality_admitted(path_reports):
                quality_failures.append("quality_gate_failed:" + readable)
            else:
                admitted_switches += 1

    if len(task_ids) != len(set(task_ids)):
        errors.append("duplicate_task_ids")
    if not allow_incomplete:
        if set(task_ids) != set(expected_ids) or len(task_ids) != len(expected_ids):
            errors.append(
                f"incomplete_or_wrong_task_set:{len(task_ids)}/{len(expected_ids)}"
            )
    if not admitted_routes:
        errors.append("no_pairwise_admitted_routes")
    if actual_switches == 0:
        errors.append("no_actual_cross_tracker_switch")
    return {
        "protocol": PROTOCOL,
        "validated_at": dt.datetime.now().astimezone().isoformat(),
        "output_dir": str(output_dir),
        "allow_incomplete": allow_incomplete,
        "expected_tasks": len(expected_ids),
        "observed_tasks": len(task_ids),
        "sequence_successes": sum(bool(row.get("sequence_success", False)) for row in rows),
        "resource_failures": sorted(resource_failures),
        "runtime_failures": sorted(runtime_failures),
        "actual_cross_tracker_switches": actual_switches,
        "quality_admitted_cross_tracker_switches": admitted_switches,
        "switch_pairs": switch_pairs,
        "route_failures": sorted(route_failures),
        "quality_failures": sorted(quality_failures),
        "errors": errors,
        "integration_validation_allowed": not (
            errors
            or resource_failures
            or runtime_failures
            or route_failures
            or quality_failures
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    result = validate(output_dir, allow_incomplete=args.allow_incomplete)
    (output_dir / "integration_validation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return 0 if result["integration_validation_allowed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
