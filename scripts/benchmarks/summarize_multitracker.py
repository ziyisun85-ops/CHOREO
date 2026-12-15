#!/usr/bin/env python3
"""Produce an auditable, parameter-complete ``multi_tracker_v1`` summary.

The regular transition table is intentionally method-comparative.  This
utility instead exposes the route, handoff, tracker-quality, and physical
parameters needed to judge a real multi-tracker experiment.  It can read a
completed merged run or an interrupted run's worker-local JSONL without
silently merging or modifying the source records.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable

import yaml


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "multi_tracker_v1"
TASK_MANIFEST = ROOT / "experiments/transition/config/fair_transition_tasks_130.json"
TRACKER_CONFIG = ROOT / "experiments/transition/config/tracker_aware_vchg_v1.yaml"


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_records(output_dir: Path) -> tuple[Path, list[dict[str, Any]], bool]:
    merged = output_dir / "raw_trials.jsonl"
    if merged.is_file():
        return merged, read_jsonl(merged), False
    worker_paths = sorted(output_dir.glob("workers/*/raw_trials.jsonl"))
    if len(worker_paths) != 1:
        raise FileNotFoundError(
            "expected raw_trials.jsonl or exactly one worker-local raw_trials.jsonl"
        )
    return worker_paths[0], read_jsonl(worker_paths[0]), True


def finite_mean(values: Iterable[Any]) -> float | None:
    parsed = [float(value) for value in values if isinstance(value, (int, float))]
    return fmean(parsed) if parsed else None


def percentage(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def latest_attempt(report: dict[str, Any], tracker_id: str) -> dict[str, Any]:
    attempts = [
        item
        for item in list(report.get("attempts") or [])
        if str(item.get("tracker_id") or item.get("executed_tracker") or "")
        == tracker_id
    ]
    return attempts[-1] if attempts else {}


def common_record_value(rows: list[dict[str, Any]], key: str) -> Any:
    """Return a run invariant only when every preserved record agrees."""
    values = {json.dumps(row.get(key), sort_keys=True) for row in rows if key in row}
    if len(values) != 1:
        return None
    return json.loads(values.pop())


def tracker_provenance(tracker_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    provenance: dict[str, dict[str, Any]] = {}
    for tracker_id in sorted(set(tracker_ids)):
        path = ROOT / "configs/trackers" / f"{tracker_id}.yaml"
        if not path.is_file():
            provenance[tracker_id] = {"profile": None}
            continue
        profile = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        provenance[tracker_id] = {
            "profile": str(path.relative_to(ROOT)),
            "profile_sha256": sha256(path),
            "checkpoint": profile.get("checkpoint"),
            "checkpoint_sha256": profile.get("checkpoint_sha256"),
            "secondary_checkpoint": profile.get("secondary_checkpoint"),
            "secondary_checkpoint_sha256": profile.get("secondary_checkpoint_sha256"),
            "runtime_python": profile.get("runtime_python"),
            "upstream_revision": profile.get("upstream_revision"),
            "target_joint_limit_margin_rad": profile.get(
                "target_joint_limit_margin_rad", 0.0
            ),
        }
    return provenance


def new_tracker_stats() -> defaultdict[str, dict[str, Any]]:
    return defaultdict(
        lambda: {
            "segments": 0,
            "completed_segments": 0,
            "quality_admitted_segments": 0,
            "falls": 0,
            "tracking_error_mean_values": [],
            "foot_slip_mean_mps_values": [],
            "joint_limit_violation_frames": 0,
            "target_projection_control_steps": 0,
            "target_projection_clipped_control_steps": 0,
            "target_projection_clipped_joint_count": 0,
            "target_projection_max_correction_rad_values": [],
        }
    )


def add_tracker_report(tracker_stats: dict[str, dict[str, Any]], report: dict[str, Any]) -> None:
    tracker_id = str(
        report.get("executed_tracker") or report.get("selected_tracker_id") or ""
    )
    if not tracker_id:
        return
    attempt = latest_attempt(report, tracker_id)
    stat = tracker_stats[tracker_id]
    stat["segments"] += 1
    stat["completed_segments"] += int(bool(attempt.get("completed", False)))
    stat["quality_admitted_segments"] += int(
        bool(attempt.get("quality_admitted", False))
    )
    stat["falls"] += int(bool(attempt.get("fell", False)))
    stat["tracking_error_mean_values"].append(attempt.get("tracking_error_mean"))
    stat["foot_slip_mean_mps_values"].append(attempt.get("foot_slip_mean_mps"))
    stat["joint_limit_violation_frames"] += int(
        attempt.get("joint_limit_violation_frames", 0) or 0
    )
    projection = dict(report.get("target_joint_limit_projection") or {})
    stat["target_projection_control_steps"] += int(
        projection.get("control_steps", 0) or 0
    )
    stat["target_projection_clipped_control_steps"] += int(
        projection.get("clipped_control_steps", 0) or 0
    )
    stat["target_projection_clipped_joint_count"] += int(
        projection.get("clipped_joint_count", 0) or 0
    )
    stat["target_projection_max_correction_rad_values"].append(
        projection.get("max_correction_rad")
    )


def normalize_tracker_stats(tracker_stats: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        tracker_id: {
            "segments": stat["segments"],
            "completed_segments": stat["completed_segments"],
            "completion_rate": percentage(stat["completed_segments"], stat["segments"]),
            "quality_admitted_segments": stat["quality_admitted_segments"],
            "quality_admission_rate": percentage(
                stat["quality_admitted_segments"], stat["segments"]
            ),
            "falls": stat["falls"],
            "tracking_error_mean": finite_mean(stat["tracking_error_mean_values"]),
            "foot_slip_mean_mps": finite_mean(stat["foot_slip_mean_mps_values"]),
            "joint_limit_violation_frames": stat["joint_limit_violation_frames"],
            "target_projection_control_steps": stat["target_projection_control_steps"],
            "target_projection_clipped_control_steps": stat[
                "target_projection_clipped_control_steps"
            ],
            "target_projection_clipped_joint_count": stat[
                "target_projection_clipped_joint_count"
            ],
            "target_projection_max_correction_rad": max(
                (
                    float(value)
                    for value in stat["target_projection_max_correction_rad_values"]
                    if isinstance(value, (int, float))
                ),
                default=0.0,
            ),
        }
        for tracker_id, stat in sorted(tracker_stats.items())
    }


def attempts_for_reports(reports: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        attempt
        for report in reports
        for attempt in list(report.get("attempts") or [])
        if isinstance(attempt, dict)
    ]


def summarize(output_dir: Path) -> dict[str, Any]:
    record_path, rows, worker_local = source_records(output_dir)
    manifest_path = output_dir / "run_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    tracker_config = yaml.safe_load(TRACKER_CONFIG.read_text(encoding="utf-8")) or {}
    tracker_section = dict(tracker_config.get("tracker") or {})
    candidate_tracker_ids = list(tracker_section.get("candidate_tracker_ids") or [])
    integration_tracker_ids = list(tracker_section.get("enabled_tracker_ids") or [])
    allowed_routes = {
        (
            str(route.get("source_asset_id") or ""),
            str(route.get("target_asset_id") or ""),
            str(route.get("source_tracker_id") or ""),
            str(route.get("target_tracker_id") or ""),
        )
        for route in list(
            (tracker_config.get("tracker_routing") or {}).get(
                "validated_handoff_routes", []
            )
            or []
        )
        if isinstance(route, dict)
    }
    expected_task_ids = list(read_json(TASK_MANIFEST).get("task_ids") or [])
    lengths = (2, 3, 5, 8)
    by_length: dict[str, dict[str, Any]] = {}
    for length in lengths:
        selected = [row for row in rows if int(row.get("sequence_length") or 0) == length]
        successes = sum(bool(row.get("sequence_success", False)) for row in selected)
        by_length[str(length)] = {
            "episodes": len(selected),
            "sequence_successes": successes,
            "sequence_success_rate": percentage(successes, len(selected)),
            "falls": sum(bool(row.get("fall", False)) for row in selected),
            "physical_failures": sum(
                row.get("failure_category") == "physical_failure" for row in selected
            ),
            "resource_failures": sum(
                row.get("failure_category") == "resource_failure" for row in selected
            ),
            "runtime_failures": sum(
                row.get("failure_category") == "runtime_failure" for row in selected
            ),
        }

    tracker_stats = new_tracker_stats()
    handoffs: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "actual_switches": 0,
            "switch_completed": 0,
            "warm_start_committed": 0,
            "source_assets": Counter(),
            "target_assets": Counter(),
            "quality_admitted_paths": 0,
            "allowlisted_switches": 0,
            "unallowlisted_switches": 0,
            "route_failures": 0,
        }
    )
    boundary_metrics: dict[str, list[Any]] = defaultdict(list)
    failure_counts: Counter[str] = Counter()
    actual_switches = 0
    for row in rows:
        failure_counts[str(row.get("failure_category") or "none")] += 1
        reports = list(row.get("tracker_segment_reports") or [])
        for report in reports:
            add_tracker_report(tracker_stats, report)
        for index, (previous, current) in enumerate(zip(reports, reports[1:])):
            source = str(previous.get("executed_tracker") or "")
            target = str(current.get("executed_tracker") or "")
            if not source or not target or source == target:
                continue
            actual_switches += 1
            key = f"{source}->{target}"
            stat = handoffs[key]
            stat["actual_switches"] += 1
            stat["switch_completed"] += int(bool(current.get("switch_completed", False)))
            stat["warm_start_committed"] += int(
                bool((current.get("warm_start") or {}).get("committed", False))
            )
            source_asset = str(
                current.get("source_asset_id") or previous.get("asset_id") or ""
            )
            target_asset = str(current.get("target_asset_id") or "")
            stat["source_assets"][source_asset] += 1
            stat["target_assets"][target_asset] += 1
            allowlisted = (source_asset, target_asset, source, target) in allowed_routes
            stat["allowlisted_switches"] += int(allowlisted)
            stat["unallowlisted_switches"] += int(not allowlisted)
            handoff_path = reports[index : min(len(reports), index + 3)]
            attempts = attempts_for_reports(handoff_path)
            stat["quality_admitted_paths"] += int(
                bool(attempts)
                and all(bool(attempt.get("quality_admitted", False)) for attempt in attempts)
            )
            stat["route_failures"] += int(
                not allowlisted
                or not bool(current.get("switch_completed", False))
                or not bool((current.get("warm_start") or {}).get("committed", False))
            )
        for boundary in row.get("boundaries") or []:
            for name in (
                "delta_q_rad",
                "delta_qdot_rad_s",
                "mean_jerk_rad_s3",
                "foot_slip_m_s",
                "root_position_jump_m",
                "root_velocity_jump_m_s",
                "contact_state_change_rate",
            ):
                boundary_metrics[name].append(boundary.get(name))

    normalized_tracker_stats = normalize_tracker_stats(tracker_stats)
    normalized_handoffs = {
        route: {
            "actual_switches": stat["actual_switches"],
            "switch_completion_rate": percentage(
                stat["switch_completed"], stat["actual_switches"]
            ),
            "warm_start_commit_rate": percentage(
                stat["warm_start_committed"], stat["actual_switches"]
            ),
            "quality_admitted_path_rate": percentage(
                stat["quality_admitted_paths"], stat["actual_switches"]
            ),
            "allowlisted_switches": stat["allowlisted_switches"],
            "unallowlisted_switches": stat["unallowlisted_switches"],
            "route_failures": stat["route_failures"],
            "source_assets": dict(sorted(stat["source_assets"].items())),
            "target_assets": dict(sorted(stat["target_assets"].items())),
        }
        for route, stat in sorted(handoffs.items())
    }
    completed = len(rows)
    sequence_successes = sum(bool(row.get("sequence_success", False)) for row in rows)
    tracker_ids = sorted(
        {
            tracker_id
            for row in rows
            for tracker_id in list(row.get("selected_tracker_ids") or [])
            if tracker_id
        }
    )
    final_config_path = ROOT / "experiments/transition/config/final_93p8_v1.yaml"
    record_trackers = tracker_ids or list(
        integration_tracker_ids
    )
    reconstructed_hashes = {
        str(TASK_MANIFEST.relative_to(ROOT)): sha256(TASK_MANIFEST),
        str(TRACKER_CONFIG.relative_to(ROOT)): sha256(TRACKER_CONFIG),
        str(final_config_path.relative_to(ROOT)): sha256(final_config_path),
    }
    manifest_input_hashes = manifest.get("input_hashes")
    provenance_source = (
        "run_manifest"
        if manifest_input_hashes
        else "current_files_reconstructed_after_run_not_historical_input_evidence"
    )
    run_parameters = {
        "manifest_present": bool(manifest),
        "protocol": manifest.get("protocol") or common_record_value(rows, "protocol"),
        "methods": manifest.get("methods")
        or sorted({str(row.get("method")) for row in rows if row.get("method")}),
        "device": manifest.get("device") or common_record_value(rows, "execution_device"),
        "tracker_aware": manifest.get("tracker_aware")
        if "tracker_aware" in manifest
        else common_record_value(rows, "tracker_aware"),
        "tracker_profiles": manifest.get("tracker_profiles") or tracker_ids,
        "enabled_tracker_profiles": manifest.get("enabled_tracker_profiles")
        or integration_tracker_ids,
        "metric_protocol": manifest.get("metric_protocol")
        or common_record_value(rows, "metric_protocol"),
        "choreo_profile": manifest.get("choreo_profile")
        or common_record_value(rows, "route_profile"),
        "seed": manifest.get("seed") or common_record_value(rows, "seed"),
        "persistent_fall_frames_by_method": manifest.get("persistent_fall_frames_by_method")
        or {
            method: next(iter(values))
            for method, values in sorted(
                {
                    str(row.get("method")): {
                        row.get("persistent_fall_frames") for row in rows if row.get("method") == method
                    }
                    for method in {row.get("method") for row in rows if row.get("method")}
                }.items()
            )
            if len(values) == 1
        },
        "input_hashes": manifest_input_hashes or reconstructed_hashes,
        "input_hashes_source": provenance_source,
        "tracker_provenance": tracker_provenance(record_trackers),
        "candidate_tracker_provenance": tracker_provenance(candidate_tracker_ids),
        "tracker_provenance_source": provenance_source,
    }
    return {
        "protocol": PROTOCOL,
        "record_source": str(record_path),
        "worker_local_records": worker_local,
        "complete_task_set": set(row.get("task_id") for row in rows) == set(expected_task_ids)
        and completed == len(expected_task_ids),
        "run_parameters": run_parameters,
        "tracker_configuration": {
            "candidate_tracker_ids": candidate_tracker_ids,
            "integration_tracker_ids": integration_tracker_ids,
            "routing": dict(tracker_config.get("tracker_routing") or {}),
            "handoff": dict(tracker_config.get("handoff") or {}),
        },
        "episodes": {
            "observed": completed,
            "expected": len(expected_task_ids),
            "sequence_successes": sequence_successes,
            "sequence_success_rate": percentage(sequence_successes, completed),
            "fall_rate": percentage(sum(bool(row.get("fall", False)) for row in rows), completed),
            "failure_categories": dict(sorted(failure_counts.items())),
        },
        "by_sequence_length": by_length,
        "boundary_metrics": {
            name: finite_mean(values) for name, values in sorted(boundary_metrics.items())
        },
        "actual_cross_tracker_switches": actual_switches,
        "validated_handoff_route_count": len(allowed_routes),
        "tracker_metrics": normalized_tracker_stats,
        "handoff_metrics": normalized_handoffs,
    }


def write_outputs(output_dir: Path, summary: dict[str, Any]) -> None:
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "multi_tracker_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (results_dir / "multi_tracker_tracker_metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        columns = [
            "tracker_id",
            "segments",
            "completed_segments",
            "completion_rate",
            "quality_admitted_segments",
            "quality_admission_rate",
            "falls",
            "tracking_error_mean",
            "foot_slip_mean_mps",
            "joint_limit_violation_frames",
            "target_projection_control_steps",
            "target_projection_clipped_control_steps",
            "target_projection_clipped_joint_count",
            "target_projection_max_correction_rad",
        ]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for tracker_id, values in summary["tracker_metrics"].items():
            writer.writerow({"tracker_id": tracker_id, **values})
    parameters = summary["run_parameters"]
    routing = summary["tracker_configuration"]["routing"]
    handoff = summary["tracker_configuration"]["handoff"]
    lines = [
        "# Multi-Tracker Experimental Metrics",
        "",
        f"- Records: {summary['episodes']['observed']}/{summary['episodes']['expected']}",
        f"- Complete task set: {summary['complete_task_set']}",
        f"- Worker-local source: {summary['worker_local_records']}",
        f"- Sequence SR: {summary['episodes']['sequence_success_rate']!s}",
        f"- Fall rate: {summary['episodes']['fall_rate']!s}",
        f"- Actual cross-tracker switches: {summary['actual_cross_tracker_switches']}",
        f"- Candidate trackers: {summary['tracker_configuration']['candidate_tracker_ids']}",
        f"- Integration trackers: {summary['tracker_configuration']['integration_tracker_ids']}",
        f"- Validated directed routes: {summary['validated_handoff_route_count']}",
        "",
        "## Frozen run parameters",
        "",
        f"- Protocol / device / seed: {parameters['protocol']} / {parameters['device']} / {parameters['seed']}",
        f"- Metric protocol: {parameters['metric_protocol']}",
        f"- Tracker-aware: {parameters['tracker_aware']}",
        f"- Routing mode / exact-route guard: {routing.get('mode')} / {routing.get('require_validated_handoff_routes')}",
        f"- Handoff: {handoff}",
        f"- Input hashes ({parameters['input_hashes_source']}): {parameters['input_hashes']}",
        "",
        "## Tracker quality",
        "",
        "| Tracker | Segments | Completion | Quality admission | Tracking error | Foot slip | Joint-limit frames | Projection clips (steps/joints) | Max projection (rad) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tracker_id, values in summary["tracker_metrics"].items():
        lines.append(
            "| {id} | {segments} | {completion} | {quality} | {tracking} | {slip} | {limits} | {clip_steps}/{clip_joints} | {max_correction} |".format(
                id=tracker_id,
                segments=values["segments"],
                completion=values["completion_rate"],
                quality=values["quality_admission_rate"],
                tracking=values["tracking_error_mean"],
                slip=values["foot_slip_mean_mps"],
                limits=values["joint_limit_violation_frames"],
                clip_steps=values["target_projection_clipped_control_steps"],
                clip_joints=values["target_projection_clipped_joint_count"],
                max_correction=values["target_projection_max_correction_rad"],
            )
        )
    lines.extend([
        "",
        "## Directed handoffs",
        "",
        "| Route | Switches | Allowlisted | Completion | Warm start | Quality path | Route failures |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for route, values in summary["handoff_metrics"].items():
        lines.append(
            "| {route} | {switches} | {allowlisted} | {completion} | {warm} | {quality} | {failures} |".format(
                route=route,
                switches=values["actual_switches"],
                allowlisted=values["allowlisted_switches"],
                completion=values["switch_completion_rate"],
                warm=values["warm_start_commit_rate"],
                quality=values["quality_admitted_path_rate"],
                failures=values["route_failures"],
            )
        )
    (results_dir / "multi_tracker_metrics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def first_target_handoff_report(reports: Iterable[dict[str, Any]], target: str) -> dict[str, Any]:
    return next(
        (
            report
            for report in reports
            if str(report.get("executed_tracker") or "") == target
            and bool(report.get("switch_requested", False))
        ),
        {},
    )


def boundary_for_pair(
    boundaries: Iterable[dict[str, Any]], source: str, target: str
) -> dict[str, Any]:
    return next(
        (
            boundary
            for boundary in boundaries
            if str(boundary.get("source_tracker") or "") == source
            and str(boundary.get("target_tracker") or "") == target
        ),
        {},
    )


def normalize_asset_override_audit(value: Any) -> dict[str, Any] | None:
    """Provide stable fields for manifests written before selection modes existed."""
    if not isinstance(value, dict):
        return None
    audit = dict(value)
    selected = dict(audit.get("selected_assets_by_action") or {})
    explicit = dict(audit.get("explicit_candidate_assets_by_action") or {})
    formal = dict(
        audit.get("formal_override_assets_by_action")
        or audit.get("frozen_assets_by_action")
        or {}
    )
    audit["selection_mode_by_action"] = dict(
        audit.get("selection_mode_by_action")
        or {
            action_id: (
                "explicit_same_action_registry_asset"
                if explicit.get(action_id) is not None
                else "formal_override"
                if formal.get(action_id) is not None
                else "runtime_registry_default"
            )
            for action_id in selected
        }
    )
    return audit


def summarize_pairwise(output_dir: Path) -> dict[str, Any]:
    """Summarize a bounded ``raw_pairs.jsonl`` diagnostic without merging it."""
    record_path = output_dir / "raw_pairs.jsonl"
    if not record_path.is_file():
        raise FileNotFoundError(f"expected pairwise raw records: {record_path}")
    rows = read_jsonl(record_path)
    manifest_path = output_dir / "run_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    tracker_config = yaml.safe_load(TRACKER_CONFIG.read_text(encoding="utf-8")) or {}
    tracker_section = dict(tracker_config.get("tracker") or {})
    candidate_tracker_ids = list(tracker_section.get("candidate_tracker_ids") or [])
    manifest_tracker_ids = [str(item) for item in manifest.get("tracker_ids") or []]
    tracker_ids = manifest_tracker_ids or candidate_tracker_ids
    expected_pairs = [
        {
            "source_tracker": str(item.get("source_tracker") or ""),
            "target_tracker": str(item.get("target_tracker") or ""),
        }
        for item in list(manifest.get("directed_pairs") or [])
        if isinstance(item, dict)
    ]
    tracker_stats = new_tracker_stats()
    pair_rows: list[dict[str, Any]] = []
    failure_counts: Counter[str] = Counter()
    for row in rows:
        pair = dict(row.get("pair") or {})
        source = str(pair.get("source_tracker") or "")
        target = str(pair.get("target_tracker") or "")
        reports = list(row.get("tracker_segment_reports") or [])
        for report in reports:
            add_tracker_report(tracker_stats, report)
        attempts = attempts_for_reports(reports)
        non_admitted = [
            {
                "tracker_id": str(
                    attempt.get("tracker_id") or attempt.get("executed_tracker") or ""
                ),
                "failure_reason": attempt.get("failure_reason"),
                "fell": bool(attempt.get("fell", False)),
                "tracking_error_mean": attempt.get("tracking_error_mean"),
                "foot_slip_mean_mps": attempt.get("foot_slip_mean_mps"),
                "joint_limit_violation_frames": attempt.get(
                    "joint_limit_violation_frames", 0
                ),
            }
            for attempt in attempts
            if not bool(attempt.get("quality_admitted", False))
        ]
        actual_path = [str(item) for item in row.get("actual_tracker_path") or []]
        actual_edge = any(
            left == source and right == target
            for left, right in zip(actual_path, actual_path[1:])
        )
        handoff = first_target_handoff_report(reports, target)
        boundary = boundary_for_pair(row.get("boundaries") or [], source, target)
        failure_category = str(row.get("failure_category") or "none")
        failure_counts[failure_category] += 1
        pair_rows.append(
            {
                "trial_key": row.get("trial_key"),
                "task_id": row.get("task_id"),
                "prompt": row.get("prompt"),
                "source_tracker": source,
                "target_tracker": target,
                "actual_tracker_path": actual_path,
                "actual_switch_count": int(row.get("actual_switch_count", 0) or 0),
                "actual_source_target_edge": actual_edge,
                "source_asset_id": handoff.get("source_asset_id"),
                "target_asset_id": handoff.get("target_asset_id"),
                "sequence_success": bool(row.get("sequence_success", False)),
                "action_successes": list(row.get("action_successes") or []),
                "fall": bool(row.get("fall", False)),
                "failure_category": failure_category,
                "failure_message": row.get("failure_message"),
                "quality_admitted_whole_path": bool(attempts)
                and not non_admitted,
                "non_admitted_segments": non_admitted,
                "handoff": {
                    "report_present": bool(handoff),
                    "switch_requested": bool(handoff.get("switch_requested", False)),
                    "switch_execution_started": bool(
                        handoff.get("switch_execution_started", False)
                    ),
                    "switch_executed": bool(handoff.get("switch_executed", False)),
                    "switch_completed": bool(handoff.get("switch_completed", False)),
                    "warm_start_committed": bool(
                        (handoff.get("warm_start") or {}).get("committed", False)
                    ),
                    "warm_start_history_steps": (handoff.get("warm_start") or {}).get(
                        "history_steps"
                    ),
                    "prewarm_steps": handoff.get("prewarm_steps"),
                    "ramp_steps": handoff.get("ramp_steps"),
                    "ramp_schedule": handoff.get("handoff_ramp_schedule"),
                },
                "boundary_metrics": {
                    name: boundary.get(name)
                    for name in (
                        "switch_success",
                        "target_continued",
                        "target_sustain_success",
                        "switch_latency_s",
                        "delta_q_rad",
                        "delta_qdot_rad_s",
                        "mean_jerk_rad_s3",
                        "foot_slip_m_s",
                        "root_position_jump_m",
                        "root_velocity_jump_m_s",
                        "contact_state_change_rate",
                    )
                },
            }
        )

    observed_keys = {
        (item["source_tracker"], item["target_tracker"])
        for item in pair_rows
        if item["source_tracker"] and item["target_tracker"]
    }
    expected_keys = {
        (item["source_tracker"], item["target_tracker"])
        for item in expected_pairs
        if item["source_tracker"] and item["target_tracker"]
    }
    validation_path = output_dir / "pairwise_validation.json"
    validation = read_json(validation_path) if validation_path.is_file() else None
    asset_override_audit = normalize_asset_override_audit(
        manifest.get("asset_override_audit")
    )
    return {
        "protocol": PROTOCOL,
        "report_kind": "pairwise_preflight",
        "record_source": str(record_path),
        "run_parameters": {
            "manifest_present": bool(manifest),
            "protocol": manifest.get("protocol") or common_record_value(rows, "protocol"),
            "device": common_record_value(rows, "execution_device"),
            "seed": common_record_value(rows, "seed"),
            "task": manifest.get("task")
            or {
                "task_id": common_record_value(rows, "task_id"),
                "prompt": common_record_value(rows, "prompt"),
            },
            "pairwise_handoff_stage": manifest.get("pairwise_handoff_stage")
            or common_record_value(rows, "pairwise_handoff_stage"),
            "handoff_config_overrides": manifest.get("handoff_config_overrides")
            or common_record_value(rows, "handoff_config_overrides"),
            "asset_override_audit": asset_override_audit,
            "asset_override_key": manifest.get("asset_override_key")
            or common_record_value(rows, "asset_override_key"),
            "candidate_tracker_ids": tracker_ids,
            "candidate_tracker_provenance": tracker_provenance(tracker_ids),
            "resource_preflight": manifest.get("resource_preflight"),
            "input_hashes": manifest.get("input_hashes"),
        },
        "pairwise_coverage": {
            "expected_pairs": len(expected_keys),
            "observed_records": len(pair_rows),
            "observed_unique_pairs": len(observed_keys),
            "missing_pairs": [
                f"{source}->{target}"
                for source, target in sorted(expected_keys - observed_keys)
            ],
            "unexpected_pairs": [
                f"{source}->{target}"
                for source, target in sorted(observed_keys - expected_keys)
            ],
        },
        "outcomes": {
            "sequence_successes": sum(
                bool(item["sequence_success"]) for item in pair_rows
            ),
            "physical_failures": sum(
                item["failure_category"] == "physical_failure" for item in pair_rows
            ),
            "resource_failures": sum(
                item["failure_category"] == "resource_failure" for item in pair_rows
            ),
            "runtime_failures": sum(
                item["failure_category"] == "runtime_failure" for item in pair_rows
            ),
            "whole_path_quality_admitted": sum(
                bool(item["quality_admitted_whole_path"]) for item in pair_rows
            ),
            "actual_source_target_edges": sum(
                bool(item["actual_source_target_edge"]) for item in pair_rows
            ),
            "failure_categories": dict(sorted(failure_counts.items())),
        },
        "tracker_metrics": normalize_tracker_stats(tracker_stats),
        "pairs": pair_rows,
        "pairwise_validation": validation,
    }


def write_pairwise_outputs(output_dir: Path, summary: dict[str, Any]) -> None:
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "multi_tracker_pairwise_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    columns = [
        "source_tracker",
        "target_tracker",
        "task_id",
        "sequence_success",
        "fall",
        "failure_category",
        "actual_source_target_edge",
        "actual_switch_count",
        "quality_admitted_whole_path",
        "switch_execution_started",
        "switch_executed",
        "switch_completed",
        "warm_start_committed",
        "switch_success",
        "target_continued",
        "target_sustain_success",
        "switch_latency_s",
        "delta_q_rad",
        "delta_qdot_rad_s",
        "mean_jerk_rad_s3",
        "foot_slip_m_s",
        "root_position_jump_m",
        "root_velocity_jump_m_s",
        "contact_state_change_rate",
    ]
    with (results_dir / "multi_tracker_pairwise_metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for item in summary["pairs"]:
            handoff = dict(item["handoff"])
            writer.writerow(
                {
                    key: item.get(key) for key in columns
                }
                | {
                    "switch_execution_started": handoff["switch_execution_started"],
                    "switch_executed": handoff["switch_executed"],
                    "switch_completed": handoff["switch_completed"],
                    "warm_start_committed": handoff["warm_start_committed"],
                }
                | dict(item["boundary_metrics"])
            )
    coverage = summary["pairwise_coverage"]
    outcomes = summary["outcomes"]
    parameters = summary["run_parameters"]
    asset_audit = dict(summary["run_parameters"].get("asset_override_audit") or {})
    lines = [
        "# Multi-Tracker Pairwise Experimental Metrics",
        "",
        f"- Records: {coverage['observed_records']}/{coverage['expected_pairs']} expected pairs",
        f"- Unique pairs: {coverage['observed_unique_pairs']}",
        f"- Actual source→target edges: {outcomes['actual_source_target_edges']}",
        f"- Whole-path quality admitted: {outcomes['whole_path_quality_admitted']}",
        f"- Physical/resource/runtime failures: {outcomes['physical_failures']}/{outcomes['resource_failures']}/{outcomes['runtime_failures']}",
        f"- Protocol / device / seed: {parameters['protocol']} / {parameters['device']} / {parameters['seed']}",
        f"- Frozen task: {parameters['task']}",
        f"- Handoff stage / overrides: {parameters['pairwise_handoff_stage']} / {parameters['handoff_config_overrides']}",
        f"- Candidate profiles: {parameters['candidate_tracker_ids']}",
        f"- Selected action assets: {asset_audit.get('selected_assets_by_action')}",
        f"- Asset selection modes: {asset_audit.get('selection_mode_by_action')}",
        "",
        "## Directed pairs",
        "",
        "| Route | Physical | Quality | Actual edge | Warm start | Fall | Failure | Δq | Δqdot | Jerk | Slip |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for item in summary["pairs"]:
        metrics = item["boundary_metrics"]
        lines.append(
            "| {source}->{target} | {physical} | {quality} | {edge} | {warm} | {fall} | {failure} | {dq} | {dqdot} | {jerk} | {slip} |".format(
                source=item["source_tracker"],
                target=item["target_tracker"],
                physical=item["sequence_success"],
                quality=item["quality_admitted_whole_path"],
                edge=item["actual_source_target_edge"],
                warm=item["handoff"]["warm_start_committed"],
                fall=item["fall"],
                failure=item["failure_category"],
                dq=metrics["delta_q_rad"],
                dqdot=metrics["delta_qdot_rad_s"],
                jerk=metrics["mean_jerk_rad_s3"],
                slip=metrics["foot_slip_m_s"],
            )
        )
    lines.extend([
        "",
        "## Tracker quality and target projection",
        "",
        "| Tracker | Segments | Completion | Quality admission | Falls | Joint-limit frames | Projection clips (steps/joints) | Max projection (rad) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for tracker_id, values in summary["tracker_metrics"].items():
        lines.append(
            "| {tracker} | {segments} | {completion} | {quality} | {falls} | {limits} | {clip_steps}/{clip_joints} | {max_correction} |".format(
                tracker=tracker_id,
                segments=values["segments"],
                completion=values["completion_rate"],
                quality=values["quality_admission_rate"],
                falls=values["falls"],
                limits=values["joint_limit_violation_frames"],
                clip_steps=values["target_projection_clipped_control_steps"],
                clip_joints=values["target_projection_clipped_joint_count"],
                max_correction=values["target_projection_max_correction_rad"],
            )
        )
    (results_dir / "multi_tracker_pairwise_metrics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    if (output_dir / "raw_pairs.jsonl").is_file():
        summary = summarize_pairwise(output_dir)
        write_pairwise_outputs(output_dir, summary)
    else:
        summary = summarize(output_dir)
        write_outputs(output_dir, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
