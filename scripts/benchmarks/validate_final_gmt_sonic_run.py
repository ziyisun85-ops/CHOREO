#!/usr/bin/env python3
"""Validate the frozen ``final_93p8_gmt_sonic_v1`` promotion candidate."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "final_93p8_gmt_sonic_v1"
BASE_PROTOCOL = "final_93p8_v1"
CONFIG_PATH = ROOT / "experiments/transition/config/final_93p8_gmt_sonic_v1.yaml"
TASK_MANIFEST_PATH = ROOT / "experiments/transition/config/fair_transition_tasks_130.json"
ALLOWED_TRACKERS = {"gmt_g1", "sonic_g1"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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


def episode_success(row: dict[str, Any]) -> bool:
    length = int(row.get("sequence_length", 0))
    actions = list(row.get("action_successes") or [])
    boundaries = list(row.get("boundaries") or [])
    return (
        len(actions) == length
        and all(actions)
        and len(boundaries) == max(0, length - 1)
        and all(
            bool(boundary.get("attempted"))
            and bool(boundary.get("target_correct"))
            and bool(boundary.get("transition_success"))
            for boundary in boundaries
        )
    )


def route_key(route: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(route.get("source_asset_id") or ""),
        str(route.get("target_asset_id") or ""),
        str(route.get("source_tracker_id") or ""),
        str(route.get("target_tracker_id") or ""),
    )


def pairwise_artifact_admitted(route: dict[str, Any]) -> bool:
    relative = str(route.get("pairwise_validation") or "")
    path = ROOT / relative
    if not path.is_file():
        return False
    expected_hash = str(route.get("pairwise_validation_sha256") or "")
    if expected_hash and sha256(path) != expected_hash:
        return False
    try:
        payload = read_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return bool(payload.get("integration_entry_allowed", False))


def reports_quality_admitted(reports: list[dict[str, Any]]) -> bool:
    attempts = [
        attempt
        for report in reports
        for attempt in list(report.get("attempts") or [])
    ]
    return bool(attempts) and all(
        bool(attempt.get("quality_admitted", False)) for attempt in attempts
    )


def frozen_evidence_errors(config: dict[str, Any]) -> list[str]:
    evidence = dict(config.get("evidence") or {})
    paths = {
        "base_final_profile_sha256": ROOT / "experiments/transition/config/final_93p8_v1.yaml",
        "task_manifest_sha256": TASK_MANIFEST_PATH,
        "formal_registry_sha256": ROOT / "experiments/main_table/config/skills_formal_snapshot.yaml",
        "asset_overrides_sha256": ROOT / "experiments/transition/config/asset_quality_overrides_c3_b23_b24_dance_throw_original_c13_c14_c16_c19_c26_v6.json",
        "harness_sha256": ROOT / "configs/harness.yaml",
        "transitions_sha256": ROOT / "configs/transitions.yaml",
        "robot_model_sha256": ROOT / "assets/robots/g1/g1.xml",
        "gmt_checkpoint_sha256": ROOT / "assets/trackers/gmt_g1/pretrained.pt",
        "gmt_profile_sha256": ROOT / "configs/trackers/gmt_g1.yaml",
        "sonic_profile_sha256": ROOT / "configs/trackers/sonic_g1.yaml",
        "sonic_encoder_sha256": ROOT / "external_baselines/sonic/gear_sonic_deploy/policy/release/model_encoder.onnx",
        "sonic_decoder_sha256": ROOT / "external_baselines/sonic/gear_sonic_deploy/policy/release/model_decoder.onnx",
    }
    errors: list[str] = []
    for field, path in paths.items():
        expected = str(evidence.get(field) or "")
        if not expected:
            errors.append(f"missing_frozen_hash:{field}")
        elif not path.is_file():
            errors.append(f"missing_frozen_input:{field}:{path}")
        elif sha256(path) != expected:
            errors.append(f"frozen_input_sha256_mismatch:{field}:{path}")
    return errors


def validate(output_dir: Path, *, preflight: bool = False) -> dict[str, Any]:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    acceptance = dict(config.get("acceptance") or {})
    expected_by_length = {
        int(length): int(count)
        for length, count in dict(acceptance.get("expected_by_length") or {}).items()
    }
    expected_task_ids = [
        str(task_id) for task_id in list(read_json(TASK_MANIFEST_PATH).get("task_ids") or [])
    ]
    required_paths = {
        "raw": output_dir / "raw_trials.jsonl",
        "status": output_dir / "run_status.json",
        "manifest": output_dir / "run_manifest.json",
        "table": output_dir / "results/table3_transition_full.json",
    }
    missing = [str(path) for path in required_paths.values() if not path.is_file()]
    if missing:
        return {
            "status": "failed",
            "promotion_status": "not_evaluated",
            "integrity_status": "failed",
            "protocol": PROTOCOL,
            "errors": [f"missing_required_file:{path}" for path in missing],
        }

    rows = read_jsonl(required_paths["raw"])
    status = read_json(required_paths["status"])
    manifest = read_json(required_paths["manifest"])
    table = json.loads(required_paths["table"].read_text(encoding="utf-8"))
    errors: list[str] = frozen_evidence_errors(config)
    performance_errors: list[str] = []
    route_failures: list[str] = []
    quality_failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    routing = dict(config.get("tracker_routing") or {})
    routes = list(routing.get("validated_handoff_routes") or [])
    admitted_routes = {
        route_key(route)
        for route in routes
        if isinstance(route, dict)
        and all(route_key(route))
        and pairwise_artifact_admitted(route)
    }
    check(len(admitted_routes) == len(routes) > 0, "invalid_or_unadmitted_route_config")

    expected_count = int(acceptance.get("expected_tasks", 130))
    check(manifest.get("protocol") == PROTOCOL, "manifest_protocol_mismatch")
    check(manifest.get("methods") == ["choreo"], "manifest_not_choreo_only")
    check(manifest.get("device") == "cpu", "manifest_device_not_cpu")
    check(bool(manifest.get("tracker_aware")), "manifest_tracker_aware_disabled")
    check(manifest.get("enabled_tracker_profiles") == sorted(ALLOWED_TRACKERS), "enabled_tracker_set_mismatch")
    check(manifest.get("route_profiles_by_method") == {"choreo": BASE_PROTOCOL}, "base_route_profile_mismatch")
    check(manifest.get("persistent_fall_frames_by_method") == {"choreo": 25}, "fall_contract_mismatch")
    check(manifest.get("test_time_gradient_updates") == 0, "test_time_updates_nonzero")
    check(manifest.get("gold_action_ids_read_by_method") is False, "gold_action_ids_exposed")
    check(manifest.get("tracker_assignment_timing") == "pre_execution_per_sequence", "assignment_timing_mismatch")
    check(manifest.get("tracker_online_outcome_updates") is False, "online_outcome_updates_enabled")
    check(
        manifest.get("execution_scope") == ("preflight" if preflight else "full_manifest"),
        "execution_scope_mismatch",
    )
    check(status.get("status") == "complete", "run_status_not_complete")

    task_ids = [str(row.get("task_id") or "") for row in rows]
    check(len(task_ids) == len(set(task_ids)), "duplicate_task_ids")
    check(
        len({str(row.get("trial_key") or "") for row in rows}) == len(rows),
        "duplicate_trial_keys",
    )
    if preflight:
        check(bool(rows), "preflight_has_no_rows")
        check(set(task_ids) <= set(expected_task_ids), "preflight_contains_unknown_task")
    else:
        check(len(rows) == expected_count, f"record_count:{len(rows)}/{expected_count}")
        check(set(task_ids) == set(expected_task_ids), "frozen_task_set_mismatch")
        check(
            Counter(int(row.get("sequence_length", 0)) for row in rows)
            == Counter(expected_by_length),
            "sequence_length_distribution_mismatch",
        )
        check(status.get("completed") == expected_count, "run_status_completed_mismatch")
        check(status.get("expected") == expected_count, "run_status_expected_mismatch")

    resource_failures: list[str] = []
    runtime_failures: list[str] = []
    scope_exclusions: list[str] = []
    actual_trackers: set[str] = set()
    requested_skill_counts: Counter[str] = Counter()
    switch_pairs: Counter[str] = Counter()
    actual_switches = 0
    admitted_switches = 0
    for row in rows:
        task_id = str(row.get("task_id") or "")
        check(row.get("protocol") == PROTOCOL, f"row_protocol_mismatch:{task_id}")
        check(row.get("execution_device") == "cpu", f"row_device_mismatch:{task_id}")
        check(bool(row.get("tracker_aware")), f"row_tracker_aware_disabled:{task_id}")
        check(row.get("persistent_fall_frames") == 25, f"row_fall_contract_mismatch:{task_id}")
        check(row.get("recovery_executable") is False, f"row_recovery_enabled:{task_id}")
        check(row.get("test_time_gradient_updates") == 0, f"row_test_time_updates_nonzero:{task_id}")
        failure = str(row.get("failure_category") or "")
        if failure == "resource_failure":
            resource_failures.append(task_id)
        elif failure == "runtime_failure":
            runtime_failures.append(task_id)
        elif failure == "scope_exclusion":
            scope_exclusions.append(task_id)

        reports = list(row.get("tracker_segment_reports") or [])
        report_trackers = {
            str(report.get("executed_tracker") or "") for report in reports
            if report.get("executed_tracker")
        }
        path_trackers = {
            str(value)
            for value in list(row.get("actual_tracker_path") or [])
            if value
        }
        actual_trackers.update(report_trackers | path_trackers)
        check(
            (report_trackers | path_trackers) <= ALLOWED_TRACKERS,
            f"unapproved_actual_tracker:{task_id}",
        )
        requested_actions = set(str(value) for value in list(row.get("action_ids") or []))
        for report in reports:
            tracker_id = str(report.get("executed_tracker") or "")
            if str(report.get("segment_type") or "") == "skill" and str(
                report.get("action_id") or ""
            ) in requested_actions:
                requested_skill_counts[tracker_id] += 1

        for index in range(1, len(reports)):
            source = str(reports[index - 1].get("executed_tracker") or "")
            target = str(reports[index].get("executed_tracker") or "")
            if not source or not target or source == target:
                continue
            actual_switches += 1
            switch_pairs[f"{source}->{target}"] += 1
            handoff = reports[index]
            key = (
                str(handoff.get("source_asset_id") or ""),
                str(handoff.get("target_asset_id") or ""),
                source,
                target,
            )
            readable = f"{task_id}:{source}->{target}:{key[0]}->{key[1]}"
            if key not in admitted_routes:
                route_failures.append("unadmitted_route:" + readable)
                continue
            for field in (
                "switch_requested",
                "switch_execution_started",
                "switch_executed",
                "switch_completed",
            ):
                if not bool(handoff.get(field, False)):
                    route_failures.append(f"{field}_false:" + readable)
            if not bool((handoff.get("warm_start") or {}).get("committed", False)):
                route_failures.append("warm_start_not_committed:" + readable)
            path_reports = reports[index - 1 : min(len(reports), index + 2)]
            if reports_quality_admitted(path_reports):
                admitted_switches += 1
            else:
                quality_failures.append("quality_gate_failed:" + readable)

    check(actual_trackers == ALLOWED_TRACKERS, f"actual_tracker_set:{sorted(actual_trackers)}")
    minimum_sonic = int(acceptance.get("minimum_sonic_requested_skill_segments", 1))
    check(
        requested_skill_counts["sonic_g1"] >= minimum_sonic,
        f"sonic_requested_skill_segments:{requested_skill_counts['sonic_g1']}/{minimum_sonic}",
    )
    minimum_switches = int(
        acceptance.get("minimum_quality_admitted_cross_tracker_switches", 1)
    )
    check(actual_switches >= minimum_switches, f"actual_switches:{actual_switches}/{minimum_switches}")
    check(admitted_switches >= minimum_switches, f"admitted_switches:{admitted_switches}/{minimum_switches}")
    check(not route_failures, f"route_failures:{route_failures}")
    check(not quality_failures, f"quality_failures:{quality_failures}")
    check(
        len(resource_failures) <= int(acceptance.get("maximum_resource_failures", 0)),
        f"resource_failures:{resource_failures}",
    )
    check(
        len(runtime_failures) <= int(acceptance.get("maximum_runtime_failures", 0)),
        f"runtime_failures:{runtime_failures}",
    )
    check(
        len(scope_exclusions) <= int(acceptance.get("maximum_scope_exclusions", 0)),
        f"scope_exclusions:{scope_exclusions}",
    )

    trace_errors: list[str] = []
    validated_trace_count = 0
    for row in rows:
        relative = str(row.get("trace_path") or "")
        expected_hash = str(row.get("trace_sha256") or "")
        if not relative and not expected_hash:
            if not episode_success(row) and row.get("failure_category") == "physical_failure":
                continue
            trace_errors.append(f"{row.get('task_id')}:missing_trace_metadata")
            continue
        if not relative or not expected_hash:
            trace_errors.append(f"{row.get('task_id')}:incomplete_trace_metadata")
            continue
        path = ROOT / relative
        if not path.is_file():
            trace_errors.append(f"{row.get('task_id')}:missing_trace")
        elif sha256(path) != expected_hash:
            trace_errors.append(f"{row.get('task_id')}:trace_sha256_mismatch")
        else:
            validated_trace_count += 1
    check(not trace_errors, f"trace_errors:{trace_errors}")

    input_hash_errors: list[str] = []
    for relative, expected_hash in dict(manifest.get("input_hashes") or {}).items():
        path = ROOT / str(relative)
        if not path.is_file():
            input_hash_errors.append(f"missing:{relative}")
        elif sha256(path) != str(expected_hash):
            input_hash_errors.append(f"changed:{relative}")
    check(not input_hash_errors, f"input_hash_errors:{input_hash_errors}")

    successes_by_length = {
        length: sum(
            episode_success(row)
            for row in rows
            if int(row.get("sequence_length", 0)) == length
        )
        for length in expected_by_length
    }
    successes = sum(episode_success(row) for row in rows)
    falls = sum(bool(row.get("fall")) for row in rows)
    if not preflight:
        minimum_overall = int(acceptance.get("minimum_successes_overall", 125))
        if successes < minimum_overall:
            performance_errors.append(f"overall_successes:{successes}/{minimum_overall}")
        minimum_by_length = {
            int(length): int(count)
            for length, count in dict(
                acceptance.get("minimum_successes_by_length") or {}
            ).items()
        }
        for length, minimum in minimum_by_length.items():
            if successes_by_length.get(length, 0) < minimum:
                performance_errors.append(
                    f"length_{length}_successes:{successes_by_length.get(length, 0)}/{minimum}"
                )
        maximum_falls = int(acceptance.get("maximum_falls", 5))
        if falls > maximum_falls:
            performance_errors.append(f"falls:{falls}/{maximum_falls}")

    choreo_table = next(
        (row for row in table if row.get("Method") == "CHOREO"), None
    )
    check(choreo_table is not None, "missing_choreo_aggregate")
    if choreo_table is not None:
        check(int(choreo_table.get("Episodes", -1)) == len(rows), "aggregate_episode_count_mismatch")

    integrity_status = "passed" if not errors else "failed"
    promotion_ready = not preflight and not errors and not performance_errors
    return {
        "status": "passed" if (not errors and (preflight or not performance_errors)) else "failed",
        "integrity_status": integrity_status,
        "promotion_status": (
            "ready" if promotion_ready else "not_evaluated" if preflight else "failed"
        ),
        "protocol": PROTOCOL,
        "scope": "preflight" if preflight else "frozen_130_task_development_set",
        "validated_at": dt.datetime.now().astimezone().isoformat(),
        "output_dir": str(output_dir),
        "records": len(rows),
        "raw_sha256": sha256(required_paths["raw"]),
        "successes": successes,
        "successes_by_length": {str(k): v for k, v in successes_by_length.items()},
        "falls": falls,
        "actual_trackers": sorted(actual_trackers),
        "requested_skill_segments_by_tracker": dict(sorted(requested_skill_counts.items())),
        "actual_cross_tracker_switches": actual_switches,
        "quality_admitted_cross_tracker_switches": admitted_switches,
        "switch_pairs": dict(sorted(switch_pairs.items())),
        "validated_trace_count": validated_trace_count,
        "resource_failures": resource_failures,
        "runtime_failures": runtime_failures,
        "scope_exclusions": scope_exclusions,
        "route_failures": route_failures,
        "quality_failures": quality_failures,
        "errors": errors,
        "performance_errors": performance_errors,
        "acceptance": acceptance,
        "paper_scope": (
            "A passed full run is a frozen GMT+SONIC Tracker-aware mainline result "
            "on the 130-task development set. It does not prove general multi-Tracker superiority."
        ),
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# CHOREO GMT+SONIC 主线候选验收",
        "",
        f"- 验收状态：`{result['status']}`",
        f"- 晋级状态：`{result['promotion_status']}`",
        f"- 协议：`{PROTOCOL}`",
        f"- 范围：`{result.get('scope')}`",
        f"- 记录：{result.get('records', 0)}；成功：{result.get('successes', 0)}；跌倒：{result.get('falls', 0)}",
        f"- 实际 Tracker：`{result.get('actual_trackers', [])}`",
        f"- 真实跨 Tracker 交接：{result.get('actual_cross_tracker_switches', 0)}；质量通过：{result.get('quality_admitted_cross_tracker_switches', 0)}",
        "- 结论边界：完整验收仅说明冻结 130-task 开发集上的 GMT+SONIC 主线接入，不证明多 Tracker 普遍优于 GMT。",
    ]
    if result.get("errors") or result.get("performance_errors"):
        lines.extend(["", "## 未通过项", ""])
        lines.extend(
            f"- `{item}`"
            for item in list(result.get("errors") or [])
            + list(result.get("performance_errors") or [])
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate a declared subset without evaluating promotion thresholds.",
    )
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    result = validate(output_dir, preflight=args.preflight)
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "final_gmt_sonic_validation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (results_dir / "final_gmt_sonic_validation.md").write_text(
        render_markdown(result), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
