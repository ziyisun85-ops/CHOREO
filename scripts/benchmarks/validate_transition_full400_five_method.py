#!/usr/bin/env python3
"""Validate and summarize the frozen 400-task x five-method GMT benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
METHODS = (
    "direct",
    "fixed_hermite",
    "fixed_stand_bridge",
    "motion_matching",
    "choreo",
)
LABELS = {
    "direct": "Direct",
    "fixed_hermite": "Fixed Hermite",
    "fixed_stand_bridge": "Fixed Stand Bridge",
    "motion_matching": "Motion Matching",
    "choreo": "CHOREO",
}
LENGTHS = (2, 3, 5, 8)
EXPECTED_PER_METHOD_LENGTH = 100
EXPECTED_TASKS = len(LENGTHS) * EXPECTED_PER_METHOD_LENGTH
EXPECTED_RECORDS = len(METHODS) * EXPECTED_TASKS
EXPECTED_BOUNDARIES = len(METHODS) * sum(
    EXPECTED_PER_METHOD_LENGTH * (length - 1) for length in LENGTHS
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def episode_success(row: dict[str, Any]) -> bool:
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


def close(left: Any, right: Any, tolerance: float = 1e-12) -> bool:
    if left is None or right is None:
        return left is right
    return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)


def pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def number(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    raw_path = output_dir / "raw_trials.jsonl"
    manifest_path = output_dir / "run_manifest.json"
    status_path = output_dir / "run_status.json"
    table_path = output_dir / "results/table3_transition_full.json"
    prompt_plan_path = output_dir / "prompt_plan_snapshot.json"
    required = (raw_path, manifest_path, status_path, table_path, prompt_plan_path)
    errors = [f"missing required file: {path}" for path in required if not path.is_file()]
    if errors:
        raise SystemExit("\n".join(errors))

    rows = read_jsonl(raw_path)
    manifest = read_json(manifest_path)
    status = read_json(status_path)
    table = read_json(table_path)
    prompt_plan = read_json(prompt_plan_path)

    if len(rows) != EXPECTED_RECORDS:
        errors.append(f"raw record count: {len(rows)} != {EXPECTED_RECORDS}")
    trial_keys = [str(row.get("trial_key")) for row in rows]
    if len(set(trial_keys)) != EXPECTED_RECORDS:
        errors.append(f"unique trial keys: {len(set(trial_keys))} != {EXPECTED_RECORDS}")

    counts = Counter((row.get("method"), int(row.get("sequence_length", 0))) for row in rows)
    expected_counts = {
        (method, length): EXPECTED_PER_METHOD_LENGTH
        for method in METHODS
        for length in LENGTHS
    }
    if dict(counts) != expected_counts:
        errors.append(f"method/length distribution mismatch: {dict(counts)}")

    task_methods: dict[str, set[str]] = defaultdict(set)
    task_lengths: dict[str, int] = {}
    task_assets: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for row in rows:
        task_id = str(row["task_id"])
        task_methods[task_id].add(str(row["method"]))
        task_lengths[task_id] = int(row["sequence_length"])
        task_assets[task_id].add(tuple(row.get("frozen_asset_ids") or []))
    if len(task_methods) != EXPECTED_TASKS:
        errors.append(f"unique tasks: {len(task_methods)} != {EXPECTED_TASKS}")
    unpaired = sorted(task_id for task_id, methods in task_methods.items() if methods != set(METHODS))
    if unpaired:
        errors.append(f"tasks without all five paired methods: {unpaired[:10]}")
    task_length_counts = Counter(task_lengths.values())
    if task_length_counts != Counter({length: EXPECTED_PER_METHOD_LENGTH for length in LENGTHS}):
        errors.append(f"task length distribution mismatch: {dict(task_length_counts)}")
    mismatched_assets = sorted(task_id for task_id, assets in task_assets.items() if len(assets) != 1)
    if mismatched_assets:
        errors.append(f"assets differ across methods for tasks: {mismatched_assets[:10]}")

    contracts = {
        "protocol": {row.get("protocol") for row in rows},
        "device": {row.get("execution_device") for row in rows},
        "fall_frames": {row.get("persistent_fall_frames") for row in rows},
        "tracker_aware": {row.get("tracker_aware") for row in rows},
        "recovery_executable": {row.get("recovery_executable") for row in rows},
    }
    expected_contracts = {
        "protocol": {"transition_only"},
        "device": {"cpu"},
        "fall_frames": {5},
        "tracker_aware": {False},
        "recovery_executable": {False},
    }
    for key, expected in expected_contracts.items():
        if contracts[key] != expected:
            errors.append(f"{key} contract mismatch: {contracts[key]} != {expected}")

    non_gmt = [
        row["trial_key"]
        for row in rows
        if any(tracker != "gmt_g1" for tracker in row.get("actual_tracker_path") or [])
        or any(tracker != "gmt_g1" for tracker in row.get("selected_tracker_ids") or [])
    ]
    if non_gmt:
        errors.append(f"non-GMT execution detected: {non_gmt[:10]}")
    if any(int(row.get("actual_switch_count", 0) or 0) != 0 for row in rows):
        errors.append("tracker switches detected in the frozen single-GMT comparison")

    categories = Counter(row.get("failure_category") for row in rows)
    for forbidden in ("resource_failure", "runtime_failure", "scope_exclusion"):
        if categories.get(forbidden, 0):
            errors.append(f"unexpected {forbidden}: {categories[forbidden]}")
    if any(int(row.get("live_planner_calls", -1)) != 0 for row in rows):
        errors.append("live planner calls are not zero")
    if any(int(row.get("test_time_gradient_updates", -1)) != 0 for row in rows):
        errors.append("test-time gradient updates are not zero")
    if any(int(row.get("planner_calls", -1)) != 1 for row in rows):
        errors.append("per-row frozen planner call count is not one")

    total_boundaries = sum(len(row.get("boundaries") or []) for row in rows)
    if total_boundaries != EXPECTED_BOUNDARIES:
        errors.append(f"requested boundaries: {total_boundaries} != {EXPECTED_BOUNDARIES}")

    trace_count = 0
    physical_failures_without_trace: list[str] = []
    trace_paths: set[str] = set()
    for row in rows:
        trace = row.get("trace_path")
        digest = row.get("trace_sha256")
        if not trace and not digest:
            # A tracker can report a persistent fall before producing any
            # executable segment trace. Preserve these episodes in every SR
            # denominator, but do not invent a trace artifact for them.
            legitimate_early_fall = bool(
                row.get("sequence_success") is False
                and row.get("failure_category") == "physical_failure"
                and row.get("fall") is True
                and not any(
                    boundary.get("attempted")
                    for boundary in row.get("boundaries") or []
                )
            )
            if legitimate_early_fall:
                physical_failures_without_trace.append(str(row["trial_key"]))
            else:
                errors.append(f"missing trace metadata: {row['trial_key']}")
            continue
        if not trace or not digest:
            errors.append(f"incomplete trace metadata: {row['trial_key']}")
            continue
        trace_path = Path(trace)
        if not trace_path.is_absolute():
            trace_path = ROOT / trace_path
        if not trace_path.is_file():
            errors.append(f"missing trace file: {trace_path}")
            continue
        actual_digest = sha256(trace_path)
        if actual_digest != digest:
            errors.append(f"trace hash mismatch: {row['trial_key']}")
        trace_count += 1
        trace_paths.add(str(trace_path.resolve()))
    expected_trace_count = EXPECTED_RECORDS - len(physical_failures_without_trace)
    if len(trace_paths) != expected_trace_count:
        errors.append(
            f"unique trace paths: {len(trace_paths)} != {expected_trace_count} "
            "after documented early physical failures"
        )

    if manifest.get("status") != "complete" or int(manifest.get("episodes", 0)) != EXPECTED_RECORDS:
        errors.append("run manifest is not complete at 2000 episodes")
    if status.get("status") != "complete" or int(status.get("completed", 0)) != EXPECTED_RECORDS:
        errors.append("run status is not complete at 2000 episodes")
    if manifest.get("methods") != list(METHODS):
        errors.append(f"manifest methods mismatch: {manifest.get('methods')}")
    if manifest.get("protocol") != "transition_only":
        errors.append(f"manifest protocol mismatch: {manifest.get('protocol')}")
    if manifest.get("device") != "cpu":
        errors.append(f"manifest device mismatch: {manifest.get('device')}")
    if not manifest.get("identical_assets_across_methods"):
        errors.append("manifest does not certify identical assets across methods")
    if manifest.get("gold_action_ids_read_by_method") is not False:
        errors.append("manifest gold-action isolation flag is not false")
    if prompt_plan.get("gold_action_ids_read_by_planner") is not False:
        errors.append("prompt planner gold-action isolation flag is not false")
    if len(prompt_plan.get("plans") or []) != EXPECTED_TASKS:
        errors.append("prompt plan snapshot does not contain 400 tasks")

    input_hash_failures = []
    for relative, expected_digest in dict(manifest.get("input_hashes") or {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected_digest:
            input_hash_failures.append(relative)
    if input_hash_failures:
        errors.append(f"input hash failures: {input_hash_failures}")

    table_by_method = {row["Method"]: row for row in table}
    if set(table_by_method) != set(LABELS.values()):
        errors.append(f"aggregate table methods mismatch: {sorted(table_by_method)}")

    summaries: list[dict[str, Any]] = []
    metric_fields = {
        "Switch SR": "Switch SR",
        "Continue SR": "Continue SR",
        "Fall Rate": "Fall Rate",
        "Delta q (rad)": "Delta q (rad)",
        "Delta qdot (rad/s)": "Delta qdot (rad/s)",
        "Root Position Jump (m)": "Root Position Jump (m)",
        "Root Velocity Jump (m/s)": "Root Velocity Jump (m/s)",
        "Contact Change Rate": "Contact Change Rate",
        "Mean Jerk (rad/s^3)": "Mean Jerk (rad/s^3)",
        "Foot Slip (m/s)": "Foot Slip (m/s)",
    }
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        by_length: dict[int, dict[str, Any]] = {}
        for length in LENGTHS:
            selected = [row for row in method_rows if int(row["sequence_length"]) == length]
            successes = sum(episode_success(row) for row in selected)
            rate = successes / len(selected)
            by_length[length] = {"successes": successes, "trials": len(selected), "sr": rate}
            aggregate_rate = table_by_method[LABELS[method]].get(f"{length}-Action SR")
            if not close(rate, aggregate_rate):
                errors.append(
                    f"{method} {length}-action SR mismatch: recomputed={rate}, table={aggregate_rate}"
                )
        all_boundaries = [boundary for row in method_rows for boundary in row.get("boundaries") or []]
        attempted = [boundary for boundary in all_boundaries if boundary.get("attempted")]
        recomputed = {
            "Switch SR": sum(bool(boundary.get("switch_success")) for boundary in all_boundaries) / len(all_boundaries),
            "Continue SR": sum(bool(boundary.get("target_sustain_success")) for boundary in all_boundaries) / len(all_boundaries),
            "Fall Rate": sum(bool(row.get("fall")) for row in method_rows) / len(method_rows),
            "Delta q (rad)": sum(float(boundary["delta_q_rad"]) for boundary in attempted) / len(attempted),
            "Delta qdot (rad/s)": sum(float(boundary["delta_qdot_rad_s"]) for boundary in attempted) / len(attempted),
            "Root Position Jump (m)": sum(float(boundary["root_position_jump_m"]) for boundary in attempted) / len(attempted),
            "Root Velocity Jump (m/s)": sum(float(boundary["root_velocity_jump_m_s"]) for boundary in attempted) / len(attempted),
            "Contact Change Rate": sum(float(boundary["contact_state_change_rate"]) for boundary in attempted) / len(attempted),
            "Mean Jerk (rad/s^3)": sum(float(boundary["mean_jerk_rad_s3"]) for boundary in attempted) / len(attempted),
            "Foot Slip (m/s)": sum(float(boundary["foot_slip_m_s"]) for boundary in attempted) / len(attempted),
        }
        for local_field, table_field in metric_fields.items():
            if not close(recomputed[local_field], table_by_method[LABELS[method]].get(table_field)):
                errors.append(
                    f"{method} {local_field} mismatch: recomputed={recomputed[local_field]}, "
                    f"table={table_by_method[LABELS[method]].get(table_field)}"
                )
        summaries.append(
            {
                "method": method,
                "label": LABELS[method],
                "by_length": by_length,
                "overall_successes": sum(episode_success(row) for row in method_rows),
                "overall_trials": len(method_rows),
                "overall_sr": sum(episode_success(row) for row in method_rows) / len(method_rows),
                "attempted_boundaries": len(attempted),
                **recomputed,
            }
        )

    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    validation = {
        "schema_version": 1,
        "status": "passed" if not errors else "failed",
        "output_dir": str(output_dir.relative_to(ROOT)),
        "records": len(rows),
        "unique_trial_keys": len(set(trial_keys)),
        "unique_tasks": len(task_methods),
        "requested_boundaries": total_boundaries,
        "trace_files_validated": trace_count,
        "physical_failures_without_trace": physical_failures_without_trace,
        "raw_sha256": sha256(raw_path),
        "failure_categories": {str(key): value for key, value in categories.items()},
        "contracts": {key: sorted(value, key=str) for key, value in contracts.items()},
        "summaries": summaries,
        "errors": errors,
    }
    validation_path = results_dir / "full400_five_method_validation.json"
    validation_path.write_text(
        json.dumps(validation, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    header = (
        "| 方法 | 2动作 | 3动作 | 5动作 | 8动作 | 总体 | Switch SR | Continue SR | "
        "跌倒率 | Δq(rad) | Δqdot(rad/s) | Root位置(m) | Root速度(m/s) | 接触变化 | "
        "Jerk(rad/s³) | 足滑(m/s) |"
    )
    separator = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [
        "# GMT 五种衔接方式完整 400×5 测试",
        "",
        f"验收状态：`{validation['status']}`；共 {len(rows)} 条，四种动作长度各100条/方法。",
        "",
        header,
        separator,
    ]
    for summary in summaries:
        cells = []
        for length in LENGTHS:
            item = summary["by_length"][length]
            cells.append(f"{item['successes']}/{item['trials']} ({pct(item['sr'])})")
        lines.append(
            "| {label} | {lengths} | {overall_successes}/{overall_trials} ({overall_sr}) | "
            "{switch} | {cont} | {fall} | {dq} | {dqdot} | {rpos} | {rvel} | {contact} | "
            "{jerk} | {slip} |".format(
                label=summary["label"],
                lengths=" | ".join(cells),
                overall_successes=summary["overall_successes"],
                overall_trials=summary["overall_trials"],
                overall_sr=pct(summary["overall_sr"]),
                switch=pct(summary["Switch SR"]),
                cont=pct(summary["Continue SR"]),
                fall=pct(summary["Fall Rate"]),
                dq=number(summary["Delta q (rad)"], 5),
                dqdot=number(summary["Delta qdot (rad/s)"], 5),
                rpos=number(summary["Root Position Jump (m)"], 5),
                rvel=number(summary["Root Velocity Jump (m/s)"], 5),
                contact=number(summary["Contact Change Rate"], 5),
                jerk=number(summary["Mean Jerk (rad/s^3)"], 3),
                slip=number(summary["Foot Slip (m/s)"], 5),
            )
        )
    lines.extend(
        [
            "",
            "协议：`transition_only`、单 `gmt_g1`、CPU、连续5帧跌倒判定、关闭恢复；所有方法使用相同冻结动作资产，仅衔接路由不同。",
            "",
            f"轨迹完整性：验证 {trace_count} 个轨迹哈希；另有 {len(physical_failures_without_trace)} 条在首个可执行衔接前即持续跌倒的物理失败，因此没有生成轨迹，仍保留在成功率与跌倒率分母中。",
            "",
            f"原始记录 SHA256：`{validation['raw_sha256']}`。",
        ]
    )
    result_path = results_dir / "full400_five_method_results_zh.md"
    result_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": validation["status"],
        "records": len(rows),
        "validation": str(validation_path),
        "result_table": str(result_path),
        "errors": errors,
    }, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
