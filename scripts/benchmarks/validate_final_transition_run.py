#!/usr/bin/env python3
"""Validate and render the canonical final CHOREO transition run."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
FINAL_PROTOCOL = "final_93p8_v1"
EXPECTED_BY_LENGTH = {2: 20, 3: 26, 5: 36, 8: 48}
MIN_OVERALL_SR = 0.938
MIN_EIGHT_ACTION_SR = 45 / 48


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def episode_success(row: dict[str, Any]) -> bool:
    actions = list(row.get("action_successes") or [])
    boundaries = list(row.get("boundaries") or [])
    return (
        len(actions) == int(row["sequence_length"])
        and all(actions)
        and len(boundaries) == max(0, int(row["sequence_length"]) - 1)
        and all(
            boundary.get("attempted")
            and boundary.get("target_correct")
            and boundary.get("transition_success")
            for boundary in boundaries
        )
    )


def percentage(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def validate(output_dir: Path) -> dict[str, Any]:
    integrity_errors: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            integrity_errors.append(message)

    raw_path = output_dir / "raw_trials.jsonl"
    status_path = output_dir / "run_status.json"
    manifest_path = output_dir / "run_manifest.json"
    table_path = output_dir / "results/table3_transition_full.json"
    for path in (raw_path, status_path, manifest_path, table_path):
        check(path.is_file(), f"missing required file: {path}")
    if integrity_errors:
        return {
            "status": "failed",
            "integrity_status": "failed",
            "performance_status": "not_evaluated",
            "errors": integrity_errors,
        }

    rows = load_jsonl(raw_path)
    status = load_json(status_path)
    manifest = load_json(manifest_path)
    table = load_json(table_path)
    choreo_table = next(
        (row for row in table if row.get("Method") == "CHOREO"), None
    )
    check(choreo_table is not None, "missing CHOREO aggregate row")

    check(status.get("status") == "complete", "run_status is not complete")
    check(status.get("completed") == 130, "run_status completed is not 130")
    check(status.get("expected") == 130, "run_status expected is not 130")
    check(len(rows) == 130, f"raw record count is {len(rows)}, expected 130")
    check(
        len({row.get("trial_key") for row in rows}) == 130,
        "trial keys are not 130 unique values",
    )
    check(
        Counter(int(row["sequence_length"]) for row in rows)
        == Counter(EXPECTED_BY_LENGTH),
        "sequence-length distribution differs from the frozen manifest",
    )
    check(set(row.get("method") for row in rows) == {"choreo"}, "non-CHOREO row found")
    check(manifest.get("methods") == ["choreo"], "manifest methods are not CHOREO-only")
    check(manifest.get("device") == "cpu", "canonical validation device is not CPU")
    check(manifest.get("protocol") == FINAL_PROTOCOL, "manifest protocol mismatch")
    check(manifest.get("tracker_aware") is False, "tracker-aware mode must be disabled")
    check(
        manifest.get("route_profiles_by_method") == {"choreo": FINAL_PROTOCOL},
        "route profile is not final_93p8_v1",
    )
    check(
        manifest.get("persistent_fall_frames_by_method") == {"choreo": 25},
        "persistent-fall contract is not 25 frames",
    )
    check(
        manifest.get("enabled_tracker_profiles") == ["gmt_g1"],
        "enabled tracker set is not exactly gmt_g1",
    )
    check(
        all(row.get("protocol") == FINAL_PROTOCOL for row in rows),
        "a raw row is missing the final protocol",
    )
    check(
        all(row.get("route_profile") == FINAL_PROTOCOL for row in rows),
        "a raw row is missing the final route profile",
    )
    check(
        all(row.get("persistent_fall_frames") == 25 for row in rows),
        "a raw row uses a non-25-frame fall rule",
    )
    check(
        all(row.get("recovery_executable") is False for row in rows),
        "a raw row enables executable recovery",
    )
    check(
        all(row.get("tracker_aware") is False for row in rows),
        "a raw row enables tracker-aware routing",
    )
    check(
        all(row.get("execution_device") == "cpu" for row in rows),
        "a raw row was not executed on CPU",
    )
    tracker_ids = {
        str(tracker_id)
        for row in rows
        for tracker_id in (
            list(row.get("selected_tracker_ids") or [])
            + list(row.get("actual_tracker_path") or [])
        )
    }
    check(tracker_ids == {"gmt_g1"}, f"executed tracker set is {sorted(tracker_ids)}")

    disallowed_failures = [
        row["task_id"]
        for row in rows
        if row.get("failure_category")
        in {"resource_failure", "runtime_failure", "scope_exclusion"}
    ]
    check(not disallowed_failures, f"non-physical failures: {disallowed_failures}")

    trace_errors: list[str] = []
    trace_omissions: list[str] = []
    validated_trace_count = 0
    for row in rows:
        relative = row.get("trace_path")
        expected = row.get("trace_sha256")
        if not relative and not expected:
            if (
                row.get("sequence_success") is False
                and row.get("failure_category") == "physical_failure"
            ):
                trace_omissions.append(str(row["task_id"]))
            else:
                trace_errors.append(f"{row['task_id']}: missing trace metadata")
            continue
        if not relative or not expected:
            trace_errors.append(f"{row['task_id']}: incomplete trace metadata")
            continue
        path = ROOT / str(relative)
        if not path.is_file():
            trace_errors.append(f"{row['task_id']}: missing trace file")
        elif sha256(path) != expected:
            trace_errors.append(f"{row['task_id']}: trace SHA256 mismatch")
        else:
            validated_trace_count += 1
    check(not trace_errors, f"trace validation failures: {trace_errors}")

    input_hash_errors: list[str] = []
    for relative, expected in dict(manifest.get("input_hashes") or {}).items():
        path = ROOT / relative
        if not path.is_file():
            input_hash_errors.append(f"missing: {relative}")
        elif sha256(path) != expected:
            input_hash_errors.append(f"changed: {relative}")
    check(not input_hash_errors, f"input hash failures: {input_hash_errors}")

    successes_by_length = {
        length: sum(
            episode_success(row)
            for row in rows
            if int(row["sequence_length"]) == length
        )
        for length in EXPECTED_BY_LENGTH
    }
    successes = sum(successes_by_length.values())
    overall_sr = successes / len(rows)
    eight_action_sr = successes_by_length[8] / EXPECTED_BY_LENGTH[8]
    failures = [row["task_id"] for row in rows if not episode_success(row)]
    expected_boundaries = sum(length - 1 for row in rows for length in [int(row["sequence_length"])])
    attempted_boundaries = [
        boundary
        for row in rows
        for boundary in row.get("boundaries") or []
        if boundary.get("attempted")
    ]
    switch_successes = sum(bool(item.get("switch_success")) for item in attempted_boundaries)
    continue_successes = sum(
        bool(item.get("target_sustain_success")) for item in attempted_boundaries
    )
    falls = sum(bool(row.get("fall")) for row in rows)

    if choreo_table is not None:
        check(choreo_table.get("Episodes") == 130, "aggregate Episodes is not 130")
        for length, count in EXPECTED_BY_LENGTH.items():
            expected_sr = successes_by_length[length] / count
            actual_sr = choreo_table.get(f"{length}-Action SR")
            check(
                actual_sr is not None and abs(float(actual_sr) - expected_sr) < 1e-12,
                f"aggregate {length}-Action SR mismatch",
            )
        check(
            choreo_table.get("Expected Boundaries") == expected_boundaries,
            "aggregate expected-boundary count mismatch",
        )

    performance_errors: list[str] = []
    if overall_sr < MIN_OVERALL_SR:
        performance_errors.append(
            f"overall SR {overall_sr:.6f} is below {MIN_OVERALL_SR:.6f}"
        )
    if eight_action_sr < MIN_EIGHT_ACTION_SR:
        performance_errors.append(
            f"8-action SR {eight_action_sr:.6f} is below {MIN_EIGHT_ACTION_SR:.6f}"
        )
    errors = integrity_errors + performance_errors
    integrity_status = "passed" if not integrity_errors else "failed"
    performance_status = "passed" if not performance_errors else "failed"
    result = {
        "status": "passed" if not errors else "failed",
        "integrity_status": integrity_status,
        "performance_status": performance_status,
        "errors": errors,
        "protocol": FINAL_PROTOCOL,
        "execution_device": manifest.get("device"),
        "tracker_scope": "single_gmt",
        "records": len(rows),
        "raw_sha256": sha256(raw_path),
        "successes": successes,
        "overall_sr": overall_sr,
        "by_length": {
            str(length): {
                "successes": successes_by_length[length],
                "trials": count,
                "sr": successes_by_length[length] / count,
            }
            for length, count in EXPECTED_BY_LENGTH.items()
        },
        "switch_successes": switch_successes,
        "expected_boundaries": expected_boundaries,
        "switch_sr": switch_successes / expected_boundaries,
        "continue_successes": continue_successes,
        "continue_sr": continue_successes / expected_boundaries,
        "falls": falls,
        "fall_rate": falls / len(rows),
        "performance_thresholds": {
            "minimum_overall_sr": MIN_OVERALL_SR,
            "minimum_eight_action_sr": MIN_EIGHT_ACTION_SR,
        },
        "validated_trace_count": validated_trace_count,
        "physical_failures_without_trace": trace_omissions,
        "failed_task_ids": failures,
        "continuous_metrics": {
            key: choreo_table.get(key) if choreo_table else None
            for key in (
                "Delta q (rad)",
                "Delta qdot (rad/s)",
                "Root Position Jump (m)",
                "Root Velocity Jump (m/s)",
                "Contact Change Rate",
                "Mean Jerk (rad/s^3)",
                "Foot Slip (m/s)",
            )
        },
        "paper_scope": (
            "Frozen 130-task development-set result for the single-GMT final "
            "CHOREO transition profile; not a multi-tracker or five-method fair result."
        ),
    }
    return result


def render_markdown(result: dict[str, Any]) -> str:
    by_length = result.get("by_length") or {}
    lines = [
        "# CHOREO 最终衔接测试结果",
        "",
        f"- 验收状态：`{result['status']}`",
        f"- 记录完整性：`{result.get('integrity_status')}`；性能门禁：`{result.get('performance_status')}`",
        "- 协议：`final_93p8_v1`，CPU，单一冻结 `gmt_g1`，关闭 executable recovery",
        "- 数据范围：冻结的 130 条开发集多动作任务；不是多 tracker 或五方法公平结果",
        "- 性能门禁：Overall SR >= 93.8%，8-Action SR >= 45/48（93.75%）",
        f"- 原始记录 SHA256：`{result.get('raw_sha256')}`",
        "",
        "| 指标 | 成功数/分母 | 结果 |",
        "|---|---:|---:|",
    ]
    for length in (2, 3, 5, 8):
        item = by_length.get(str(length), {})
        lines.append(
            f"| {length}-Action SR | {item.get('successes')}/{item.get('trials')} | "
            f"{percentage(float(item.get('sr', 0.0)))} |"
        )
    lines.extend([
        f"| Overall SR | {result.get('successes')}/{result.get('records')} | {percentage(float(result.get('overall_sr', 0.0)))} |",
        f"| Switch SR | {result.get('switch_successes')}/{result.get('expected_boundaries')} | {percentage(float(result.get('switch_sr', 0.0)))} |",
        f"| Continue SR | {result.get('continue_successes')}/{result.get('expected_boundaries')} | {percentage(float(result.get('continue_sr', 0.0)))} |",
        f"| Fall Rate | {result.get('falls')}/{result.get('records')} | {percentage(float(result.get('fall_rate', 0.0)))} |",
        "",
        "## 未完成任务",
        "",
    ])
    failures = list(result.get("failed_task_ids") or [])
    lines.extend([f"- `{task_id}`" for task_id in failures] or ["- 无"])
    if result.get("errors"):
        lines.extend(["", "## 验收错误", ""])
        lines.extend(f"- {error}" for error in result["errors"])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    result = validate(output_dir)
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "final_transition_validation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (results_dir / "final_transition_results_zh.md").write_text(
        render_markdown(result),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
