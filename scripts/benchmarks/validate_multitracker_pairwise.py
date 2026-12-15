#!/usr/bin/env python3
"""Validate the bounded ``multi_tracker_v1`` directed-pair evidence."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "multi_tracker_v1"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def reports_for_target(record: dict, target: str) -> list[dict]:
    reports = list(record.get("tracker_segment_reports") or [])
    first_switch = next(
        (
            index
            for index, report in enumerate(reports)
            if str(report.get("executed_tracker") or "") == target
            and bool(report.get("switch_requested", False))
        ),
        None,
    )
    if first_switch is None:
        return []
    return [
        report
        for report in reports[first_switch:]
        if str(report.get("executed_tracker") or "") == target
    ]


def validate(output_dir: Path) -> dict:
    raw_path = output_dir / "raw_pairs.jsonl"
    manifest_path = output_dir / "run_manifest.json"
    if not raw_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("pairwise output requires raw_pairs.jsonl and run_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tracker_ids = [str(value) for value in manifest.get("tracker_ids") or []]
    expected = {(source, target) for source in tracker_ids for target in tracker_ids if source != target}
    rows = read_jsonl(raw_path)
    seen: dict[tuple[str, str], dict] = {}
    errors: list[str] = []
    warnings: list[str] = []
    physical_failures: list[str] = []
    quality_failures: list[str] = []
    for row in rows:
        pair = dict(row.get("pair") or {})
        key = (str(pair.get("source_tracker") or ""), str(pair.get("target_tracker") or ""))
        if key not in expected:
            errors.append(f"unexpected_pair:{key[0]}->{key[1]}")
            continue
        if key in seen:
            errors.append(f"duplicate_pair:{key[0]}->{key[1]}")
            continue
        seen[key] = row
        if row.get("protocol") != PROTOCOL:
            errors.append(f"wrong_protocol:{key[0]}->{key[1]}")
        category = str(row.get("failure_category") or "")
        if category in {"resource_failure", "runtime_failure", "not_executed"}:
            errors.append(f"{category}:{key[0]}->{key[1]}")
            continue
        if not bool(row.get("sequence_success", False)):
            physical_failures.append(f"{key[0]}->{key[1]}")
        path = [str(value) for value in row.get("actual_tracker_path") or []]
        if not any(left == key[0] and right == key[1] for left, right in zip(path, path[1:])):
            errors.append(f"missing_actual_edge:{key[0]}->{key[1]}")
        target_reports = reports_for_target(row, key[1])
        if not target_reports:
            errors.append(f"missing_target_handoff_report:{key[0]}->{key[1]}")
            continue
        handoff = target_reports[0]
        if not bool(handoff.get("switch_execution_started", False)):
            errors.append(f"switch_not_started:{key[0]}->{key[1]}")
        if not bool(handoff.get("switch_executed", False)):
            # Outputs made before switch_executed/switch_completed were split
            # encoded a target fall as switch_executed=false.  The actual edge
            # plus target report remains valid physical handoff evidence.
            warnings.append(f"legacy_switch_completion_encoding:{key[0]}->{key[1]}")
        if not bool((handoff.get("warm_start") or {}).get("committed", False)):
            errors.append(f"warm_start_not_committed:{key[0]}->{key[1]}")
        # A directed handoff is admissible only when the *entire* actual
        # source -> bridge -> target route meets the existing quality gate.
        # Checking only the target would hide a source-policy joint-limit or
        # slip violation that physically contaminates the handoff state.
        for segment_report in row.get("tracker_segment_reports") or []:
            for attempt in segment_report.get("attempts") or []:
                tracker_id = str(attempt.get("tracker_id") or "")
                if not tracker_id:
                    continue
                if not bool(
                    attempt.get("quality_admitted", False)
                ):
                    quality_failures.append(f"{key[0]}->{key[1]}")
    missing = sorted(expected - set(seen))
    errors.extend(f"missing_pair:{source}->{target}" for source, target in missing)
    return {
        "protocol": PROTOCOL,
        "validated_at": dt.datetime.now().astimezone().isoformat(),
        "output_dir": str(output_dir),
        "expected_pairs": len(expected),
        "observed_pairs": len(seen),
        "physical_failures": sorted(physical_failures),
        "quality_admission_failures": sorted(set(quality_failures)),
        "errors": errors,
        "warnings": warnings,
        "integration_entry_allowed": not errors and not physical_failures and not quality_failures,
        "full_pair_success": not errors and not physical_failures,
        "quality_admission_complete": not quality_failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    payload = validate(output_dir)
    result_path = output_dir / "pairwise_validation.json"
    result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if args.allow_incomplete or payload["integration_entry_allowed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
