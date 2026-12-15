#!/usr/bin/env python3
"""Build an audited incremental Table 3 result from deterministic reruns.

Only explicitly rerun task records are replaced.  The prompt-derived route must
match the preserved base record, which makes this suitable for asset/runtime
contract changes whose affected action exposure set is known in advance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--replacement", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--expected-task-id",
        action="append",
        help="Require the replacement set to contain exactly these task IDs.",
    )
    parser.add_argument(
        "--allow-metric-only",
        action="store_true",
        help=(
            "Permit a zero-regression replacement set with no net success "
            "gain. This is for continuity-only runtime-contract audits."
        ),
    )
    args = parser.parse_args()
    expected_task_ids = set(args.expected_task_id or [])

    base_rows = load_jsonl(args.base)
    if not base_rows:
        raise ValueError("base JSONL is empty")
    def record_key(row: dict[str, Any]) -> str:
        return f"{row.get('method')}|{row['task_id']}"

    base_by_key = {record_key(row): row for row in base_rows}
    if len(base_by_key) != len(base_rows):
        raise ValueError("base JSONL contains duplicate method/task_id values")

    replacements: dict[str, dict[str, Any]] = {}
    replacement_sources: dict[str, str] = {}
    ignored_replacement_rows: list[dict[str, str]] = []
    for path in args.replacement:
        for row in load_jsonl(path):
            task_id = str(row["task_id"])
            if expected_task_ids and task_id not in expected_task_ids:
                ignored_replacement_rows.append(
                    {"method": str(row.get("method") or ""), "task_id": task_id, "source": str(path)}
                )
                continue
            key = record_key(row)
            if key in replacements:
                raise ValueError(f"duplicate replacement record: {key}")
            if key not in base_by_key:
                raise ValueError(f"replacement record is absent from base: {key}")
            old_route = list(base_by_key[key].get("action_ids") or [])
            new_route = list(row.get("predicted_action_ids") or row.get("action_ids") or [])
            if old_route != new_route:
                raise ValueError(f"prompt-derived route changed for {key}")
            replacements[key] = row
            replacement_sources[key] = str(path)

    merged = [replacements.get(record_key(row), row) for row in base_rows]
    replacement_task_ids = {
        str(row["task_id"]) for row in replacements.values()
    }
    expected_task_ids = expected_task_ids or replacement_task_ids
    recoveries = sorted(
        key
        for key, row in replacements.items()
        if not bool(base_by_key[key].get("sequence_success"))
        and bool(row.get("sequence_success"))
    )
    regressions = sorted(
        key
        for key, row in replacements.items()
        if bool(base_by_key[key].get("sequence_success"))
        and not bool(row.get("sequence_success"))
    )
    resource_failures = sorted(
        key
        for key, row in replacements.items()
        if row.get("failure_category") == "resource_failure"
    )
    runtime_failures = sorted(
        key
        for key, row in replacements.items()
        if row.get("failure_category") == "runtime_failure"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "raw_trials.jsonl"
    raw_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in merged),
        encoding="utf-8",
    )
    audit = {
        "base": str(args.base),
        "base_sha256": sha256(args.base),
        "output": str(raw_path),
        "output_sha256": sha256(raw_path),
        "records": len(merged),
        "unique_record_keys": len({record_key(row) for row in merged}),
        "unique_task_ids": len({str(row["task_id"]) for row in merged}),
        "replacement_count": len(replacements),
        "expected_task_ids": sorted(expected_task_ids),
        "replacement_task_ids": sorted(replacement_task_ids),
        "ignored_replacement_rows": ignored_replacement_rows,
        "recoveries": recoveries,
        "regressions": regressions,
        "resource_failures": resource_failures,
        "runtime_failures": runtime_failures,
        "gates": {
            "expected_replacement_set_complete": replacement_task_ids
            == expected_task_ids,
            "zero_success_regressions": not regressions,
            "zero_resource_failures": not resource_failures,
            "zero_runtime_failures": not runtime_failures,
            "net_success_improvement": (
                len(recoveries) > len(regressions)
                or (
                    args.allow_metric_only
                    and not regressions
                    and all(
                        bool(row.get("sequence_success"))
                        == bool(base_by_key[key].get("sequence_success"))
                        for key, row in replacements.items()
                    )
                )
            ),
        },
        "replacements": [
            {
                "record_key": key,
                "method": replacements[key].get("method"),
                "task_id": replacements[key]["task_id"],
                "source": replacement_sources[key],
                "old_success": bool(base_by_key[key].get("sequence_success")),
                "new_success": bool(replacements[key].get("sequence_success")),
                "old_fall": bool(base_by_key[key].get("fall")),
                "new_fall": bool(replacements[key].get("fall")),
                "route_unchanged": True,
            }
            for key in sorted(replacements)
        ],
    }
    audit_path = args.output_dir / "incremental_merge_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    failed_gates = [name for name, passed in audit["gates"].items() if not passed]
    if failed_gates:
        raise SystemExit("incremental merge gates failed: " + ", ".join(failed_gates))
    print(json.dumps({"output": str(raw_path), "audit": str(audit_path)}))


if __name__ == "__main__":
    main()
