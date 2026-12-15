#!/usr/bin/env python3
"""Validate and tabulate the user-authorized accelerated CUDA ablation."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "experiments/transition/config/fair_transition_tasks_130.json"
PROTOCOL = "final_93p8_scoring_validation_ablation_v1"
SEED = 20260726
VARIANTS = (
    "full_choreo",
    "wo_continuity",
    "wo_compatibility",
    "wo_bridge_validation",
)
SWITCHES = {
    "full_choreo": {
        "motion_continuity_score": True,
        "controller_compatibility_score": True,
        "bridge_validation": True,
    },
    "wo_continuity": {
        "motion_continuity_score": False,
        "controller_compatibility_score": True,
        "bridge_validation": True,
    },
    "wo_compatibility": {
        "motion_continuity_score": True,
        "controller_compatibility_score": False,
        "bridge_validation": True,
    },
    "wo_bridge_validation": {
        "motion_continuity_score": True,
        "controller_compatibility_score": True,
        "bridge_validation": False,
    },
}
PAPER_FULL = {
    "2-Action SR": 1.0,
    "3-Action SR": 1.0,
    "5-Action SR": 0.917,
    "8-Action SR": 0.938,
    "Switch SR": 0.967,
    "Fall Rate": 0.046,
    "Delta q (rad)": 0.0170,
}


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sequence_success(row: dict[str, Any]) -> bool:
    actions = list(row.get("action_successes") or [])
    boundaries = list(row.get("boundaries") or [])
    length = int(row["sequence_length"])
    return (
        len(actions) == length
        and all(actions)
        and len(boundaries) == max(0, length - 1)
        and all(
            boundary.get("attempted")
            and boundary.get("target_correct")
            and boundary.get("transition_success")
            for boundary in boundaries
        )
    )


def pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def capture_current_provenance(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    commands = {
        "git_head": ["git", "rev-parse", "HEAD"],
        "git_status_short": ["git", "status", "--short"],
        "git_diff": ["git", "diff", "--binary"],
        "git_diff_cached": ["git", "diff", "--cached", "--binary"],
    }
    for name, command in commands.items():
        completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
        (destination / f"{name}.stdout.txt").write_text(completed.stdout, encoding="utf-8")
        (destination / f"{name}.stderr.txt").write_text(completed.stderr, encoding="utf-8")
    write_json(destination / "environment.json", {
        "cwd": str(ROOT),
        "python": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "validation_command": [sys.executable, *sys.argv],
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    merged = run_root / "full_parallel/merged"
    capture_current_provenance(run_root / "full_parallel/provenance")
    task_ids = list(json.loads(MANIFEST.read_text(encoding="utf-8"))["task_ids"])
    task_set = set(task_ids)
    errors: list[str] = []
    checks: dict[str, Any] = {}
    tables: dict[str, dict[str, Any]] = {}
    rows_by_variant: dict[str, dict[str, dict[str, Any]]] = {}
    all_failures: list[dict[str, Any]] = []

    for variant in VARIANTS:
        variant_root = merged / variant
        raw_path = variant_root / "raw_trials.jsonl"
        rows = [
            json.loads(line)
            for line in raw_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        summary = json.loads((variant_root / "summary.json").read_text(encoding="utf-8"))
        table = summary["table"]
        tables[variant] = table
        trial_keys = [str(row.get("trial_key")) for row in rows]
        observed_tasks = [str(row.get("task_id")) for row in rows]
        rows_by_variant[variant] = {str(row["task_id"]): row for row in rows}
        counts = Counter(int(row["sequence_length"]) for row in rows)
        expected_counts = {2: 20, 3: 26, 5: 36, 8: 48}

        def require(condition: bool, message: str) -> None:
            if not condition:
                errors.append(f"{variant}: {message}")

        require(len(rows) == 130, f"row count {len(rows)} != 130")
        require(len(set(trial_keys)) == 130, "trial keys are not unique")
        require(len(set(observed_tasks)) == 130, "task IDs are not unique")
        require(set(observed_tasks) == task_set, "task coverage differs from frozen manifest")
        require(dict(counts) == expected_counts, f"length counts {dict(counts)}")
        require({row.get("seed") for row in rows} == {SEED}, "seed mismatch")
        require({row.get("protocol") for row in rows} == {PROTOCOL}, "protocol mismatch")
        require(
            {row.get("persistent_fall_frames") for row in rows} == {25},
            "persistent-fall window mismatch",
        )
        require(
            {row.get("recovery_executable") for row in rows} == {False},
            "recovery setting mismatch",
        )
        require(
            {row.get("test_time_gradient_updates") for row in rows} == {0},
            "test-time update mismatch",
        )
        require({row.get("live_planner_calls") for row in rows} == {0}, "live planning detected")
        require(
            {row.get("ablation_variant") for row in rows} == {variant},
            "variant label mismatch",
        )
        require(
            {row.get("ablation_config") for row in rows}
            == {f"experiments/main_table/config/transition_scoring_validation_ablation/{variant}.yaml"},
            "ablation config mismatch",
        )
        require(
            all(row.get("ablation_component_switches") == SWITCHES[variant] for row in rows),
            "component switches mismatch",
        )
        require(
            {row.get("experimental_cuda_ablation") for row in rows} == {True},
            "CUDA authorization flag mismatch",
        )
        require(
            all(
                tracker_id == "gmt_g1"
                for row in rows
                for tracker_id in (row.get("selected_tracker_ids") or [])
            ),
            "non-GMT tracker execution detected",
        )
        require(
            all(int(row.get("total_switches", -1)) == int(row["sequence_length"]) - 1 for row in rows),
            "per-task total switch count mismatch",
        )
        require(
            all(
                int(row.get("successful_switches", -1))
                == sum(bool(boundary.get("switch_success")) for boundary in row.get("boundaries") or [])
                for row in rows
            ),
            "per-task successful switch count mismatch",
        )
        require(
            all(bool(row.get("sequence_success")) == sequence_success(row) for row in rows),
            "stored sequence success disagrees with evaluator predicate",
        )
        successful_switches = sum(int(row["successful_switches"]) for row in rows)
        total_switches = sum(int(row["total_switches"]) for row in rows)
        require(total_switches == 552, f"switch denominator {total_switches} != 552")
        require(
            math.isclose(float(table["Switch SR"]), successful_switches / total_switches,
                         rel_tol=0.0, abs_tol=1e-15),
            "Switch SR does not retain all 552 switches in the denominator",
        )
        trace_errors = 0
        records_without_trace = 0
        for row in rows:
            if not row.get("trace_path"):
                records_without_trace += 1
                if row.get("trace_sha256") is not None or row.get("failure_category") != "physical_failure":
                    trace_errors += 1
                continue
            trace_path = Path(str(row["trace_path"]))
            if not trace_path.is_file() or sha256(trace_path) != row.get("trace_sha256"):
                trace_errors += 1
        require(trace_errors == 0, f"{trace_errors} missing or hash-mismatched traces")

        failures = [row for row in rows if not sequence_success(row)]
        require(all(row.get("failure_category") == "physical_failure" for row in failures),
                "non-physical sequence failure present")
        require(all(row.get("failure_message") == "fell" for row in failures),
                "unexpected failure reason present")
        for row in failures:
            all_failures.append({
                "variant": variant,
                "task_id": row["task_id"],
                "sequence_length": row["sequence_length"],
                "successful_switches": row["successful_switches"],
                "total_switches": row["total_switches"],
                "fall": row["fall"],
                "failure_category": row["failure_category"],
                "failure_reason": row["failure_message"],
                "seed": row["seed"],
                "config": row["ablation_config"],
            })
        checks[variant] = {
            "episodes": len(rows),
            "sequence_length_counts": dict(sorted(counts.items())),
            "unique_trial_keys": len(set(trial_keys)),
            "unique_task_ids": len(set(observed_tasks)),
            "successful_switches": successful_switches,
            "total_switches": total_switches,
            "failure_count": len(failures),
            "resource_failures": sum(row.get("failure_category") == "resource_failure" for row in rows),
            "runtime_failures": sum(row.get("failure_category") == "runtime_failure" for row in rows),
            "records_without_trace": records_without_trace,
            "trace_hash_errors": trace_errors,
            "execution_scopes": sorted({str(row.get("execution_scope")) for row in rows}),
            "recorded_logical_devices": sorted({str(row.get("execution_device")) for row in rows}),
            "initial_state_sha256": sorted({str(row.get("initial_state_sha256")) for row in rows}),
        }

    for task_id in task_ids:
        reference = rows_by_variant["full_choreo"][task_id]
        for variant in VARIANTS[1:]:
            candidate = rows_by_variant[variant][task_id]
            for field in (
                "prompt",
                "predicted_action_ids",
                "evaluator_gold_action_ids",
                "frozen_asset_ids",
                "initial_state_sha256",
            ):
                if candidate.get(field) != reference.get(field):
                    errors.append(f"{variant}: {task_id} cross-arm {field} mismatch")

    checkpoint = ROOT / "assets/trackers/gmt_g1/pretrained.pt"
    checkpoint_sha256 = sha256(checkpoint)
    expected_checkpoint_sha256 = "bf965da77571a5bb0dbb291b349b387a258c1b34cb86173cc7502f9ec2015755"
    if checkpoint_sha256 != expected_checkpoint_sha256:
        errors.append("frozen GMT checkpoint SHA256 mismatch")

    paper_comparison = {
        key: {
            "paper": expected,
            "measured": float(tables["full_choreo"][key]),
            "difference": float(tables["full_choreo"][key]) - expected,
        }
        for key, expected in PAPER_FULL.items()
    }
    status = "passed_with_user_authorized_execution_deviation" if not errors else "failed"
    validation = {
        "status": status,
        "errors": errors,
        "checks": checks,
        "cross_arm_task_prompt_asset_initial_state_parity": not any(
            "cross-arm" in error for error in errors
        ),
        "gmt_checkpoint_sha256": checkpoint_sha256,
        "paper_full_comparison": paper_comparison,
        "execution_deviations": [
            "CUDA replaced the canonical CPU device at explicit user request.",
            "The first 393 records were four-way variant-parallel; the remaining 127 records were sixteen-way task-parallel.",
            "Task-filtered remainder rows truthfully record preflight scope; prefix rows record full_manifest scope.",
            "Wall-clock timing is not protocol-comparable. Metrics and failures remain usable as an accelerated experimental run.",
        ],
        "metric_anomalies": [
            "The active final_93p8_v1 Switch SR has no latency threshold; switch latency is recorded only. A legacy 2-second setting is not active.",
            "The requested paper Full numbers do not exactly match this fresh accelerated run; measured values are preserved without adjustment.",
        ],
    }
    write_json(merged / "validation.json", validation)
    write_json(merged / "all_failures.json", all_failures)
    write_json(merged / "paper_full_comparison.json", paper_comparison)

    columns = ["Variant", "5-Action SR", "8-Action SR", "Switch SR", "Fall Rate", "Delta q (rad)"]
    labels = {
        "full_choreo": "Full CHOREO",
        "wo_continuity": "w/o Continuity",
        "wo_compatibility": "w/o Compatibility",
        "wo_bridge_validation": "w/o Bridge Validation",
    }
    with (merged / "ablation_table.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for variant in VARIANTS:
            row = tables[variant]
            writer.writerow([
                labels[variant], row["5-Action SR"], row["8-Action SR"],
                row["Switch SR"], row["Fall Rate"], row["Delta q (rad)"],
            ])
    markdown = [
        "| Variant | 5-Action SR | 8-Action SR | Switch SR | Fall Rate | Delta q (rad) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in VARIANTS:
        row = tables[variant]
        markdown.append(
            f"| {labels[variant]} | {pct(row['5-Action SR'])} | {pct(row['8-Action SR'])} | "
            f"{pct(row['Switch SR'])} | {pct(row['Fall Rate'])} | {row['Delta q (rad)']:.4f} |"
        )
    (merged / "ablation_table.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps(validation, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
