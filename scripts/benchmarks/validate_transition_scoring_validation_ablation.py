#!/usr/bin/env python3
"""Validate and aggregate the frozen 130-task scoring/validation ablation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "final_93p8_scoring_validation_ablation_v1"
SEED = 20260726
VARIANTS = {
    "full_choreo": {
        "label": "Full CHOREO",
        "motion_continuity_score": True,
        "controller_compatibility_score": True,
        "bridge_validation": True,
    },
    "wo_continuity": {
        "label": "w/o Continuity",
        "motion_continuity_score": False,
        "controller_compatibility_score": True,
        "bridge_validation": True,
    },
    "wo_compatibility": {
        "label": "w/o Compatibility",
        "motion_continuity_score": True,
        "controller_compatibility_score": False,
        "bridge_validation": True,
    },
    "wo_bridge_validation": {
        "label": "w/o Bridge Validation",
        "motion_continuity_score": True,
        "controller_compatibility_score": True,
        "bridge_validation": False,
    },
}
EXPECTED_FULL_COUNTS = {2: 20, 3: 26, 5: 36, 8: 48}
SMOKE_TASK_IDS = ("sequence_2_001_v0", "sequence_8_000_v0")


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
    length = int(row["sequence_length"])
    return bool(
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


def mean(values: list[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None]
    return sum(finite) / len(finite) if finite else None


def artifact_file(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def validate_variant(
    output_dir: Path,
    variant: str,
    phase: str,
    execution_mode: str,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    required = {
        "raw": output_dir / "raw_trials.jsonl",
        "manifest": output_dir / "run_manifest.json",
        "status": output_dir / "run_status.json",
        "plans": output_dir / "prompt_plan_snapshot.json",
        "assets": output_dir / "asset_manifest.json",
        "initial": output_dir / "initial_state.json",
    }
    for name, path in required.items():
        check(path.is_file(), f"{variant}: missing {name}: {path}")
    if errors:
        return {"variant": variant, "output_dir": str(output_dir)}, errors

    rows = load_jsonl(required["raw"])
    manifest = load_json(required["manifest"])
    status = load_json(required["status"])
    plans = load_json(required["plans"])
    assets = load_json(required["assets"])
    initial = load_json(required["initial"])
    expected_ids = (
        set(SMOKE_TASK_IDS)
        if phase == "smoke"
        else set(
            load_json(
                ROOT / "experiments/transition/config/fair_transition_tasks_130.json"
            )["task_ids"]
        )
    )
    expected_count = len(expected_ids)
    switches = {
        name: VARIANTS[variant][name]
        for name in (
            "motion_continuity_score",
            "controller_compatibility_score",
            "bridge_validation",
        )
    }

    check(status.get("status") == "complete", f"{variant}: run is not complete")
    check(status.get("completed") == expected_count, f"{variant}: completed count mismatch")
    check(status.get("expected") == expected_count, f"{variant}: expected count mismatch")
    check(len(rows) == expected_count, f"{variant}: raw row count is {len(rows)}")
    check(
        len({row.get("trial_key") for row in rows}) == expected_count,
        f"{variant}: trial keys are not unique",
    )
    check(
        {str(row.get("task_id")) for row in rows} == expected_ids,
        f"{variant}: task IDs differ from frozen {phase} selection",
    )
    if phase == "full":
        check(
            Counter(int(row["sequence_length"]) for row in rows)
            == Counter(EXPECTED_FULL_COUNTS),
            f"{variant}: sequence-length distribution mismatch",
        )
    else:
        check(
            Counter(int(row["sequence_length"]) for row in rows)
            == Counter({2: 1, 8: 1}),
            f"{variant}: smoke distribution mismatch",
        )

    check(manifest.get("protocol") == PROTOCOL, f"{variant}: protocol mismatch")
    check(manifest.get("methods") == ["choreo"], f"{variant}: methods mismatch")
    manifest_device = str(manifest.get("device") or "")
    if execution_mode == "cpu":
        check(manifest_device == "cpu", f"{variant}: device is not CPU")
        check(
            not bool(manifest.get("experimental_cuda_ablation")),
            f"{variant}: unexpected CUDA override",
        )
    else:
        check(manifest_device.startswith("cuda:"), f"{variant}: device is not CUDA")
        check(
            manifest.get("experimental_cuda_ablation") is True,
            f"{variant}: CUDA override is not recorded",
        )
    check(manifest.get("tracker_aware") is False, f"{variant}: tracker-aware enabled")
    check(
        manifest.get("enabled_tracker_profiles") == ["gmt_g1"],
        f"{variant}: enabled tracker is not exactly gmt_g1",
    )
    check(
        manifest.get("persistent_fall_frames_by_method") == {"choreo": 25},
        f"{variant}: persistent-fall rule is not 25 frames",
    )
    check(
        manifest.get("route_profiles_by_method") == {"choreo": "final_93p8_v1"},
        f"{variant}: route profile mismatch",
    )
    expected_matching = "static" if variant == "wo_compatibility" else "pose_search"
    check(
        manifest.get("matching_modes_by_method") == {"choreo": expected_matching},
        f"{variant}: effective matching mode mismatch",
    )
    check(manifest.get("ablation_variant") == variant, f"{variant}: manifest variant mismatch")
    check(
        manifest.get("ablation_component_switches") == switches,
        f"{variant}: manifest component switches mismatch",
    )
    check(manifest.get("seed") == SEED, f"{variant}: manifest seed mismatch")
    check(manifest.get("live_planner_calls") == 0, f"{variant}: live planner calls are nonzero")
    check(
        manifest.get("test_time_gradient_updates") == 0,
        f"{variant}: test-time updates are nonzero",
    )
    check(
        manifest.get("switch_success_contract", {}).get("latency_threshold_s") is None,
        f"{variant}: noncanonical switch-latency threshold found",
    )
    check(plans.get("gold_action_ids_read_by_planner") is False, f"{variant}: planner read gold")
    check(initial.get("sha256") is not None, f"{variant}: initial-state hash missing")
    check(
        manifest.get("initial_state_sha256_by_method")
        == {"choreo": initial.get("sha256")},
        f"{variant}: initial-state manifest mismatch",
    )

    for row in rows:
        task_id = str(row.get("task_id"))
        check(row.get("protocol") == PROTOCOL, f"{variant}/{task_id}: protocol mismatch")
        check(row.get("ablation_variant") == variant, f"{variant}/{task_id}: variant mismatch")
        check(
            row.get("ablation_component_switches") == switches,
            f"{variant}/{task_id}: component switches mismatch",
        )
        check(row.get("seed") == SEED, f"{variant}/{task_id}: seed mismatch")
        check(
            row.get("execution_device") == manifest_device,
            f"{variant}/{task_id}: device mismatch",
        )
        check(
            bool(row.get("experimental_cuda_ablation")) == (execution_mode == "cuda"),
            f"{variant}/{task_id}: CUDA override mismatch",
        )
        check(row.get("persistent_fall_frames") == 25, f"{variant}/{task_id}: fall rule mismatch")
        check(row.get("recovery_executable") is False, f"{variant}/{task_id}: recovery enabled")
        check(row.get("tracker_aware") is False, f"{variant}/{task_id}: tracker-aware enabled")
        check(row.get("live_planner_calls") == 0, f"{variant}/{task_id}: online planning found")
        check(row.get("test_time_gradient_updates") == 0, f"{variant}/{task_id}: updates found")
        check(
            row.get("initial_state_sha256") == initial.get("sha256"),
            f"{variant}/{task_id}: initial state mismatch",
        )
        check(
            row.get("total_switches") == max(0, int(row["sequence_length"]) - 1),
            f"{variant}/{task_id}: total_switches mismatch",
        )
        check(
            row.get("successful_switches")
            == sum(bool(item.get("switch_success")) for item in row.get("boundaries") or []),
            f"{variant}/{task_id}: successful_switches mismatch",
        )
        trackers = {
            str(item)
            for item in (
                list(row.get("selected_tracker_ids") or [])
                + list(row.get("actual_tracker_path") or [])
            )
        }
        check(trackers == {"gmt_g1"}, f"{variant}/{task_id}: tracker path is {sorted(trackers)}")
        relative = row.get("trace_path")
        expected_hash = row.get("trace_sha256")
        if relative and expected_hash:
            trace_path = artifact_file(str(relative))
            check(trace_path.is_file(), f"{variant}/{task_id}: trace missing")
            if trace_path.is_file():
                check(sha256(trace_path) == expected_hash, f"{variant}/{task_id}: trace hash mismatch")
        elif row.get("failure_category") != "physical_failure":
            check(False, f"{variant}/{task_id}: trace metadata missing")

    disallowed = [
        str(row["task_id"])
        for row in rows
        if row.get("failure_category")
        in {"resource_failure", "runtime_failure", "scope_exclusion"}
    ]
    check(not disallowed, f"{variant}: non-physical failures: {disallowed}")
    for relative, expected_hash in dict(manifest.get("input_hashes") or {}).items():
        path = ROOT / relative
        check(path.is_file(), f"{variant}: frozen input missing: {relative}")
        if path.is_file():
            check(sha256(path) == expected_hash, f"{variant}: frozen input changed: {relative}")

    boundaries = [boundary for row in rows for boundary in row.get("boundaries") or []]
    attempted = [boundary for boundary in boundaries if boundary.get("attempted")]
    successes_by_length = {
        length: sum(
            episode_success(row)
            for row in rows
            if int(row["sequence_length"]) == length
        )
        for length in (2, 3, 5, 8)
    }
    trials_by_length = Counter(int(row["sequence_length"]) for row in rows)
    failures = [
        {
            "task_id": row["task_id"],
            "sequence_length": row["sequence_length"],
            "fall": bool(row.get("fall")),
            "failure_category": row.get("failure_category"),
            "failure_reason": row.get("failure_message"),
            "successful_switches": row.get("successful_switches"),
            "total_switches": row.get("total_switches"),
        }
        for row in rows
        if not episode_success(row)
    ]
    result = {
        "variant": variant,
        "label": VARIANTS[variant]["label"],
        "output_dir": str(output_dir),
        "records": len(rows),
        "raw_sha256": sha256(required["raw"]),
        "component_switches": switches,
        "initial_state_sha256": initial.get("sha256"),
        "prompt_plan_sha256": sha256(required["plans"]),
        "asset_manifest_sha256": sha256(required["assets"]),
        "asset_manifest": assets,
        "by_length": {
            str(length): {
                "successes": successes_by_length[length],
                "trials": trials_by_length[length],
                "sr": (
                    successes_by_length[length] / trials_by_length[length]
                    if trials_by_length[length]
                    else None
                ),
            }
            for length in (2, 3, 5, 8)
        },
        "switch_successes": sum(bool(item.get("switch_success")) for item in boundaries),
        "total_switches": len(boundaries),
        "switch_sr": (
            sum(bool(item.get("switch_success")) for item in boundaries) / len(boundaries)
            if boundaries
            else None
        ),
        "measured_switches": len(attempted),
        "falls": sum(bool(row.get("fall")) for row in rows),
        "fall_rate": sum(bool(row.get("fall")) for row in rows) / len(rows),
        "delta_q_rad": mean([item.get("delta_q_rad") for item in attempted]),
        "failures": failures,
    }
    return result, errors


def percentage(value: float | None) -> str:
    return "N/A" if value is None else f"{100.0 * value:.1f}%"


def validate(run_root: Path, phase: str, execution_mode: str) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    phase_root = run_root / phase
    for variant in VARIANTS:
        result, variant_errors = validate_variant(
            phase_root / variant,
            variant,
            phase,
            execution_mode,
        )
        results.append(result)
        errors.extend(variant_errors)

    complete_results = [item for item in results if "initial_state_sha256" in item]
    if len(complete_results) == len(VARIANTS):
        if len({item["initial_state_sha256"] for item in complete_results}) != 1:
            errors.append("cross-variant initial states differ")
        if len({item["prompt_plan_sha256"] for item in complete_results}) != 1:
            errors.append("cross-variant prompt plans differ")
        if len(
            {
                json.dumps(item["asset_manifest"], sort_keys=True)
                for item in complete_results
            }
        ) != 1:
            errors.append("cross-variant frozen asset manifests differ")

    result = {
        "status": "passed" if not errors else "failed",
        "protocol": PROTOCOL,
        "phase": phase,
        "execution_mode": execution_mode,
        "run_root": str(run_root),
        "errors": errors,
        "variants": results,
    }
    results_dir = phase_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "validation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if phase == "full" and not errors:
        table = []
        for item in results:
            table.append(
                {
                    "Variant": item["label"],
                    "2-Action SR": item["by_length"]["2"]["sr"],
                    "3-Action SR": item["by_length"]["3"]["sr"],
                    "5-Action SR": item["by_length"]["5"]["sr"],
                    "8-Action SR": item["by_length"]["8"]["sr"],
                    "Switch SR": item["switch_sr"],
                    "Fall Rate": item["fall_rate"],
                    "Delta q (rad)": item["delta_q_rad"],
                }
            )
        (results_dir / "ablation_table.json").write_text(
            json.dumps(table, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        with (results_dir / "ablation_table.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        lines = [
            "# Transition Scoring and Validation Ablation",
            "",
            "| Variant | 2-Action SR | 3-Action SR | 5-Action SR | 8-Action SR | Switch SR | Fall Rate | Delta q (rad) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in table:
            lines.append(
                "| {Variant} | {two} | {three} | {five} | {eight} | {switch} | {fall} | {dq:.4f} |".format(
                    Variant=row["Variant"],
                    two=percentage(row["2-Action SR"]),
                    three=percentage(row["3-Action SR"]),
                    five=percentage(row["5-Action SR"]),
                    eight=percentage(row["8-Action SR"]),
                    switch=percentage(row["Switch SR"]),
                    fall=percentage(row["Fall Rate"]),
                    dq=float(row["Delta q (rad)"]),
                )
            )
        (results_dir / "ablation_table.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        failures = {
            item["label"]: item["failures"] for item in results
        }
        (results_dir / "failures.json").write_text(
            json.dumps(failures, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    parser.add_argument(
        "--execution-mode", choices=("cpu", "cuda"), default="cpu"
    )
    args = parser.parse_args()
    run_root = args.run_root if args.run_root.is_absolute() else ROOT / args.run_root
    result = validate(run_root, args.phase, args.execution_mode)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
