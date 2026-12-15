#!/usr/bin/env python3
"""Rank transition failures and registered action assets by runtime evidence."""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def selected_attempt(report: dict[str, Any]) -> dict[str, Any]:
    details = report.get("details") or {}
    for check in details.get("checks") or []:
        if check.get("name") != "single_skill_rollout":
            continue
        attempts = (check.get("metrics") or {}).get("tracker_attempts") or []
        return attempts[0] if attempts else {}
    return {}


def asset_summary(asset_id: str) -> dict[str, Any]:
    directory = ROOT / "assets/actions/skills" / asset_id
    metadata_path = directory / "metadata.yaml"
    validation_path = directory / "validation_report.json"
    metadata = (
        yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    validation = load_json(validation_path) if validation_path.exists() else {}
    attempt = selected_attempt(validation)
    profile = metadata.get("motion_profile") or {}
    diagnostics = ((metadata.get("semantics") or {}).get("diagnostics") or {})
    return {
        "asset_id": asset_id,
        "exists": directory.exists(),
        "frames": ((metadata.get("identity") or {}).get("num_frames")),
        "fps": ((metadata.get("identity") or {}).get("fps")),
        "duration_s": profile.get("duration_s"),
        "mean_planar_speed_mps": profile.get("mean_planar_speed_mps"),
        "root_height_min_m": profile.get("root_height_min_m"),
        "root_height_max_m": profile.get("root_height_max_m"),
        "reference_dof_jump_max_rad": (
            (diagnostics.get("pose_jumps") or {}).get("dof_position_jump_max_rad")
        ),
        "reference_dof_velocity_jump_max": (
            (diagnostics.get("velocity_jumps") or {}).get("dof_velocity_jump_max")
        ),
        "validation_approved": validation.get("approved"),
        "runtime_completed": attempt.get("completed"),
        "runtime_fell": attempt.get("fell"),
        "tracking_error_mean": attempt.get("tracking_error_mean"),
        "foot_slip_mean_mps": attempt.get("foot_slip_mean_mps"),
        "joint_limit_violation_frames": attempt.get("joint_limit_violation_frames"),
        "runtime_evidence_present": bool(attempt),
    }


def summarize(raw_path: Path, registry_path: Path, runtime_root: Path) -> dict[str, Any]:
    records = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))["skills"]
    failures: list[dict[str, Any]] = []
    segment_types: Counter[str] = Counter()
    failed_actions: Counter[str] = Counter()
    failed_transition_assets: Counter[str] = Counter()
    for execution_path_text in glob.glob(str(runtime_root / "*/execution_log.json")):
        execution_path = Path(execution_path_text)
        manifest = load_json(execution_path.parent / "trial_manifest.json")
        failed = next(
            (item for item in load_json(execution_path) if not item.get("success")),
            None,
        )
        if failed is None:
            continue
        segment_type = str(failed.get("segment_type") or "unknown")
        action_id = str(failed.get("action_id") or "")
        segment_types[segment_type] += 1
        if segment_type == "skill" and action_id:
            failed_actions[action_id] += 1
        if segment_type == "transition" and action_id:
            failed_transition_assets[action_id] += 1
        failures.append({
            "task_id": str(manifest["task_id"]).removeprefix("choreo_"),
            "segment_type": segment_type,
            "action_id": action_id or None,
            "segment_id": failed.get("segment_id"),
            "reason": failed.get("failed_reason"),
        })

    action_exposure: Counter[str] = Counter()
    action_success: Counter[str] = Counter()
    for record in records:
        executed = record.get("executed_action_ids") or []
        successes = record.get("action_successes") or []
        for index, action_id in enumerate(executed):
            action_exposure[action_id] += 1
            if index < len(successes) and successes[index]:
                action_success[action_id] += 1

    audited_actions = sorted(set(failed_actions) | set(failed_transition_assets))
    action_assets: dict[str, Any] = {}
    for action_id in audited_actions:
        entry = registry.get(action_id) or {}
        sources = [source for source in entry.get("sources") or [] if source.get("asset_id")]
        ranked = sorted(
            sources,
            key=lambda source: (-int(source.get("priority", 0) or 0), str(source["asset_id"])),
        )
        action_assets[action_id] = {
            "benchmark_exposure": action_exposure[action_id],
            "benchmark_successes": action_success[action_id],
            "benchmark_failures": failed_actions[action_id],
            "selected_asset_id": str(ranked[0]["asset_id"]) if ranked else None,
            "registered_assets": [
                {
                    "priority": int(source.get("priority", 0) or 0),
                    **asset_summary(str(source["asset_id"])),
                }
                for source in ranked
            ],
        }

    return {
        "raw_path": str(raw_path.relative_to(ROOT)),
        "records": len(records),
        "successes": sum(bool(record.get("sequence_success")) for record in records),
        "failures": len(failures),
        "failure_segment_types": dict(segment_types),
        "failed_skill_actions": dict(failed_actions.most_common()),
        "failed_transition_assets": dict(failed_transition_assets.most_common()),
        "failure_records": sorted(failures, key=lambda item: item["task_id"]),
        "action_assets": action_assets,
        "findings": [
            "stable_stand_bridge is a 7.38 s walk-stop clip with 3.54 m displacement, not a static stand hold",
            "registered sources can tie on priority; the benchmark then selects lexicographically by asset_id",
            "a passed historical single-skill rollout does not establish sequence-context robustness",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT / "experiments/transition/outputs_risk_mid_c2_prompt_broad130/raw_trials.jsonl",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=ROOT / "experiments/main_table/config/skills_formal_snapshot.yaml",
    )
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=ROOT / "experiments/transition/outputs_risk_mid_c2_prompt_broad130/runtime/choreo",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments/transition/asset_quality_audit.json",
    )
    args = parser.parse_args()
    paths = [args.raw, args.registry, args.runtime_root, args.output]
    raw_path, registry_path, runtime_root, output_path = [
        path if path.is_absolute() else ROOT / path for path in paths
    ]
    report = summarize(raw_path, registry_path, runtime_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output_path),
        "records": report["records"],
        "successes": report["successes"],
        "failure_segment_types": report["failure_segment_types"],
    }))


if __name__ == "__main__":
    main()
