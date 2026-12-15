#!/usr/bin/env python3
"""Run the frozen paired multi-tracker-versus-single-GMT comparison.

The driver has two deliberately separate arms per task.  The control arm uses
only GMT; the experimental arm uses the already admitted multi-tracker routing
set.  It is not a route search, and it never accepts a candidate profile that
has not first been promoted into ``enabled_tracker_ids``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import traceback
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from execution_runtime.tracker.registry import TrackerFactory, TrackerRegistry
from experiments.transition.run import (
    MULTI_TRACKER_PROTOCOL,
    SEED,
    MethodRunner,
    frozen_prompt_agent,
    load_benchmark,
    load_final_93p8_config,
    plan_prompt_actions,
    repository_metadata,
)
from scripts.benchmarks.validate_multitracker_integration import validate as validate_integration
from scripts.benchmarks.validate_multitracker_paired_superiority import (
    validate as validate_superiority,
    write_report as write_superiority_report,
)
from scripts.benchmarks.validate_multitracker_pairwise import validate as validate_pairwise


TRACKER_CONFIG = ROOT / "experiments/transition/config/tracker_aware_vchg_v1.yaml"
TASK_MANIFEST = ROOT / "experiments/transition/config/fair_transition_tasks_130.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def plain(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(plain(value), ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def output_path(value: Path) -> Path:
    return value if value.is_absolute() else ROOT / value


def config() -> dict[str, Any]:
    payload = yaml.safe_load(TRACKER_CONFIG.read_text(encoding="utf-8")) or {}
    if payload.get("name") != "tracker_aware_vchg_v1":
        raise ValueError("unexpected tracker-aware config")
    return payload


def selected_tasks() -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    tasks, _ = load_benchmark()
    by_id = {str(task["task_id"]): task for task in tasks}
    manifest = json.loads(TASK_MANIFEST.read_text(encoding="utf-8"))
    task_ids = [str(value) for value in list(manifest.get("task_ids") or [])]
    if len(task_ids) != 130 or len(task_ids) != len(set(task_ids)):
        raise ValueError("multi-tracker paired comparison requires frozen 130 unique tasks")
    unknown = sorted(set(task_ids) - set(by_id))
    if unknown:
        raise ValueError(f"manifest tasks absent from benchmark: {unknown}")
    prompt_agent = frozen_prompt_agent()
    plans = {
        task_id: plan_prompt_actions(prompt_agent, str(by_id[task_id]["prompt"]))
        for task_id in task_ids
    }
    for task_id, actions in plans.items():
        if len(actions) != int(by_id[task_id]["sequence_length"]):
            raise ValueError(f"frozen prompt-plan length mismatch: {task_id}")
    return [by_id[task_id] for task_id in task_ids], plans


def task_seed(task_id: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{SEED}|{task_id}".encode("utf-8")).digest()[:8], "big"
    ) % (2**32)


def reset_task_seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def read_existing(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    return {
        str(row.get("task_id")): row
        for row in (
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line
        )
        if row.get("task_id")
    }


def pairwise_admission(configured: dict[str, Any], enabled_ids: list[str]) -> dict[str, Any]:
    routing = dict(configured.get("tracker_routing") or {})
    validation_value = str(routing.get("enabled_pairwise_validation") or "")
    if not validation_value:
        return {"available": False, "error": "enabled_pairwise_validation_missing"}
    validation_path = ROOT / validation_value
    if not validation_path.is_file():
        return {"available": False, "error": f"missing:{validation_path}"}
    result = validate_pairwise(validation_path.parent)
    manifest_path = validation_path.parent / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    recorded_ids = [str(value) for value in list(manifest.get("tracker_ids") or [])]
    return {
        "available": bool(result.get("integration_entry_allowed", False))
        and set(recorded_ids) == set(enabled_ids),
        "validation_path": str(validation_path.relative_to(ROOT)),
        "validation": result,
        "recorded_tracker_ids": recorded_ids,
    }


def preflight() -> dict[str, Any]:
    configured = config()
    tracker = dict(configured.get("tracker") or {})
    criteria = dict(configured.get("paired_superiority") or {})
    enabled_ids = [str(value) for value in list(tracker.get("enabled_tracker_ids") or [])]
    candidate_ids = {str(value) for value in list(tracker.get("candidate_tracker_ids") or [])}
    control_id = str(criteria.get("control_tracker_id") or "gmt_g1")
    errors: list[str] = []
    if control_id != "gmt_g1":
        errors.append("control_tracker_must_be_gmt_g1")
    if control_id not in enabled_ids:
        errors.append("control_tracker_not_enabled")
    if not set(enabled_ids).issubset(candidate_ids):
        errors.append("enabled_tracker_not_declared_candidate")
    required_distinct = int(criteria.get("minimum_distinct_actual_trackers", 3))
    if len(enabled_ids) < required_distinct:
        errors.append(
            f"insufficient_enabled_trackers:{len(enabled_ids)}/{required_distinct}"
        )
    registry = TrackerRegistry.from_directory(ROOT / "configs/trackers")
    try:
        registry.keep_enabled(enabled_ids)
    except (KeyError, ValueError) as exc:
        errors.append(f"profile_configuration:{type(exc).__name__}:{exc}")
        return {"ready": False, "errors": errors, "enabled_tracker_ids": enabled_ids}
    profiles = registry.enabled_trackers()
    if {profile.name for profile in profiles} != set(enabled_ids):
        errors.append("enabled_profile_not_supported_or_not_enabled")
    factory = TrackerFactory(registry, repo_root=ROOT, gmt_runner=None)
    reports = {profile.name: factory.preflight(profile.name) for profile in profiles}
    unavailable = sorted(
        name for name, report in reports.items() if not bool(report.get("available"))
    )
    if unavailable:
        errors.append("enabled_tracker_resource_unavailable:" + ",".join(unavailable))
    admission = pairwise_admission(configured, enabled_ids)
    if not bool(admission.get("available", False)):
        errors.append("enabled_pairwise_admission_incomplete")
    candidate_registry = TrackerRegistry.from_directory(ROOT / "configs/trackers")
    candidate_registry.keep_enabled(sorted(candidate_ids))
    candidate_profiles = candidate_registry.candidate_trackers()
    candidate_factory = TrackerFactory(candidate_registry, repo_root=ROOT, gmt_runner=None)
    candidate_reports = {
        profile.name: candidate_factory.preflight(profile.name)
        for profile in candidate_profiles
    }
    return {
        "ready": not errors,
        "errors": errors,
        "control_tracker_id": control_id,
        "enabled_tracker_ids": enabled_ids,
        "candidate_tracker_ids": sorted(candidate_ids),
        "criteria": criteria,
        "resource_preflight": reports,
        "candidate_resource_preflight": candidate_reports,
        "pairwise_admission": admission,
    }


def annotate(
    record: dict[str, Any],
    *,
    arm: str,
    task: dict[str, Any],
    actions: list[str],
    seed: int,
    tracker_aware: bool,
) -> dict[str, Any]:
    record.update(
        {
            "protocol": MULTI_TRACKER_PROTOCOL,
            "comparison_arm": arm,
            "comparison_task_seed": seed,
            "tracker_aware": tracker_aware,
            "execution_device": "cpu",
            "predicted_action_ids": actions,
            "evaluator_gold_action_ids": list(task["gold_action_ids"]),
        }
    )
    return record


def arm_manifest(
    *,
    arm: str,
    tracker_aware: bool,
    assets: dict[str, str],
    tasks: list[dict[str, Any]],
    enabled_ids: list[str],
) -> dict[str, Any]:
    return {
        "status": "complete",
        "protocol": MULTI_TRACKER_PROTOCOL,
        "comparison_arm": arm,
        "repository": repository_metadata(),
        "device": "cpu",
        "methods": ["choreo"],
        "tracker_aware": tracker_aware,
        "enabled_tracker_profiles": enabled_ids if tracker_aware else ["gmt_g1"],
        "episodes": len(tasks),
        "expected_episodes": len(tasks),
        "seed": SEED,
        "asset_manifest": assets,
        "completed_at": dt.datetime.now().astimezone().isoformat(),
    }


def execute(output_dir: Path, readiness: dict[str, Any], *, resume: bool) -> dict[str, Any]:
    if not readiness["ready"]:
        raise RuntimeError("paired comparison preflight failed: " + "; ".join(readiness["errors"]))
    tasks, plans = selected_tasks()
    all_actions = {action for actions in plans.values() for action in actions}
    configured_final = load_final_93p8_config()
    overrides_path = ROOT / str(configured_final["asset_overrides"])
    overrides = json.loads(overrides_path.read_text(encoding="utf-8"))
    if not isinstance(overrides, dict):
        raise ValueError("frozen final asset overrides must be a mapping")
    control_dir = output_dir / "arms" / "single_gmt"
    multi_dir = output_dir / "arms" / "multi_tracker"
    control_raw = control_dir / "raw_trials.jsonl"
    multi_raw = multi_dir / "raw_trials.jsonl"
    pairs_raw = output_dir / "raw_pairs.jsonl"
    if not resume and any(path.exists() for path in (control_raw, multi_raw, pairs_raw)):
        raise FileExistsError("paired comparison output exists; use --resume or a fresh output directory")
    existing_control = read_existing(control_raw) if resume else {}
    existing_multi = read_existing(multi_raw) if resume else {}
    existing_pairs = read_existing(pairs_raw) if resume else {}
    enabled_ids = list(readiness["enabled_tracker_ids"])
    control_runner = MethodRunner(
        "choreo", "cpu", control_dir, control_dir / "workers" / "serial", all_actions,
        tracker_aware=False, protocol=MULTI_TRACKER_PROTOCOL, asset_overrides=overrides,
    )
    multi_runner = MethodRunner(
        "choreo", "cpu", multi_dir, multi_dir / "workers" / "serial", all_actions,
        tracker_aware=True, protocol=MULTI_TRACKER_PROTOCOL, asset_overrides=overrides,
        tracker_enabled_ids=enabled_ids,
    )
    if control_runner.assets != multi_runner.assets:
        control_runner.close()
        multi_runner.close()
        raise RuntimeError("paired comparison arms resolved different frozen assets")
    # ``close`` tears down simulator/controller resources.  Preserve this
    # immutable comparison input before teardown so the manifests cannot
    # accidentally depend on the lifetime of either runner object.
    frozen_assets = dict(control_runner.assets)
    try:
        for task in tasks:
            task_id = str(task["task_id"])
            if task_id in existing_pairs:
                continue
            actions = plans[task_id]
            seed = task_seed(task_id)
            runtime_task = {key: value for key, value in task.items() if key != "gold_action_ids"}
            control = existing_control.get(task_id)
            if control is None:
                reset_task_seed(seed)
                control = annotate(
                    control_runner.execute(runtime_task, actions), arm="single_gmt_control",
                    task=task, actions=actions, seed=seed, tracker_aware=False,
                )
                append_jsonl(control_raw, control)
            multi = existing_multi.get(task_id)
            if multi is None:
                reset_task_seed(seed)
                multi = annotate(
                    multi_runner.execute(runtime_task, actions), arm="multi_tracker",
                    task=task, actions=actions, seed=seed, tracker_aware=True,
                )
                append_jsonl(multi_raw, multi)
            pair = {
                "trial_key": f"{MULTI_TRACKER_PROTOCOL}|paired_superiority|{task_id}|{SEED}",
                "protocol": MULTI_TRACKER_PROTOCOL,
                "task_id": task_id,
                "sequence_length": task["sequence_length"],
                "prompt": task["prompt"],
                "predicted_action_ids": actions,
                "comparison_task_seed": seed,
                "single_gmt": control,
                "multi_tracker": multi,
            }
            append_jsonl(pairs_raw, pair)
            status = {
                "status": "running",
                "completed": len(read_existing(pairs_raw)),
                "expected": len(tasks),
                "last_trial_key": pair["trial_key"],
                "updated_at": dt.datetime.now().astimezone().isoformat(),
            }
            write_json(output_dir / "run_status.json", status)
            append_jsonl(output_dir / "stdout.jsonl", status)
            print(json.dumps(status), flush=True)
    finally:
        control_runner.close()
        multi_runner.close()
    write_json(
        control_dir / "run_manifest.json",
        arm_manifest(
            arm="single_gmt_control", tracker_aware=False, assets=frozen_assets,
            tasks=tasks, enabled_ids=enabled_ids,
        ),
    )
    write_json(
        multi_dir / "run_manifest.json",
        arm_manifest(
            arm="multi_tracker", tracker_aware=True, assets=frozen_assets,
            tasks=tasks, enabled_ids=enabled_ids,
        ),
    )
    integration = validate_integration(multi_dir)
    write_json(multi_dir / "integration_validation.json", integration)
    return integration


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output_dir = output_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    readiness = preflight()
    tasks, plans = selected_tasks()
    manifest = {
        "protocol": MULTI_TRACKER_PROTOCOL,
        "report_kind": "paired_multi_tracker_vs_single_gmt",
        "created_at": dt.datetime.now().astimezone().isoformat(),
        "repository": repository_metadata(),
        "command": list(sys.argv),
        "device": "cpu",
        "execution_requested": bool(args.execute),
        "readiness": readiness,
        "task_manifest": str(TASK_MANIFEST.relative_to(ROOT)),
        "task_count": len(tasks),
        "prompt_plans": plans,
        "input_hashes": {
            str(TRACKER_CONFIG.relative_to(ROOT)): sha256(TRACKER_CONFIG),
            str(TASK_MANIFEST.relative_to(ROOT)): sha256(TASK_MANIFEST),
            "experiments/transition/config/final_93p8_v1.yaml": sha256(
                ROOT / "experiments/transition/config/final_93p8_v1.yaml"
            ),
        },
    }
    write_json(output_dir / "comparison_manifest.json", manifest)
    if not args.execute:
        print(json.dumps({"ready": readiness["ready"], "errors": readiness["errors"]}, indent=2))
        return 0
    integration = execute(output_dir, readiness, resume=args.resume)
    manifest = read_json(output_dir / "comparison_manifest.json")
    manifest["multi_integration_validation"] = integration
    manifest["completed_at"] = dt.datetime.now().astimezone().isoformat()
    write_json(output_dir / "comparison_manifest.json", manifest)
    result = validate_superiority(output_dir)
    write_superiority_report(output_dir, result)
    write_json(output_dir / "run_status.json", {
        "status": "complete",
        "verdict": result["verdict"],
        "completed": result["observed_pairs"],
        "expected": result["expected_tasks"],
        "updated_at": dt.datetime.now().astimezone().isoformat(),
    })
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["verdict"] == "superiority_proven" else 1


if __name__ == "__main__":
    raise SystemExit(main())
