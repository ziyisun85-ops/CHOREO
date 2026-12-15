#!/usr/bin/env python3
"""Run the bounded ``multi_tracker_v1`` directed-pair validation.

This is deliberately separate from the 130-task integration runner.  It uses
one frozen two-action prompt from the formal manifest, forces a source/target
tracker path, and preserves one JSONL record for every directed pair whether it
succeeds or fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import traceback
from typing import Any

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
    load_tracker_aware_config,
    plan_prompt_actions,
    repository_metadata,
)


MANIFEST = ROOT / "experiments/transition/config/fair_transition_tasks_130.json"
TRACKER_CONFIG = ROOT / "experiments/transition/config/tracker_aware_vchg_v1.yaml"
SKILLS_CONFIG = ROOT / "configs/skills.yaml"
PAIRWISE_HANDOFF_STAGES = ("target_bridge", "target_skill")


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


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(plain(row), ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def output_path(value: Path) -> Path:
    return value if value.is_absolute() else ROOT / value


def candidate_profiles() -> tuple[TrackerRegistry, list[str], dict[str, dict]]:
    config = load_tracker_aware_config()
    tracker_config = dict(config.get("tracker") or {})
    requested = list(
        tracker_config.get("candidate_tracker_ids")
        or tracker_config.get("enabled_tracker_ids")
        or []
    )
    registry = TrackerRegistry.from_directory(ROOT / "configs/trackers")
    registry.keep_enabled(requested)
    profiles = registry.candidate_trackers()
    if len(profiles) < 2:
        raise RuntimeError("multi_tracker_v1 requires at least two supported candidate trackers")
    factory = TrackerFactory(registry, repo_root=ROOT, gmt_runner=None)
    reports = {profile.name: factory.preflight(profile.name) for profile in profiles}
    return registry, [profile.name for profile in profiles], reports


def pairwise_handoff_stage(value: str | None) -> str:
    if value is not None:
        return value
    config = load_tracker_aware_config()
    stage = str(
        (config.get("tracker_routing") or {}).get(
            "pairwise_handoff_stage", "target_bridge"
        )
    )
    if stage not in PAIRWISE_HANDOFF_STAGES:
        raise ValueError(
            "tracker_aware_vchg_v1 pairwise_handoff_stage must be one of "
            + ", ".join(PAIRWISE_HANDOFF_STAGES)
        )
    return stage


def handoff_overrides(args: argparse.Namespace) -> dict[str, float | int]:
    overrides: dict[str, float | int] = {}
    for name in ("prewarm_steps", "ramp_steps"):
        value = getattr(args, name)
        if value is not None:
            if value < 0:
                raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
            overrides[name] = int(value)
    value = args.max_target_delta_per_step
    if value is not None:
        if value <= 0.0:
            raise ValueError("--max-target-delta-per-step must be positive")
        overrides["max_target_delta_per_step"] = float(value)
    return overrides


def override_key(overrides: dict[str, float | int]) -> str:
    if not overrides:
        return "default"
    encoded = json.dumps(overrides, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12]


def action_asset_ids(action_ids: list[str]) -> dict[str, list[str]]:
    """Return only registry-declared assets for the frozen prompt-plan actions."""
    skills = yaml.safe_load(SKILLS_CONFIG.read_text(encoding="utf-8")) or {}
    catalog = dict(skills.get("skills") or {})
    allowed: dict[str, list[str]] = {}
    for action_id in action_ids:
        entry = dict(catalog.get(action_id) or {})
        asset_ids = sorted(
            {
                str(source.get("asset_id"))
                for source in list(entry.get("sources") or [])
                if isinstance(source, dict) and source.get("asset_id")
            }
        )
        if not asset_ids:
            raise ValueError(f"prompt-planned action has no registered assets: {action_id}")
        allowed[action_id] = asset_ids
    return allowed


def candidate_asset_overrides(
    *,
    actions: list[str],
    frozen_overrides: dict[str, str],
    source_asset_id: str | None,
    target_asset_id: str | None,
) -> tuple[dict[str, str], dict[str, Any], str]:
    """Pin optional diagnostics to same-action registry assets with provenance.

    The pairwise runner never maps an asset by task ID, evaluator data, or a
    semantic guess.  A supplied asset must be listed under the already frozen
    prompt-plan action in ``configs/skills.yaml`` and is recorded in both the
    manifest and the trial key.
    """
    allowed = action_asset_ids(actions)
    selected = dict(frozen_overrides)
    requested = {
        actions[0]: source_asset_id,
        actions[1]: target_asset_id,
    }
    for action_id, asset_id in requested.items():
        if asset_id is None:
            continue
        if asset_id not in allowed[action_id]:
            raise ValueError(
                f"asset {asset_id} is not registered for {action_id}; "
                f"allowed={allowed[action_id]}"
            )
        selected[action_id] = asset_id
    action_overrides = {action_id: selected.get(action_id) for action_id in actions}
    encoded = json.dumps(action_overrides, sort_keys=True, separators=(",", ":"))
    return selected, {
        "registry": str(SKILLS_CONFIG.relative_to(ROOT)),
        "registry_sha256": sha256(SKILLS_CONFIG),
        "allowed_assets_by_action": allowed,
        "formal_override_assets_by_action": {
            action_id: frozen_overrides.get(action_id) for action_id in actions
        },
        "selected_assets_by_action": action_overrides,
        "selection_mode_by_action": {
            action_id: (
                "explicit_same_action_registry_asset"
                if requested[action_id] is not None
                else "formal_override"
                if frozen_overrides.get(action_id) is not None
                else "runtime_registry_default"
            )
            for action_id in actions
        },
        "explicit_candidate_assets_by_action": {
            action_id: asset_id
            for action_id, asset_id in requested.items()
            if asset_id is not None
        },
    }, hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12]


def choose_task(task_id: str | None) -> tuple[dict[str, Any], list[str]]:
    tasks, _ = load_benchmark()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    allowed = set(manifest["task_ids"])
    candidates = [
        task
        for task in tasks
        if task["task_id"] in allowed and int(task["sequence_length"]) == 2
    ]
    if task_id is not None:
        candidates = [task for task in candidates if task["task_id"] == task_id]
    if not candidates:
        raise ValueError("select a two-action task contained in the frozen 130-task manifest")

    rejected: list[str] = []
    for task in sorted(candidates, key=lambda item: str(item["task_id"])):
        actions = plan_prompt_actions(frozen_prompt_agent(), str(task["prompt"]))
        if len(actions) != 2:
            rejected.append(f"{task['task_id']}: expected two actions, got {actions}")
            continue
        try:
            # A preflight must be reproducible without silently choosing a
            # different asset rule.  Select the first frozen two-action task
            # whose prompt plan is fully represented in the skill registry.
            action_asset_ids(actions)
        except ValueError as exc:
            rejected.append(f"{task['task_id']}: {exc}")
            continue
        return task, actions

    message = "no frozen two-action task has a fully registered prompt plan"
    if task_id is not None:
        message = f"{message}: {task_id}"
    raise ValueError(message + "; " + " | ".join(rejected))


def run_pair(
    *,
    output_dir: Path,
    worker_dir: Path,
    task: dict[str, Any],
    actions: list[str],
    source: str,
    target: str,
    asset_overrides: dict[str, str],
    selected_asset_overrides: dict[str, str | None],
    asset_override_key: str,
    handoff_stage: str,
    tracker_ids: list[str],
    handoff_config_overrides: dict[str, float | int],
) -> dict[str, Any]:
    runtime_task = {key: value for key, value in task.items() if key != "gold_action_ids"}
    runner = MethodRunner(
        "choreo",
        "cpu",
        output_dir,
        worker_dir,
        set(actions),
        tracker_aware=True,
        protocol=MULTI_TRACKER_PROTOCOL,
        asset_overrides=asset_overrides,
        forced_tracker_path=[source, target],
        initial_tracker_id=source,
        defer_forced_switch_until_skill=handoff_stage == "target_skill",
        tracker_enabled_ids=tracker_ids,
        handoff_overrides=handoff_config_overrides,
    )
    try:
        record = runner.execute(runtime_task, actions)
    finally:
        runner.close()
    record.update(
        {
            "protocol": MULTI_TRACKER_PROTOCOL,
            "stage": "pairwise_preflight",
            "pair": {"source_tracker": source, "target_tracker": target},
            "forced_tracker_path": [source, target],
            "handoff_boundary": "target_skill_after_source_bridge",
            "pairwise_handoff_stage": handoff_stage,
            "handoff_config_overrides": handoff_config_overrides,
            "selected_asset_overrides": selected_asset_overrides,
            "asset_override_key": asset_override_key,
            "tracker_aware": True,
            "execution_device": "cpu",
            "evaluator_gold_action_ids": list(task["gold_action_ids"]),
        }
    )
    record["handoff_boundary"] = (
        "target_skill_after_source_bridge"
        if handoff_stage == "target_skill"
        else "target_bridge_before_target_skill"
    )
    record["trial_key"] = (
        f"{MULTI_TRACKER_PROTOCOL}|pairwise|{handoff_stage}|{override_key(handoff_config_overrides)}|asset-{asset_override_key}|{source}|{target}|"
        f"{task['task_id']}|{SEED}"
    )
    return record


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output-dir", type=Path, required=True)
    value.add_argument("--task-id", help="Frozen 130-manifest two-action task")
    value.add_argument(
        "--source",
        help="Declared candidate source tracker (validated against the frozen config).",
    )
    value.add_argument(
        "--target",
        help="Declared candidate target tracker (validated against the frozen config).",
    )
    value.add_argument(
        "--handoff-stage",
        choices=PAIRWISE_HANDOFF_STAGES,
        help="Override the frozen pairwise handoff stage for a diagnostic run.",
    )
    value.add_argument("--prewarm-steps", type=int)
    value.add_argument("--ramp-steps", type=int)
    value.add_argument("--max-target-delta-per-step", type=float)
    value.add_argument(
        "--source-asset-id",
        help="Use a registry-declared asset for the first frozen prompt-plan action.",
    )
    value.add_argument(
        "--target-asset-id",
        help="Use a registry-declared asset for the second frozen prompt-plan action.",
    )
    value.add_argument(
        "--execute",
        action="store_true",
        help="Run physical forced-pair rollouts after resource preflight.",
    )
    value.add_argument("--resume", action="store_true")
    return value


def main() -> int:
    args = parser().parse_args()
    output_dir = output_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    worker_dir = output_dir / "workers" / "serial"
    handoff_stage = pairwise_handoff_stage(args.handoff_stage)
    configured_handoff_overrides = handoff_overrides(args)
    registry, tracker_ids, preflight = candidate_profiles()
    if (args.source is None) != (args.target is None):
        raise SystemExit("--source and --target must be supplied together")
    if args.source and (args.source not in tracker_ids or args.target not in tracker_ids):
        raise SystemExit("requested pair is not a declared multi_tracker_v1 candidate")
    pairs = (
        [(args.source, args.target)]
        if args.source
        else [(source, target) for source in tracker_ids for target in tracker_ids if source != target]
    )
    task, actions = choose_task(args.task_id)
    final_config = load_final_93p8_config()
    overrides_path = ROOT / str(final_config["asset_overrides"])
    frozen_asset_overrides = json.loads(overrides_path.read_text(encoding="utf-8"))
    if not isinstance(frozen_asset_overrides, dict):
        raise ValueError("frozen asset overrides must be a JSON mapping")
    asset_overrides, asset_override_audit, selected_asset_key = candidate_asset_overrides(
        actions=actions,
        frozen_overrides=frozen_asset_overrides,
        source_asset_id=args.source_asset_id,
        target_asset_id=args.target_asset_id,
    )
    manifest = {
        "protocol": MULTI_TRACKER_PROTOCOL,
        "stage": "pairwise_preflight",
        "created_at": dt.datetime.now().astimezone().isoformat(),
        "command": list(sys.argv),
        "repository": repository_metadata(),
        "environment": {
            "python": sys.executable,
            "python_version": sys.version,
            "platform": platform.platform(),
        },
        "task": {
            "task_id": task["task_id"],
            "prompt": task["prompt"],
            "predicted_action_ids": actions,
            "from_frozen_manifest": True,
        },
        "pairwise_handoff_stage": handoff_stage,
        "handoff_config_overrides": configured_handoff_overrides,
        "asset_override_audit": asset_override_audit,
        "asset_override_key": selected_asset_key,
        "tracker_ids": tracker_ids,
        "directed_pairs": [{"source_tracker": source, "target_tracker": target} for source, target in pairs],
        "resource_preflight": preflight,
        "input_hashes": {
            str(MANIFEST.relative_to(ROOT)): sha256(MANIFEST),
            str(TRACKER_CONFIG.relative_to(ROOT)): sha256(TRACKER_CONFIG),
            "experiments/transition/config/final_93p8_v1.yaml": sha256(
                ROOT / "experiments/transition/config/final_93p8_v1.yaml"
            ),
            str(overrides_path.relative_to(ROOT)): sha256(overrides_path),
            str(SKILLS_CONFIG.relative_to(ROOT)): sha256(SKILLS_CONFIG),
            **{
                str(Path(registry.get(tracker_id).profile_path).relative_to(ROOT)): sha256(
                    Path(registry.get(tracker_id).profile_path)
                )
                for tracker_id in tracker_ids
            },
        },
        "execution_requested": bool(args.execute),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(plain(manifest), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    raw_path = output_dir / "raw_pairs.jsonl"
    completed = {
        json.loads(line).get("trial_key")
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line
    } if args.resume and raw_path.exists() else set()
    for source, target in pairs:
        key = (
            f"{MULTI_TRACKER_PROTOCOL}|pairwise|{handoff_stage}|{override_key(configured_handoff_overrides)}|asset-{selected_asset_key}|{source}|{target}|"
            f"{task['task_id']}|{SEED}"
        )
        if key in completed:
            continue
        resource_failure = [
            report
            for tracker_id, report in preflight.items()
            if tracker_id in {source, target} and not bool(report.get("available"))
        ]
        if resource_failure or not args.execute:
            missing = sorted(
                {
                    str(item)
                    for report in resource_failure
                    for item in list(report.get("missing") or [])
                }
            )
            append_jsonl(
                raw_path,
                {
                    "trial_key": key,
                    "protocol": MULTI_TRACKER_PROTOCOL,
                    "stage": "resource_preflight",
                    "pair": {"source_tracker": source, "target_tracker": target},
                    "task_id": task["task_id"],
                    "prompt": task["prompt"],
                    "predicted_action_ids": actions,
                    "execution_device": "cpu",
                    "seed": SEED,
                    "evaluator_gold_action_ids": list(task["gold_action_ids"]),
                    "selected_asset_overrides": asset_override_audit[
                        "selected_assets_by_action"
                    ],
                    "asset_override_key": selected_asset_key,
                    "completed": False,
                    "failure_category": "resource_failure" if resource_failure else "not_executed",
                    "failure_message": (
                        "resource preflight unavailable: " + "; ".join(missing)
                        if resource_failure
                        else "physical execution was not requested"
                    ),
                    "resource_preflight": {
                        source: preflight[source],
                        target: preflight[target],
                    },
                },
            )
            continue
        try:
            record = run_pair(
                output_dir=output_dir,
                worker_dir=worker_dir,
                task=task,
                actions=actions,
                source=source,
                target=target,
                asset_overrides=asset_overrides,
                selected_asset_overrides=asset_override_audit[
                    "selected_assets_by_action"
                ],
                asset_override_key=selected_asset_key,
                handoff_stage=handoff_stage,
                tracker_ids=tracker_ids,
                handoff_config_overrides=configured_handoff_overrides,
            )
        except Exception as exc:  # Preserve an unexpected driver failure too.
            record = {
                "trial_key": key,
                "protocol": MULTI_TRACKER_PROTOCOL,
                "stage": "pairwise_preflight",
                "pair": {"source_tracker": source, "target_tracker": target},
                "task_id": task["task_id"],
                "prompt": task["prompt"],
                "predicted_action_ids": actions,
                "execution_device": "cpu",
                "seed": SEED,
                "evaluator_gold_action_ids": list(task["gold_action_ids"]),
                "selected_asset_overrides": asset_override_audit[
                    "selected_assets_by_action"
                ],
                "asset_override_key": selected_asset_key,
                "completed": False,
                "failure_category": "runtime_failure",
                "failure_message": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        append_jsonl(raw_path, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
