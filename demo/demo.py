"""Reviewer-facing orchestration for the real CHOREO runtime."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
import traceback
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class DemoError(RuntimeError):
    pass


def _path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    if not path.is_file():
        raise DemoError(f"configuration not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise DemoError(f"configuration must be a mapping: {path}")
    return data


def _merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _config(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    demo_path = _path(args.config)
    demo = _load_yaml(demo_path)
    harness_path = _path(args.harness_config or demo["harness_config"])
    harness = _merge(_load_yaml(harness_path), {
        key: value for key, value in demo.items()
        if key in {"runtime", "skill", "gmt", "runner_timing", "trackers", "tracker_routing", "handoff"}
    })
    if args.skill_library:
        harness.setdefault("skill", {})["library_root"] = args.skill_library
    if args.model_path:
        harness.setdefault("gmt", {})["model_path"] = args.model_path
    if args.checkpoint_path:
        harness.setdefault("gmt", {})["policy_path"] = args.checkpoint_path
    if args.device:
        harness.setdefault("gmt", {})["device"] = args.device
    from execution_runtime.tracker.registry import configure_tracker_selection

    try:
        harness = configure_tracker_selection(harness, args.tracker)
    except (KeyError, ValueError) as exc:
        raise DemoError(str(exc)) from exc
    return demo, harness


def _defaults(demo: dict[str, Any]) -> dict[str, Any]:
    path = _path(demo["instructions_file"])
    if not path.is_file():
        raise DemoError(f"instruction examples not found: {path}")
    entries = json.loads(path.read_text(encoding="utf-8"))
    key = demo.get("demo", {}).get("default_instruction_id", "paper_five_action")
    try:
        return entries[key]
    except KeyError as exc:
        raise DemoError(f"default instruction {key!r} not found in {path}") from exc


def _normalise_skills(values: list[str], aliases: dict[str, str]) -> list[str]:
    return [str(aliases.get(value.strip().lower(), value.strip())) for value in values]


def _apply_asset_overrides(registry, overrides: dict[str, Any]) -> None:
    for action_id, raw in overrides.items():
        if not registry.has(action_id):
            raise DemoError(f"asset override references unknown action_id: {action_id}")
        override = dict(raw or {})
        asset_id = str(override.get("asset_id") or "")
        skills_root = str(override.get("skills_root") or "")
        if not asset_id or not skills_root:
            raise DemoError(
                f"asset override for {action_id} requires asset_id and skills_root"
            )
        validation_report = str(override.get("validation_report") or "")
        tracker_report = str(override.get("tracker_report") or "")
        registry.skills[action_id] = replace(
            registry.get(action_id),
            default_asset_id=asset_id,
            alias_of=override.get("alias_of"),
            sources=[{
                "priority": 100,
                "source_type": "skill",
                "asset_id": asset_id,
                "skills_root": skills_root,
                "validation": {
                    "single_skill": {
                        "status": "passed",
                        "report": validation_report,
                    },
                    "stand_transition": {
                        "status": "passed",
                        "report": tracker_report,
                    },
                },
            }],
        )


def _offline_plan(skills: list[str]):
    from task_plan.skill_plan import SkillPlan, SkillPlanItem

    return SkillPlan(
        task_id="execution",
        sequence=[SkillPlanItem(skill=skill) for skill in skills],
    )


def _language_plan(instruction: str, args: argparse.Namespace, registry):
    from task_plan.agent import TaskPlanAgent
    from task_plan.planner import RealLLMPlanner

    planner = RealLLMPlanner(
        model=args.llm_model,
        api_key_env=args.llm_api_key_env,
        repo_root=REPO_ROOT,
        api_url=args.llm_api_url,
    )
    plan = TaskPlanAgent(planner, registry).plan(instruction)
    # A generated action has already passed the dynamic generation chain and
    # tracker gate; it is executable after TaskPlanAgent patches the registry.
    # Only unresolved or failed-generation items should stop the demo.
    missing = [
        item for item in plan.sequence
        if item.status not in {"ready", "generated"}
    ]
    if missing:
        raise DemoError(
            "planner returned unavailable actions: "
            + ", ".join(f"{item.skill} ({item.failure_reason})" for item in missing)
        )
    plan.task_id = "execution"
    return plan


def _transition_registry(path: Path, skills: list[str]):
    from execution_runtime.transition.registry import (
        TransitionRegistry,
        TransitionSpec,
    )

    registry = TransitionRegistry.from_yaml(str(path))
    specs = dict(registry.specs)
    for source, target in zip(skills, skills[1:]):
        specs.setdefault(
            (source, target),
            TransitionSpec(
                source,
                target,
                mode="interpolation",
                num_frames=24,
                interpolation_mode="hermite",
                reason="demo_runtime_boundary_search",
            ),
        )
    return TransitionRegistry(specs)


def _prepare_output(args: argparse.Namespace, harness: dict[str, Any]) -> Path:
    if args.output_dir:
        run_dir = _path(args.output_dir)
    else:
        root = _path(harness.get("runtime", {}).get("output_root", "outputs/demo"))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = root / f"{stamp}_{args.mode}"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise DemoError(f"output directory is not empty; choose a new path: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        probe = run_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        raise DemoError(f"output directory is not writable: {run_dir}: {exc}") from exc
    harness.setdefault("runtime", {})["output_root"] = str(run_dir)
    return run_dir


def _preflight(
    harness: dict[str, Any],
    skills_path: Path,
    registry,
    plan,
    *,
    record: bool,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    try:
        import mujoco
        import numpy
        import torch
        import yaml
    except ImportError as exc:
        raise DemoError(
            f"required Python package missing: {exc.name}; install requirements.txt"
        ) from exc

    from execution_runtime.skill_resolver import SkillResolver
    from execution_runtime.tracker.registry import TrackerFactory, TrackerRegistry
    from source_adapter.skill import load_skill

    def validate_generation_source(action_id: str, source_config: str) -> None:
        config_path = _path(source_config)
        if not config_path.is_file():
            raise DemoError(
                f"runtime source config missing for {action_id}: expected at {config_path}"
            )
        raw = config_path.read_text(encoding="utf-8")
        required_env = sorted(set(re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", raw)))
        missing_env = [name for name in required_env if not os.environ.get(name)]
        if missing_env:
            raise DemoError(
                f"{action_id} requires external runtime asset variable(s) "
                f"{', '.join(missing_env)} from {config_path}; set them to the "
                "official source/checkpoint installation paths"
            )
        expanded = yaml.safe_load(os.path.expandvars(raw)) or {}
        rollout = dict(expanded.get("rollout") or {})
        policy = dict(expanded.get("policy") or {})
        candidates = [
            ("policy.path", policy.get("path")),
            ("rollout.model_path", rollout.get("model_path")),
        ]
        candidates.extend(
            (f"rollout.command[{index}]", value)
            for index, value in enumerate(rollout.get("command") or [])
            if str(value).endswith((".py", ".exe"))
        )
        missing_paths = []
        for label, value in candidates:
            if not value or "{" in str(value):
                continue
            candidate = _path(str(value))
            if not candidate.exists():
                missing_paths.append(f"{label}={candidate}")
        if missing_paths:
            raise DemoError(
                f"{action_id} is missing external rollout asset(s): "
                + ", ".join(missing_paths)
            )

    tracker_registry = TrackerRegistry.from_config(harness, repo_root=REPO_ROOT)
    selected = tracker_registry.get(tracker_registry.default_tracker_id)
    routing = harness.get("tracker_routing", {}) or {}
    required_trackers = (
        tracker_registry.enabled_trackers()
        if routing.get("enabled") and routing.get("mode") != "single"
        else [selected]
    )
    factory = TrackerFactory(tracker_registry, repo_root=REPO_ROOT, gmt_runner=None)
    tracker_specs = []
    available_profiles = []
    for profile in required_trackers:
        if routing.get("autonomous") and (not profile.enabled or profile.status != "supported"):
            continue
        report = factory.preflight(profile.name)
        if not report["available"]:
            if routing.get("autonomous"):
                continue
            raise DemoError(f"Tracker {profile.name} resources unavailable: " + ", ".join(report["missing"]))
        available_profiles.append(profile)
        tracker_specs.append({
            "tracker_id": profile.name,
            "checkpoint": str(_path(profile.checkpoint)),
            "checkpoint_sha256": profile.checkpoint_sha256,
            "available": True,
            "resource_preflight": report,
        })
    if not available_profiles:
        raise DemoError("no supported Tracker has available local resources")
    if routing.get("autonomous"):
        selected = available_profiles[0]
    gmt = harness.get("gmt", {}) or {}
    model_path = _path(
        gmt.get("model_path", selected.robot_model) if selected.adapter_type == "gmt" else selected.robot_model
    )
    library_root = _path(harness["skill"]["library_root"])
    required = {
        "Unitree G1 model": model_path,
        "SkillMotion library": library_root,
    }
    if selected.adapter_type == "gmt":
        required["GMT checkpoint"] = _path(gmt.get("policy_path", selected.checkpoint))
    missing = [f"{label}: expected at {path}" for label, path in required.items() if not path.exists()]
    if missing:
        raise DemoError("missing required runtime path(s):\n  " + "\n  ".join(missing))

    # Loading the XML is the smallest real MuJoCo initialization check.
    model = mujoco.MjModel.from_xml_path(str(model_path))
    resolver = SkillResolver(library_root=library_root)
    resolved: list[dict[str, Any]] = []
    for item in plan.sequence:
        if not registry.has(item.skill):
            raise DemoError(
                f"unknown action_id {item.skill!r}; choose an action from {skills_path}"
            )
        record_data = resolver.resolve_skill(registry, item.skill)
        if record_data.status not in {"available", "generatable"}:
            raise DemoError(
                f"SkillMotion unavailable for {item.skill}: {record_data.message}"
            )
        if record_data.status == "generatable":
            validate_generation_source(item.skill, str(record_data.source_config))
        source_name = record_data.source_config
        source_type = record_data.source_type
        tracker_hint = None
        frames = None
        if record_data.status == "available":
            motion = load_skill(
                record_data.resolved_library_root or str(library_root),
                str(record_data.asset_id),
            )
            source_name = motion.source.original_asset
            source_type = motion.source.type
            tracker_hint = motion.tracking.recommended_tracker or motion.tracking.primary_tracker
            frames = motion.num_frames
        resolved.append({
            "action_id": item.skill,
            "status": record_data.status,
            "asset_id": record_data.asset_id,
            "source_type": source_type,
            "source_name": source_name,
            "tracker_hint": tracker_hint,
            "num_frames": frames,
            "selection_reason": record_data.selection_reason,
        })

    packages = {
        "python": sys.version.split()[0],
        "mujoco": mujoco.__version__,
        "numpy": numpy.__version__,
        "torch": torch.__version__,
        "yaml": yaml.__version__,
        "recording": "opencv MP4 or PNG/npy fallback" if record else "disabled",
    }
    return registry, resolved, {
        "packages": packages,
        "preflight_model_tracker_id": selected.name,
        "mujoco_model": {"nq": model.nq, "nv": model.nv, "nu": model.nu},
        "trackers": tracker_specs,
    }


def _result_payload(result) -> dict[str, Any]:
    return {
        "segment_id": result.segment_id,
        "segment_type": result.segment_type,
        "action_id": result.action_id,
        "asset_id": result.asset_id,
        "success": result.success,
        "failed_reason": result.failed_reason,
        "num_frames": result.num_frames,
        "video_path": result.video_path,
        "transition_plan": result.transition_plan,
        "diagnostics": result.diagnostics or {},
        "log_path": result.log_path,
    }


def _summarise(
    instruction: str | None,
    requested: list[str],
    resolved: list[dict[str, Any]],
    results: list,
    asset_selections: list[dict[str, Any]],
) -> dict[str, Any]:
    segments = [_result_payload(result) for result in results]
    selections = list(asset_selections)
    skills = []
    cursor = 0
    for index, action_id in enumerate(requested, 1):
        match = next(
            (
                segment for segment in segments[cursor:]
                if segment["segment_type"] == "skill"
                and segment["action_id"] == action_id
            ),
            None,
        )
        if match:
            cursor = segments.index(match, cursor) + 1
        preflight = resolved[index - 1]
        selection = next(
            (item for item in selections if item["action_id"] == action_id),
            {},
        )
        log = {}
        if match and match.get("log_path") and Path(match["log_path"]).is_file():
            log = json.loads(Path(match["log_path"]).read_text(encoding="utf-8"))
        tracker_report = dict((log.get("tracking_report") or {}))
        source = dict(log.get("motion_source") or {})
        skills.append({
            "index": index,
            "action_id": action_id,
            "asset_id": (match or {}).get("asset_id") or selection.get("asset_id")
            or preflight.get("asset_id"),
            "source_type": source.get("source_type") or preflight.get("source_type"),
            "source_name": source.get("source_asset") or preflight.get("source_name"),
            "selected_tracker": tracker_report.get("selected_tracker_id")
            or preflight.get("tracker_hint"),
            "execution_status": (
                "success" if match and match["success"]
                else "failed" if match
                else "not_executed"
            ),
            "failure_reason": (match or {}).get("failed_reason"),
        })

    transitions = []
    for segment in segments:
        plan = segment.get("transition_plan") or {}
        if segment["segment_type"] not in {"transition", "bridge"} or not plan:
            continue
        diagnostics = dict(plan.get("diagnostics") or {})
        direct = dict(diagnostics.get("direct_match") or {})
        bridges = list(diagnostics.get("selected_transitions") or [])
        transitions.append({
            "segment_id": segment["segment_id"],
            "mode": plan.get("decision")
            or dict(plan.get("spec") or {}).get("mode")
            or "unknown",
            "boundary_cost": direct.get("total_cost"),
            "bridge_asset_ids": [item.get("asset_id") for item in bridges],
            "success": segment["success"],
            "failure_reason": segment["failed_reason"],
        })

    completed = sum(item["execution_status"] == "success" for item in skills)
    failed = [segment for segment in segments if not segment["success"]]
    status = (
        "rejected" if any(item["failed_reason"] == "transition_rejected" for item in failed)
        else "failure" if failed or completed != len(requested)
        else "success"
    )
    return {
        "replayed": False,
        "instruction": instruction,
        "normalized_skill_sequence": requested,
        "status": status,
        "progress": {"completed_actions": completed, "total_actions": len(requested)},
        "skills": skills,
        "transitions": transitions,
        "segments": segments,
    }


def _print_dashboard(summary: dict[str, Any]) -> None:
    print("\nCHOREO demo")
    print("Instruction:", summary.get("instruction") or "(offline task plan)")
    print("Plan:", " -> ".join(summary["normalized_skill_sequence"]))
    for item in summary["skills"]:
        print(
            f"[{item['index']}/{len(summary['skills'])}] {item['action_id']} "
            f"asset={item['asset_id'] or '-'} source={item['source_type'] or '-'} "
            f"tracker={item['selected_tracker'] or '-'} status={item['execution_status']}"
        )
    for item in summary["transitions"]:
        print(
            f"transition {item['segment_id']}: mode={item['mode']} "
            f"cost={item['boundary_cost'] if item['boundary_cost'] is not None else '-'} "
            f"bridges={item['bridge_asset_ids'] or '-'}"
        )
    print("Status:", summary["status"])


def _replay(path: Path, headless: bool) -> int:
    if not path.is_dir():
        raise DemoError(f"replay directory not found: {path}")
    continuous = path / "choreo_continuous_demo.mp4"
    if continuous.is_file():
        print("REPLAY: continuous real CHOREO recording; planner and runtime were not rerun.")
        print(continuous.resolve())
        if not headless and hasattr(os, "startfile"):
            os.startfile(str(continuous))  # type: ignore[attr-defined]
        return 0
    videos = []
    for manifest_path in path.rglob("video_manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        video = manifest.get("mp4_path")
        if manifest.get("recording_status") == "VIDEO_PASS" and video:
            video_path = Path(video)
            if not video_path.is_absolute():
                video_path = REPO_ROOT / video_path
            if video_path.is_file():
                videos.append(video_path.resolve())
    if not videos:
        raise DemoError(
            f"no real-pipeline MP4 found under {path}; rerun with --record"
        )
    print("REPLAY: recorded real CHOREO output; planner and runtime were not rerun.")
    for video in videos:
        print(video)
    if not headless and hasattr(os, "startfile"):
        os.startfile(str(videos[0]))  # type: ignore[attr-defined]
    return 0


def _self_check() -> int:
    aliases = {
        "walk_forward": "rl_walk_forward",
        "kick": "kick_leg",
    }
    assert _normalise_skills(["walk_forward", "kick_leg"], aliases) == [
        "rl_walk_forward",
        "kick_leg",
    ]
    merged = _merge({"runtime": {"a": 1}}, {"runtime": {"b": 2}})
    assert merged == {"runtime": {"a": 1, "b": 2}}
    print("PASS demo self-check")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the real CHOREO SkillMotion -> transition -> Tracker -> G1 MuJoCo pipeline."
    )
    parser.add_argument("--mode", choices=["smoke", "full", "comparison", "replay"], default="full")
    parser.add_argument("--instruction", help="natural-language instruction for the live TaskPlanAgent")
    parser.add_argument("--skills", nargs="+", help="offline normalized action IDs or documented demo aliases")
    parser.add_argument("--config", default="demo/demo_config.yaml")
    parser.add_argument("--harness-config")
    parser.add_argument("--tracker", help="auto selects frozen Trackers with admission guards; a profile such as sonic_g1 pins the whole task; omit to use configured routing")
    parser.add_argument("--list-trackers", action="store_true", help="list Tracker profiles without planning or execution")
    parser.add_argument("--check-trackers", action="store_true", help="check Tracker resources without loading policies or executing a task")
    parser.add_argument("--list-actions", action="store_true", help="list the shared mainline action catalog without planning or execution")
    parser.add_argument("--skills-config")
    parser.add_argument("--transitions-config")
    parser.add_argument("--skill-library")
    parser.add_argument("--bridge-library")
    parser.add_argument("--model-path")
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--replay-dir")
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-api-key-env", default="ANTHROPIC_API_KEY")
    parser.add_argument("--llm-api-url")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--self-check", action="store_true")
    return parser


def run(args: argparse.Namespace) -> int:
    if args.self_check:
        return _self_check()
    if args.list_actions:
        from task_plan.skill_registry import SkillRegistry

        demo, _ = _config(args)
        registry = SkillRegistry.from_yaml(_path(args.skills_config or demo["skills_config"]))
        print(json.dumps(registry.catalog(), indent=2, ensure_ascii=False))
        return 0
    if args.list_trackers or args.check_trackers:
        from execution_runtime.tracker.registry import tracker_catalog

        _, harness = _config(args)
        catalog = tracker_catalog(harness, repo_root=REPO_ROOT, check_resources=args.check_trackers)
        print(json.dumps(catalog, indent=2))
        return int(args.check_trackers and not catalog["resources_ready"])
    if args.mode == "comparison":
        raise DemoError(
            "arbitrary-sequence direct-vs-adaptive comparison is not exposed by the "
            "runtime. Use experiments/transition/run.py --methods direct choreo "
            "for the frozen, same-initial-condition benchmark."
        )
    if args.mode == "replay":
        if not args.replay_dir:
            raise DemoError("--replay-dir is required for --mode replay")
        return _replay(_path(args.replay_dir), args.headless)
    if args.instruction and args.skills:
        raise DemoError("pass either --instruction or --skills, not both")

    demo, harness = _config(args)
    defaults = _defaults(demo)
    aliases = dict(demo.get("demo", {}).get("aliases") or {})
    skills_path = _path(args.skills_config or demo["skills_config"])
    transitions_path = _path(args.transitions_config or demo["transitions_config"])
    if args.bridge_library:
        demo["bridge_library_path"] = args.bridge_library
    bridge_path = _path(demo.get("bridge_library_path", harness["skill"]["library_root"]))
    if not bridge_path.is_dir():
        raise DemoError(f"bridge library not found: expected at {bridge_path}")
    if bridge_path.resolve() != _path(harness["skill"]["library_root"]).resolve():
        raise DemoError(
            "the current runtime stores bridge SkillMotions in the shared SkillMotion "
            "library; pass the same path to --skill-library and --bridge-library"
        )

    from task_plan.skill_registry import SkillRegistry

    registry = SkillRegistry.from_yaml(skills_path)
    _apply_asset_overrides(
        registry, dict(demo.get("demo", {}).get("asset_overrides") or {})
    )
    instruction = args.instruction
    if args.mode == "smoke":
        instruction = "Stand ready."
        plan = _offline_plan(["stable_stand_bridge"])
        plan.sequence[0].duration = 1.0
    elif args.skills:
        plan = _offline_plan(_normalise_skills(args.skills, aliases))
    else:
        instruction = instruction or defaults["instruction"]
        plan = _language_plan(instruction, args, registry)

    requested = [item.skill for item in plan.sequence]
    run_dir = _prepare_output(args, harness)
    seed = args.seed if args.seed is not None else int(demo.get("demo", {}).get("random_seed", 20260730))
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        registry, resolved, environment = _preflight(
            harness, skills_path, registry, plan, record=args.record
        )
    except Exception as exc:
        (run_dir / "preflight_failure.json").write_text(
            json.dumps({
                "status": "preflight_failure",
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "normalized_skill_sequence": requested,
            }, indent=2),
            encoding="utf-8",
        )
        raise
    transition_registry = _transition_registry(transitions_path, requested)

    import yaml
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(harness, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "normalized_task_plan.json").write_text(
        json.dumps({
            "instruction": instruction,
            "language_parsing_bypassed": not bool(args.instruction or (not args.skills and args.mode != "smoke")),
            "seed": seed,
            "sequence": requested,
        }, indent=2),
        encoding="utf-8",
    )
    (run_dir / "asset_resolution.json").write_text(
        json.dumps(resolved, indent=2), encoding="utf-8"
    )
    (run_dir / "environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )

    render = bool(args.render or (not args.headless and args.mode == "full"))
    if args.record:
        os.environ["HUMASKILL_RECORD"] = "1"
    else:
        os.environ.pop("HUMASKILL_RECORD", None)
    print("Original instruction:", instruction or "(offline task plan)")
    print("Normalized sequence:", " -> ".join(requested))
    print(f"Starting real Unitree G1 MuJoCo execution ({len(requested)} action(s)); viewer={render}")

    from execution_runtime.orchestrator import HarnessOrchestrator
    from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
    from execution_runtime.tracker.registry import TrackerRegistry

    tracker_registry = TrackerRegistry.from_config(harness, repo_root=REPO_ROOT)
    routing = harness.get("tracker_routing", {}) or {}
    route_profiles = (
        tracker_registry.enabled_trackers()
        if routing.get("enabled") and routing.get("mode") != "single"
        else [tracker_registry.get(tracker_registry.default_tracker_id)]
    )
    runner = None
    if harness.get("gmt") and any(profile.adapter_type == "gmt" for profile in route_profiles):
        runner = GMTTrackingRunner(
            gmt_root=harness["gmt"]["root"],
            robot=harness["gmt"].get("robot", "g1"),
            device=harness["gmt"].get("device", "auto"),
            model_path=harness["gmt"]["model_path"],
            policy_path=harness["gmt"]["policy_path"],
            fall_config=harness.get("fall_detection"),
            render=render,
        )
    orchestrator = HarnessOrchestrator(
        runner=runner,
        skill_registry=registry,
        transition_registry=transition_registry,
        motion_adapter=None,
        config=harness,
    )
    try:
        try:
            results = orchestrator.execute(plan)
            selections = list(orchestrator.asset_selections)
        except Exception as exc:
            (run_dir / "demo_failure.json").write_text(
                json.dumps({
                    "status": "failure",
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "normalized_skill_sequence": requested,
                }, indent=2),
                encoding="utf-8",
            )
            raise
    finally:
        orchestrator.close()

    summary = _summarise(instruction, requested, resolved, results, selections)
    summary["output_directory"] = str(run_dir)
    summary["recording_requested"] = bool(args.record)
    if args.record:
        from demo.render_review_video import render_review_video

        continuous_video = render_review_video(
            summary, run_dir / "choreo_continuous_demo.mp4"
        )
        summary["continuous_video_path"] = str(continuous_video)
    (run_dir / "demo_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _print_dashboard(summary)
    return 0 if summary["status"] == "success" else 1


def main() -> None:
    args = _parser().parse_args()
    os.chdir(REPO_ROOT)
    try:
        raise SystemExit(run(args))
    except DemoError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
