import argparse
import json
from pathlib import Path
import sys

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
from execution_runtime.tracker.registry import TrackerRegistry, configure_tracker_selection, tracker_catalog
from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.skill_resolver import SkillResolver
from execution_runtime.trajectory_generation import TrajectoryGenerationError
from execution_runtime.transition.registry import TransitionRegistry
from task_plan.skill_plan import parse_task_sequence
from task_plan.skill_registry import SkillRegistry


def load_harness_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/harness.yaml")
    parser.add_argument("--tracker", help="auto = paper Eq.(2): one tracker per instruction chosen lexicographically from frozen validation evidence (pooled success, then mean MPJPE); risk_aware = legacy utility router with handoffs; a profile such as sonic_g1 pins the whole task; omit to use configured routing")
    parser.add_argument("--list-trackers", action="store_true", help="list Tracker profiles without executing a task")
    parser.add_argument("--check-trackers", action="store_true", help="check Tracker resources without loading policies or executing a task")
    parser.add_argument("--list-actions", action="store_true", help="list the shared mainline action catalog without executing a task")
    parser.add_argument("--sequence", default=None)
    parser.add_argument("--skills", default="configs/skills.yaml")
    parser.add_argument("--transitions", default="configs/transitions.yaml")
    parser.add_argument(
        "--motion-source",
        choices=["skill"],
        default="skill",
        help="Skill runtime source.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="show the live split-screen viewer (reference | tracker); "
        "also enabled by setting HUMASKILL_RENDER=1",
    )
    args = parser.parse_args()

    if args.list_actions:
        print(json.dumps(SkillRegistry.from_yaml(args.skills).catalog(), indent=2, ensure_ascii=False))
        return

    try:
        config = configure_tracker_selection(load_harness_config(args.config), args.tracker)
        if args.list_trackers or args.check_trackers:
            catalog = tracker_catalog(config, repo_root=REPO_ROOT, check_resources=args.check_trackers)
            print(json.dumps(catalog, indent=2))
            if args.check_trackers and not catalog["resources_ready"]:
                raise SystemExit(1)
            return
    except (KeyError, ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    config.setdefault("skill", {})
    config["skill"]["enabled"] = True
    sequence_path = args.sequence or config["sequence"]["default_task"]
    skill_plan = parse_task_sequence(sequence_path)
    skill_registry = SkillRegistry.from_yaml(args.skills)
    skill_registry.validate(skill_plan)
    transition_registry = TransitionRegistry.from_yaml(args.transitions)
    resolver = SkillResolver(
        library_root=config["skill"].get("library_root", "assets/actions/skills")
    )
    resolver.ensure_available(
        skill_registry=skill_registry,
        skill_plan=skill_plan,
        transition_registry=transition_registry,
        config=config,
    )

    tracker_registry = TrackerRegistry.from_config(config, repo_root=REPO_ROOT)
    routing = config.get("tracker_routing", {}) or {}
    route_profiles = (
        tracker_registry.enabled_trackers()
        if routing.get("enabled") and routing.get("mode") != "single"
        else [tracker_registry.get(tracker_registry.default_tracker_id)]
    )
    runner = None
    if config.get("gmt") and any(profile.adapter_type == "gmt" for profile in route_profiles):
        runner = GMTTrackingRunner(
            gmt_root=config["gmt"]["root"],
            robot=config["gmt"].get("robot", "g1"),
            device=config["gmt"].get("device", "auto"),
            model_path=config["gmt"].get("model_path"),
            policy_path=config["gmt"].get("policy_path"),
            fall_config=config.get("fall_detection"),
            render=True if args.render else None,
        )
    orchestrator = HarnessOrchestrator(
        runner=runner,
        skill_registry=skill_registry,
        transition_registry=transition_registry,
        motion_adapter=None,
        config=config,
    )
    try:
        try:
            results = orchestrator.execute(skill_plan)
        except TrajectoryGenerationError as exc:
            print(f"trajectory generation failed: {exc}")
            raise SystemExit(1)
    finally:
        orchestrator.close()

    for result in results:
        print(
            result.segment_id,
            "success=",
            result.success,
            "failed_reason=",
            result.failed_reason,
        )
    if not all(result.success for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
