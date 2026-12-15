"""CLI for the middle-layer asset onboarding agent.

Default (no flags): scan the intake dir and print a dry-run classification +
config draft for each new motion file (no LLM call, no writes, no file move).
`--llm-live` authors the config with the same LLM API the top-level TaskPlan
uses. `--execute` runs the full convert -> Validation Gate -> register -> move
pipeline (real GMT/MuJoCo).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.onboarding.onboarding_agent import OnboardingAgent


def _onboard_rl(args) -> None:
    if not args.source_config:
        raise SystemExit("--source-config is required for --source-type rl")
    from source_adapter.rl.rl_policy_rollout import RLRolloutSourceConfig

    config = RLRolloutSourceConfig.from_yaml(args.source_config)
    from task_plan.skill_registry import SkillRegistry

    registry = SkillRegistry.from_yaml(REPO_ROOT / "configs" / "skills.yaml")
    if registry.has(config.skill_name):
        asset_id = registry.get(config.skill_name).asset_id
        formal = REPO_ROOT / "assets" / "actions" / "skills" / str(asset_id) / "metadata.yaml"
        if asset_id and formal.is_file():
            print(json.dumps({
                "source_type": "rl",
                "status": "reused",
                "action_id": config.skill_name,
                "asset_id": asset_id,
                "path": str(formal.parent),
            }, indent=2))
            return
    if not args.execute:
        print(json.dumps({
            "source_type": "rl",
            "status": "ready",
            "action_id": config.skill_name,
            "config": args.source_config,
            "output": str(Path(args.pending_root) / config.skill_name),
        }, indent=2))
        return
    subprocess.check_call(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "rollout_rl_policy_to_skill.py"),
            "--config",
            args.source_config,
            "--output",
            args.pending_root,
        ],
        cwd=str(REPO_ROOT),
    )


def _onboard_diffusion(args) -> None:
    if not args.source_config:
        raise SystemExit("--source-config is required for --source-type diffusion")
    from source_adapter.onboarding.diffusion_onboarding import run_diffusion_source_onboarding

    result = run_diffusion_source_onboarding(
        args.source_config,
        sample_output_path=args.sample_output,
        run_tracker_audit=args.execute and not args.no_gmt,
    )
    print(json.dumps(result.to_dict(), indent=2, default=str))


def _build_planner(args):
    if not args.llm_live:
        return None
    from task_plan.planner import RealLLMPlanner

    return RealLLMPlanner(
        model=args.llm_model,
        api_key=args.llm_api_key,
        api_key_env=args.llm_api_key_env,
        dry_run=False,
        repo_root=REPO_ROOT,
        api_url=args.llm_api_url,
        api_version=args.llm_api_version,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="explicit motion files (default: scan --intake-dir)")
    parser.add_argument("--source-type", choices=["qpos", "rl", "diffusion"], default="qpos")
    parser.add_argument("--source-config", default=None, help="RL or Diffusion source YAML")
    parser.add_argument("--sample-output", default=None, help="optional Diffusion output to inspect")
    parser.add_argument("--pending-root", default="assets/actions/candidates/generated/pending")
    parser.add_argument("--intake-dir", default="incoming_motions")
    parser.add_argument("--execute", action="store_true",
                        help="run convert -> validation gate -> register -> move (real GMT)")
    parser.add_argument("--planner-visible", action="store_true",
                        help="also register the approved skill in the planner-facing generated config")
    parser.add_argument("--no-gmt", action="store_true",
                        help="skip the gate's GMT checks (structural only; not a real validation)")
    parser.add_argument("--llm-live", action="store_true",
                        help="author the config with the external LLM (same API as the task planner)")
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--llm-api-key", default=None)
    parser.add_argument("--llm-api-key-env", default="ANTHROPIC_API_KEY")
    parser.add_argument("--llm-api-url", default=None)
    parser.add_argument("--llm-api-version", default=None)
    args = parser.parse_args()

    if args.source_type == "rl":
        _onboard_rl(args)
        return
    if args.source_type == "diffusion":
        _onboard_diffusion(args)
        return

    agent = OnboardingAgent(
        intake_dir=args.intake_dir,
        pending_root=args.pending_root,
        repo_root=REPO_ROOT,
        planner=_build_planner(args),
        run_gmt_checks=not args.no_gmt,
        planner_visible=args.planner_visible,
    )

    if args.paths:
        results = [agent.onboard(p, execute=args.execute) for p in args.paths]
    else:
        results = agent.onboard_all(execute=args.execute)

    if not results:
        print(f"No new motion assets found in {args.intake_dir}/")
        return
    for result in results:
        print(json.dumps(result.to_dict(), indent=2, default=str))
        print(f"-> {result.canonical_name}: {result.status}"
              + (f" ({result.failure_reason})" if result.failure_reason else ""))


if __name__ == "__main__":
    main()
