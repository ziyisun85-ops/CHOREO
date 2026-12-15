"""CLI for auto planner admission of native G1 qpos assets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.qpos.g1_qpos_auto_admission import run_auto_planner_admission  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--policy", default="configs/auto_admission/g1_qpos_policy.yaml")
    parser.add_argument("--pending-root", default="assets/actions/candidates/generated/pending")
    parser.add_argument("--approved-root", default="assets/actions/candidates/generated/approved")
    parser.add_argument("--registry-config", default="configs/harness.yaml")
    parser.add_argument("--output-dir", default="outputs/g1_qpos_auto_admission")
    parser.add_argument("--admission-output-dir", default="outputs/g1_qpos_validation")
    parser.add_argument("--callable-config", default="configs/skills.yaml")
    parser.add_argument("--planner-config", default="configs/skills.yaml")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-retrieval", action="store_true")
    args = parser.parse_args()

    report = run_auto_planner_admission(
        input_path=args.input,
        fps=args.fps,
        asset_id=args.asset_id,
        policy_path=args.policy,
        pending_root=args.pending_root,
        approved_root=args.approved_root,
        registry_config_path=args.registry_config,
        output_dir=args.output_dir,
        admission_output_dir=args.admission_output_dir,
        apply=args.apply,
        dry_run=args.dry_run,
        validate_retrieval=args.validate_retrieval,
        render=args.render,
        callable_config_path=args.callable_config,
        planner_config_path=args.planner_config,
    )
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
