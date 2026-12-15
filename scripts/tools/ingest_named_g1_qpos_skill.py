"""CLI for named native G1 qpos ingestion."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.qpos.g1_qpos_named_ingestion import (  # noqa: E402
    run_named_g1_qpos_ingestion,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--action-id", required=True)
    parser.add_argument("--display-name", required=True)
    parser.add_argument("--aliases", default="")
    parser.add_argument("--semantic-type", required=True, choices=["skill", "bridge", "recovery"])
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--timestamps", default=None)
    parser.add_argument("--description", default=None)
    parser.add_argument("--semantic-display-name", default=None)
    parser.add_argument("--semantic-variant-tags", default="")
    parser.add_argument("--semantic-review-status", choices=["unreviewed", "human_verified"], default=None)
    parser.add_argument("--side", default=None)
    parser.add_argument("--direction", default=None)
    parser.add_argument("--entry-metadata", default=None)
    parser.add_argument("--exit-metadata", default=None)
    parser.add_argument("--reviewer-note", default=None)
    parser.add_argument("--pending-root", default="assets/actions/candidates/generated/pending")
    parser.add_argument("--approved-root", default="assets/actions/candidates/generated/approved")
    parser.add_argument("--registry-config", default="configs/harness.yaml")
    parser.add_argument("--output-dir", default="outputs/g1_qpos_named_ingestion")
    parser.add_argument("--admission-output-dir", default="outputs/g1_qpos_validation")
    parser.add_argument("--callable-config", default="configs/skills.yaml")
    parser.add_argument("--planner-config", default="configs/skills.yaml")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--override", action="store_true")
    parser.add_argument("--validate-runtime", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--validate-retrieval", action="store_true")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    report = run_named_g1_qpos_ingestion(
        input_path=args.input,
        action_id=args.action_id,
        display_name=args.display_name,
        aliases=args.aliases,
        semantic_type=args.semantic_type,
        fps=args.fps,
        timestamps=args.timestamps,
        description=args.description,
        human_semantic=(
            {
                "display_name": args.semantic_display_name,
                "variant_tags": args.semantic_variant_tags,
                "review_status": args.semantic_review_status,
            }
            if args.semantic_display_name or args.semantic_variant_tags or args.semantic_review_status
            else None
        ),
        side=args.side,
        direction=args.direction,
        entry_metadata=args.entry_metadata,
        exit_metadata=args.exit_metadata,
        reviewer_note=args.reviewer_note,
        pending_root=args.pending_root,
        approved_root=args.approved_root,
        registry_config_path=args.registry_config,
        output_dir=args.output_dir,
        admission_output_dir=args.admission_output_dir,
        callable_config_path=args.callable_config,
        planner_config_path=args.planner_config,
        apply=args.apply,
        override=args.override,
        validate_runtime=args.validate_runtime,
        validate_retrieval=args.validate_retrieval,
        render=args.render,
    )
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
