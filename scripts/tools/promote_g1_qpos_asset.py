"""CLI for controlled promotion of runtime-valid native G1 qpos assets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.qpos.g1_qpos_promotion import promote_g1_qpos_asset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pending-asset", required=True)
    parser.add_argument("--review-spec", required=True)
    parser.add_argument("--approved-root", required=True)
    parser.add_argument("--registry-config", required=True)
    parser.add_argument("--output-dir", default="outputs/g1_qpos_promotion")
    parser.add_argument("--report", default=None)
    parser.add_argument("--callable-config", default="configs/skills.yaml")
    parser.add_argument("--planner-config", default="configs/skills.yaml")
    parser.add_argument("--allow-action-id-reuse", action="store_true")
    parser.add_argument("--validate-retrieval", action="store_true")
    args = parser.parse_args()

    report = promote_g1_qpos_asset(
        pending_asset_dir=args.pending_asset,
        review_spec_path=args.review_spec,
        approved_root=args.approved_root,
        registry_config_path=args.registry_config,
        output_dir=args.output_dir,
        report_path=args.report,
        callable_config_path=args.callable_config,
        planner_config_path=args.planner_config,
        allow_action_id_reuse=args.allow_action_id_reuse,
        validate_retrieval=args.validate_retrieval,
    )
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
