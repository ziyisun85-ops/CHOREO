"""Run the OpenHE G1 onboarding benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.qpos.openhe_g1_onboardbench import (  # noqa: E402
    OPENHE_DATASET_REVISION,
    run_openhe_g1_onboardbench,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", default="external_assets/motion_sources/openhe_g1/raw")
    parser.add_argument("--normalized-root", default="external_assets/motion_sources/openhe_g1/normalized_qpos")
    parser.add_argument("--output-root", default="outputs/openhe_g1_onboardbench")
    parser.add_argument("--approved-root", default="outputs/openhe_g1_onboardbench/approved_assets")
    parser.add_argument("--registry-config", default="outputs/openhe_g1_onboardbench/benchmark_registry/harness.yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--dataset-revision", default=OPENHE_DATASET_REVISION)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--validate-runtime", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--validate-retrieval", action="store_true")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    result = run_openhe_g1_onboardbench(
        raw_root=args.raw_root,
        normalized_root=args.normalized_root,
        output_root=args.output_root,
        approved_root=args.approved_root,
        registry_config_path=args.registry_config,
        apply=args.apply,
        validate_runtime=args.validate_runtime,
        validate_retrieval=args.validate_retrieval,
        render=args.render,
        limit=args.limit,
        manifest_path=args.manifest,
        dataset_revision=args.dataset_revision,
    )
    print(json.dumps(result.__dict__, indent=2))


if __name__ == "__main__":
    main()
