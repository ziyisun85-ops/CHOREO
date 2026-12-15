"""One-command external motion source onboarding."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.onboarding.motion_source_onboarding import (  # noqa: E402
    run_motion_source_onboarding,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--skill-root", required=True)
    parser.add_argument("--report-root", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--validate-runtime", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--overwrite-policy", choices=["reject", "version", "replace"], default="reject")
    parser.add_argument("--include", default=None)
    parser.add_argument("--exclude", default=None)
    parser.add_argument("--builtin-adapter-registry", default="configs/source_onboarding_adapters.yaml")
    parser.add_argument("--generated-adapter-registry", default="configs/generated_source_onboarding_adapters.yaml")
    args = parser.parse_args()

    result = run_motion_source_onboarding(
        source_root=args.source_root,
        labels_path=args.labels,
        skill_root=args.skill_root,
        report_root=args.report_root,
        apply=args.apply,
        validate_runtime=args.validate_runtime,
        render=args.render,
        overwrite_policy=args.overwrite_policy,
        include=args.include,
        exclude=args.exclude,
        builtin_adapter_registry_path=args.builtin_adapter_registry,
        generated_adapter_registry_path=args.generated_adapter_registry,
    )
    print(
        json.dumps(
            {
                "summary_path": result.summary_path,
                "summary_csv_path": result.summary_csv_path,
                "summary_md_path": result.summary_md_path,
                "failed_clips_path": result.failed_clips_path,
                "per_clip_root": result.per_clip_root,
                "source_profile_path": result.source_profile_path,
                "adapter_decision_path": result.adapter_decision_path,
                "deepseek_plan_path": result.deepseek_plan_path,
                "skill_root": result.skill_root,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
