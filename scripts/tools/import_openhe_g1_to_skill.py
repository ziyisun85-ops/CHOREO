"""Import OpenHE G1 joblib clips into a local Skill library."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.qpos.openhe_g1_import import (  # noqa: E402
    run_openhe_g1_import,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--skill-root", required=True)
    parser.add_argument("--report-root", required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-runtime", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include", default=None)
    parser.add_argument("--exclude", default=None)
    parser.add_argument("--overwrite-policy", choices=["reject", "version", "replace"], default="reject")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    result = run_openhe_g1_import(
        raw_root=args.raw_root,
        skill_root=args.skill_root,
        report_root=args.report_root,
        apply=args.apply,
        dry_run=args.dry_run,
        validate_runtime=args.validate_runtime,
        limit=args.limit,
        include=args.include,
        exclude=args.exclude,
        overwrite_policy=args.overwrite_policy,
        render=args.render,
        manifest_path=args.manifest,
    )
    print(
        json.dumps(
            {
                "summary_path": result.summary_path,
                "summary_csv_path": result.summary_csv_path,
                "summary_md_path": result.summary_md_path,
                "failed_clips_path": result.failed_clips_path,
                "per_clip_root": result.per_clip_root,
                "skill_root": result.skill_root,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
