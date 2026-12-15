"""Backfill deterministic motion_profile and quality fields into Skill metadata."""
from __future__ import annotations

import argparse
from fnmatch import fnmatch
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.motion_profile import extract_motion_profile_and_quality  # noqa: E402
from source_adapter.skill import load_skill  # noqa: E402


def _discover_assets(skill_root: str | Path) -> Iterable[Path]:
    root = Path(skill_root)
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.iterdir()
        if path.is_dir()
        and (path / "metadata.yaml").exists()
        and (path / "qpos.npy").exists()
        and (path / "qvel.npy").exists()
        and (path / "features.npz").exists()
        and (path / "tracker_audit.json").exists()
    )


def _matches(path: Path, patterns: List[str]) -> bool:
    if not patterns:
        return True
    return any(
        fnmatch(path.name, pattern) or fnmatch(path.as_posix(), pattern)
        for pattern in patterns
    )


def _is_uncertain(profile: Dict[str, Any]) -> bool:
    return any(
        profile.get(key) in {None, "unknown"}
        for key in (
            "entry_contact_mode",
            "exit_contact_mode",
            "entry_support_foot",
            "exit_support_foot",
            "start_mode",
            "end_mode",
        )
    )


def backfill_skill_profiles(
    *,
    skill_root: str | Path,
    apply: bool = False,
    include: str | None = None,
    exclude: str | None = None,
) -> Dict[str, Any]:
    include_patterns = [item.strip() for item in str(include or "").split(",") if item.strip()]
    exclude_patterns = [item.strip() for item in str(exclude or "").split(",") if item.strip()]
    rows: List[Dict[str, Any]] = []
    counts = {"updated": 0, "skipped": 0, "uncertain": 0, "failed": 0}
    for entry_dir in _discover_assets(skill_root):
        if not _matches(entry_dir, include_patterns):
            continue
        if exclude_patterns and _matches(entry_dir, exclude_patterns):
            continue
        metadata_path = entry_dir / "metadata.yaml"
        try:
            before = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
            motion = load_skill(str(Path(skill_root)), entry_dir.name)
            profile, quality = extract_motion_profile_and_quality(motion)
            after = dict(before)
            after["motion_profile"] = profile
            after["quality"] = quality
            changed = json.dumps(before, sort_keys=True) != json.dumps(after, sort_keys=True)
            uncertain = _is_uncertain(profile)
            if apply and changed:
                metadata_path.write_text(
                    yaml.safe_dump(after, sort_keys=False),
                    encoding="utf-8",
                )
            counts["updated" if changed else "skipped"] += 1
            if uncertain:
                counts["uncertain"] += 1
            rows.append(
                {
                    "asset_id": entry_dir.name,
                    "status": "updated" if changed else "skipped",
                    "uncertain": uncertain,
                    "metadata_path": str(metadata_path),
                }
            )
        except Exception as exc:  # noqa: BLE001
            counts["failed"] += 1
            rows.append(
                {
                    "asset_id": entry_dir.name,
                    "status": "failed",
                    "error": str(exc),
                    "metadata_path": str(metadata_path),
                }
            )
    return {
        "skill_root": str(skill_root),
        "apply": bool(apply),
        "counts": counts,
        "assets": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill-root", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--include", default=None)
    parser.add_argument("--exclude", default=None)
    args = parser.parse_args()

    summary = backfill_skill_profiles(
        skill_root=args.skill_root,
        apply=bool(args.apply and not args.dry_run),
        include=args.include,
        exclude=args.exclude,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
