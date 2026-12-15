"""Intake folder discovery + reversible file lifecycle for asset onboarding.

New motion files are dropped into the intake dir (default `incoming_motions/`).
After a confirmed onboard the source file is MOVED (never deleted) into
`<intake>/processed/<name>/`; failures move it into `<intake>/rejected/<name>/`.
Both carry an `onboarding_report.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional

from source_adapter.onboarding.asset_inspector import SUFFIX_SOURCE_TYPE

MOTION_SUFFIXES = set(SUFFIX_SOURCE_TYPE.keys())
_RESERVED = {"processed", "rejected"}


def discover(intake_dir: str | Path, repo_root: Optional[str | Path] = None) -> List[Path]:
    """List unregistered motion files directly under the intake dir."""
    root = Path(intake_dir)
    if not root.exists():
        return []
    found: List[Path] = []
    for p in sorted(root.iterdir()):
        if p.is_dir() or p.suffix.lower() not in MOTION_SUFFIXES:
            continue
        if p.parent.name in _RESERVED:
            continue
        if repo_root is not None and _already_registered(p, Path(repo_root)):
            continue
        found.append(p)
    return found


def _already_registered(path: Path, repo_root: Path) -> bool:
    name = path.stem.lower()
    library = repo_root / "assets/actions/skills"
    if (library / name / "metadata.yaml").exists():
        return True
    if (library / "generated" / name / "metadata.yaml").exists():
        return True
    return False


def mark_processed(path: str | Path, intake_dir: str | Path, report: Dict[str, Any]) -> Path:
    return _move_with_report(path, Path(intake_dir) / "processed", report)


def mark_rejected(path: str | Path, intake_dir: str | Path, report: Dict[str, Any]) -> Path:
    return _move_with_report(path, Path(intake_dir) / "rejected", report)


def write_report(target_dir: str | Path, report: Dict[str, Any]) -> Path:
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    out = target / "onboarding_report.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return out


def _move_with_report(path: str | Path, dest_root: Path, report: Dict[str, Any]) -> Path:
    src = Path(path)
    target_dir = dest_root / src.stem
    target_dir.mkdir(parents=True, exist_ok=True)
    if src.exists():
        dest = target_dir / src.name
        if dest.exists():
            dest.unlink()
        shutil.move(str(src), str(dest))
    write_report(target_dir, report)
    return target_dir
