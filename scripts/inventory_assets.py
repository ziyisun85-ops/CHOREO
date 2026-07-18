"""Inventory and classify local project assets for cleanup.

Read-only scan. Writes:
- outputs/project_cleanup/file_inventory.csv   (per asset unit)
- outputs/project_cleanup/large_files.csv      (files > threshold)
- outputs/project_cleanup/delete_candidates.csv (safe-to-delete junk)

Classification: KEEP / ARCHIVE / DELETE. The script does NOT move or delete
anything; it only proposes. Actual archive/delete is performed separately and
recorded in cleanup_plan.md / delete_approval.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
OUT_DIR = REPO_ROOT / "outputs" / "project_cleanup"
LARGE_FILE_THRESHOLD = 5 * 1024 * 1024  # 5 MB

EXCLUDE_TOP = {".git"}


def dir_stats(path: Path) -> Tuple[int, int]:
    total = 0
    count = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
                count += 1
            except OSError:
                pass
    return total, count


def human(n: int) -> str:
    x = float(n)
    for unit in ["B", "KB", "MB", "GB"]:
        if x < 1024 or unit == "GB":
            return f"{x:.1f}{unit}"
        x /= 1024
    return f"{x:.1f}GB"


def tracked(path: Path) -> bool:
    rel = path.relative_to(REPO_ROOT).as_posix()
    try:
        out = subprocess.run(
            ["git", "ls-files", "--error-unmatch", rel],
            cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out.returncode == 0
    except Exception:
        return False


# Explicit classification rules for notable paths (relative posix prefixes).
KEEP_DIRS = {
    "assets/actions/skills", "assets/actions/candidates/semantic", "configs", "scripts",
    "task_plan", "source_adapter", "execution_runtime", "assets", "docs",
    "memory", "archive",
}
KEEP_FILE_SUFFIXES = {".md", ".yaml", ".yml", ".py", ".txt", ".json", ".cfg", ".toml"}


def classify(rel: str, is_dir: bool) -> Tuple[str, str]:
    name = rel.split("/")[-1]
    # DELETE: regenerable caches
    if name == "__pycache__" or rel.endswith("__pycache__"):
        return "DELETE", "Python bytecode cache; regenerated automatically."
    if name in {".pytest_cache", ".ipynb_checkpoints"}:
        return "DELETE", "Test/notebook cache; regenerable."
    # ARCHIVE: local scaffolding / heavy regenerable evidence
    if name in {
        "claude_choreo_project_summary_architecture_prompt.md",
        "claude_code_choreo_docs_prompt.md",
        "claude_external_motion_source_discovery_prompt.md",
    }:
        return "ARCHIVE", "Local prompt scaffolding (gitignored); kept for traceability."
    if rel == "external/motion_sources/diffusion_models/mdm/venv":
        return "ARCHIVE-CANDIDATE", "MDM venv; not needed for CHOREO validation/demos. Deferred (MDM-preservation)."
    if rel.endswith("humanml_enc_512_50steps/opt000750000.pt"):
        return "ARCHIVE-CANDIDATE", "MDM optimizer state; not referenced by any config/script. Deferred (MDM-preservation)."
    # KEEP everything else
    top = rel.split("/")[0]
    if top in KEEP_DIRS:
        return "KEEP", f"Part of '{top}/' (required asset/code/report)."
    if rel.startswith("external/"):
        return "KEEP", "Raw/downloaded source (datasets / MDM assets)."
    if not is_dir and Path(name).suffix.lower() in KEEP_FILE_SUFFIXES:
        return "KEEP", "Project document / config / source."
    return "KEEP", "Retained by default (conservative)."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, str]] = []

    # Top-level units (files individually; dirs summarized).
    for entry in sorted(REPO_ROOT.iterdir(), key=lambda p: p.name):
        if entry.name in EXCLUDE_TOP:
            continue
        rel = entry.relative_to(REPO_ROOT).as_posix()
        if entry.is_dir():
            size, count = dir_stats(entry)
            cls, reason = classify(rel, True)
            rows.append({
                "path": rel + "/", "type": "dir", "size_bytes": str(size),
                "size_human": human(size), "file_count": str(count),
                "git_tracked": "mixed", "classification": cls, "reason": reason,
            })
        else:
            size = entry.stat().st_size
            cls, reason = classify(rel, False)
            rows.append({
                "path": rel, "type": "file", "size_bytes": str(size),
                "size_human": human(size), "file_count": "1",
                "git_tracked": "yes" if tracked(entry) else "no",
                "classification": cls, "reason": reason,
            })

    # Expand notable nested dirs for clarity.
    for sub in [
        "external/motion_sources/datasets",
        "external/motion_sources/diffusion_models/mdm/checkpoints",
        "external/motion_sources/diffusion_models/mdm/clip_cache",
        "external/motion_sources/diffusion_models/mdm/venv",
        "external/motion_sources/diffusion_models/mdm/repo",
        "external/motion_sources/diffusion_models/mdm/generated",
    ]:
        p = REPO_ROOT / sub
        if p.exists():
            size, count = dir_stats(p)
            cls, reason = classify(sub, True)
            rows.append({
                "path": sub + "/", "type": "dir", "size_bytes": str(size),
                "size_human": human(size), "file_count": str(count),
                "git_tracked": "no", "classification": cls, "reason": reason,
            })
    for sub in sorted((REPO_ROOT / "outputs").iterdir()):
        if sub.is_dir():
            size, count = dir_stats(sub)
            rel = sub.relative_to(REPO_ROOT).as_posix()
            rows.append({
                "path": rel + "/", "type": "dir", "size_bytes": str(size),
                "size_human": human(size), "file_count": str(count),
                "git_tracked": "mixed", "classification": "KEEP",
                "reason": "Generated report/manifest/index (reproducibility).",
            })

    inv_cols = ["path", "type", "size_bytes", "size_human", "file_count",
                "git_tracked", "classification", "reason"]
    with (OUT_DIR / "file_inventory.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=inv_cols)
        w.writeheader()
        w.writerows(rows)

    # Large files
    large: List[Dict[str, str]] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        if ".git" in Path(root).parts:
            continue
        for fn in files:
            fp = Path(root) / fn
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            if sz >= LARGE_FILE_THRESHOLD:
                rel = fp.relative_to(REPO_ROOT).as_posix()
                cls, reason = classify(rel, False)
                large.append({
                    "path": rel, "size_bytes": str(sz), "size_human": human(sz),
                    "classification": cls, "reason": reason,
                })
    large.sort(key=lambda r: -int(r["size_bytes"]))
    with (OUT_DIR / "large_files.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "size_bytes", "size_human", "classification", "reason"])
        w.writeheader()
        w.writerows(large)

    # Delete candidates (caches only)
    delete_rows: List[Dict[str, str]] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        if ".git" in Path(root).parts:
            continue
        for d in list(dirs):
            if d == "__pycache__":
                p = Path(root) / d
                size, count = dir_stats(p)
                delete_rows.append({
                    "path": p.relative_to(REPO_ROOT).as_posix() + "/",
                    "size_human": human(size), "file_count": str(count),
                    "classification": "DELETE",
                    "reason": "Python bytecode cache; regenerable; not tracked.",
                })
    delete_rows.sort(key=lambda r: r["path"])
    with (OUT_DIR / "delete_candidates.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "size_human", "file_count", "classification", "reason"])
        w.writeheader()
        w.writerows(delete_rows)

    from task_plan.skill_registry import SkillRegistry

    registry = SkillRegistry.from_yaml(REPO_ROOT / "configs" / "skills.yaml")
    domain_inventory = {
        "actions": {
            action_id: {
                "planner_visible": spec.planner_visible,
                "alias_of": spec.alias_of,
                "sources": spec.source_candidates(),
            }
            for action_id, spec in sorted(registry.skills.items())
        },
        "assets": sorted(path.parent.name for path in (REPO_ROOT / "assets/actions/skills").glob("*/metadata.yaml")),
        "robots": sorted(path.parent.name for path in (REPO_ROOT / "assets/robots").glob("*/metadata.yaml")),
        "trackers": sorted(path.parent.name for path in (REPO_ROOT / "assets/trackers").glob("*/metadata.yaml")),
    }
    (OUT_DIR / "asset_inventory.json").write_text(
        json.dumps(domain_inventory, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    from collections import Counter
    cls_counts = Counter(r["classification"] for r in rows)
    print(f"inventory rows: {len(rows)}  large files: {len(large)}  pycache dirs: {len(delete_rows)}")
    print(f"classification (top-level units): {dict(cls_counts)}")
    print(f"wrote {(OUT_DIR / 'file_inventory.csv').relative_to(REPO_ROOT)}")
    print(f"wrote {(OUT_DIR / 'large_files.csv').relative_to(REPO_ROOT)}")
    print(f"wrote {(OUT_DIR / 'delete_candidates.csv').relative_to(REPO_ROOT)}")
    print(f"wrote {(OUT_DIR / 'asset_inventory.json').relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
