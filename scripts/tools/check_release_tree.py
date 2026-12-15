#!/usr/bin/env python3
"""Pre-publication check of the CHOREO public release tree.

Exits 1 if the tree contains any of:

1. a withheld motion payload: a ``withheld_files`` entry of a
   ``distribution: withheld`` record in assets/actions/release_manifest.json,
   at assets/actions/skills/<asset_id>/<relative path>;
2. a model-weight file (*.pt, *.pth, *.onnx, *.ckpt, *.safetensors);
3. a file larger than 50 MB (50,000,000 bytes), which also covers GitHub's
   50 MiB warning threshold;
4. a local LLM credentials file (configs/local_llm_credentials.py, or a file
   with that name anywhere).

Weight files are flagged everywhere, including paths that .gitignore covers.
This tree is not a git checkout, so .gitignore protects nothing when the
directory is copied, archived or uploaded, and the release ships no tracker or
policy weights (assets/trackers/*/README.md). To ship one deliberately, add its
reviewed relative path to ALLOWED_WEIGHT_FILES.

AppleDouble ``._*`` files are skipped and counted. ``.git`` directories are not
scanned; check history separately. Symbolic links are checked by name and path
but never followed, and they are listed as notes. Payloads are matched by path,
not by content: the check hashes nothing, so a renamed copy is not detected.

Exit status: 0 clean, 1 problems found, 2 the check could not run or some
entries could not be read.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "assets/actions/release_manifest.json"
SKILLS = "assets/actions/skills"
WEIGHT_SUFFIXES = (".pt", ".pth", ".onnx", ".ckpt", ".safetensors")
CREDENTIALS_NAME = "local_llm_credentials.py"
CACHE_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
ALLOWED_WEIGHT_FILES: frozenset[str] = frozenset()
MB = 1000 * 1000


def withheld_paths(root: Path) -> set[str]:
    """Repository-relative paths of every withheld payload file in the manifest."""
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    return {
        f"{SKILLS}/{record['asset_id']}/{Path(relpath).as_posix()}"
        for record in manifest["assets"]
        if record.get("distribution") == "withheld"
        for relpath in dict(record.get("withheld_files") or {})
    }


def scan(root: Path, max_bytes: int, withheld: set[str]) -> dict:
    problems: dict[str, list[str]] = {
        "withheld payload files": [],
        "model-weight files": [],
        f"files larger than {max_bytes / MB:g} MB": [],
        "LLM credentials files": [],
    }
    withheld_key, weight_key, large_key, credentials_key = problems
    stats = {"files": 0, "directories": 0, "appledouble": 0, "git": 0}
    symlinks: list[str] = []
    caches: list[str] = []
    errors: list[str] = []
    stack = [root]
    while stack:
        directory = stack.pop()
        try:
            entries = list(os.scandir(directory))
        except OSError as exc:
            errors.append(f"{directory}: {exc}")
            continue
        for entry in entries:
            if entry.name.startswith("._"):
                stats["appledouble"] += 1
                continue
            relpath = Path(entry.path).relative_to(root).as_posix()
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name == ".git":
                        stats["git"] += 1
                        continue
                    if entry.name in CACHE_DIRS:
                        caches.append(relpath)
                    stats["directories"] += 1
                    stack.append(Path(entry.path))
                    continue
                stats["files"] += 1
                if entry.is_symlink():
                    symlinks.append(f"{relpath} -> {os.readlink(entry.path)}")
                if relpath in withheld:
                    problems[withheld_key].append(relpath)
                if (
                    entry.name.lower().endswith(WEIGHT_SUFFIXES)
                    and relpath not in ALLOWED_WEIGHT_FILES
                ):
                    problems[weight_key].append(relpath)
                if entry.name == CREDENTIALS_NAME:
                    problems[credentials_key].append(relpath)
                size = entry.stat(follow_symlinks=False).st_size
                if size > max_bytes:
                    problems[large_key].append(f"{relpath} ({size:,} bytes)")
            except OSError as exc:
                errors.append(f"{relpath}: {exc}")
    return {
        "problems": problems,
        "stats": stats,
        "symlinks": symlinks,
        "caches": caches,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="release tree to check (default: this checkout)"
    )
    parser.add_argument(
        "--max-mb", type=float, default=50.0, help="largest allowed file size in MB (10**6 bytes)"
    )
    parser.add_argument("--limit", type=int, default=20, help="paths to print per category")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        print(f"check_release_tree: not a directory: {root}", file=sys.stderr)
        return 2
    started = time.perf_counter()
    try:
        withheld = withheld_paths(root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"check_release_tree: cannot read {root / MANIFEST}: {exc}", file=sys.stderr)
        return 2
    report = scan(root, int(args.max_mb * MB), withheld)
    stats = report["stats"]
    print(f"CHOREO release tree check: {root}")
    print(
        f"  scanned {stats['files']:,} files in {stats['directories']:,} directories "
        f"in {time.perf_counter() - started:.1f} s; skipped {stats['appledouble']:,} "
        f"AppleDouble ._* entries and {stats['git']} .git directories"
    )
    print(f"  {len(withheld):,} withheld payload paths listed in {MANIFEST}")
    failed = False
    for label, paths in report["problems"].items():
        print(f"  {label}: {len(paths)}")
        failed |= bool(paths)
        for path in sorted(paths)[: args.limit]:
            print(f"    {path}")
        if len(paths) > args.limit:
            print(f"    ... {len(paths) - args.limit} more")
    for label, paths in (
        ("symbolic links, not followed", report["symlinks"]),
        ("cache directories, ignored by .gitignore; remove before archiving", report["caches"]),
    ):
        if paths:
            print(f"  note: {len(paths)} {label}")
            for path in sorted(paths)[: args.limit]:
                print(f"    {path}")
    if report["errors"]:
        print(f"  {len(report['errors'])} entries could not be read; the check is incomplete:")
        for error in report["errors"][: args.limit]:
            print(f"    {error}")
    if failed:
        print("RESULT: FAIL")
        return 1
    if report["errors"]:
        print("RESULT: INCOMPLETE")
        return 2
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
