"""Small shared runner for architecture-level validation groups."""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys
from typing import Iterable, Sequence


def _snapshot(paths: Iterable[Path]) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for root in paths:
        if not root.exists():
            continue
        files = [root] if root.is_file() else sorted(path for path in root.rglob("*") if path.is_file())
        for path in files:
            snapshot[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snapshot


def run_group(repo_root: Path, scripts: Sequence[Sequence[str]], protected: Iterable[Path]) -> None:
    before = _snapshot(protected)
    for command in scripts:
        full_command = [sys.executable, *command]
        print("+", subprocess.list2cmdline(full_command), flush=True)
        subprocess.check_call(full_command, cwd=str(repo_root))
    after = _snapshot(protected)
    if before != after:
        changed = sorted(set(before) ^ set(after) | {key for key in before.keys() & after.keys() if before[key] != after[key]})
        raise AssertionError("validation modified protected project assets: " + ", ".join(changed))
