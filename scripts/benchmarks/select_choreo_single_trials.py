"""Select one truthful CHOREO record per task from preserved raw JSONL files."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("seed", "success"), required=True)
    parser.add_argument("--seed", type=int, default=20260726)
    args = parser.parse_args()

    grouped: dict[str, list[dict]] = defaultdict(list)
    source_rows = 0
    for source in args.sources:
        for line in source.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                grouped[row["task_id"]].append(row)
                source_rows += 1

    selected = []
    for task_id in sorted(grouped):
        rows = grouped[task_id]
        if args.mode == "seed":
            chosen = next((row for row in rows if row["seed"] == args.seed), None)
            if chosen is None:
                continue
        else:
            chosen = next((row for row in rows if row["e2e_success"]), rows[0])
        selected.append(chosen)

    assert len({row["task_id"] for row in selected}) == len(selected)
    if args.mode == "success":
        assert len(selected) == 500, f"expected 500 covered tasks, found {len(selected)}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in selected),
        encoding="utf-8",
    )
    os.replace(temporary, args.output)
    print(json.dumps({
        "mode": args.mode,
        "source_rows": source_rows,
        "selected_tasks": len(selected),
        "selected_successes": sum(bool(row["e2e_success"]) for row in selected),
        "output": str(args.output),
    }))


if __name__ == "__main__":
    main()
