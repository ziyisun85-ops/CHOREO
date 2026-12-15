"""Batch entry point: invoke SourceAdapterAgent only; do no motion I/O here."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.agent import SourceAdapterAgent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("resources", nargs="+", help="kind:path, where kind is auto or history")
    parser.add_argument("--no-execute", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--start-after")
    parser.add_argument("--smplx-device", choices=("auto", "cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    agent = SourceAdapterAgent(
        repo_root=REPO_ROOT,
        conversion_workers=args.workers,
        smplx_device=args.smplx_device,
    )
    counts: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    registered: list[str] = []
    started = time.time()
    for item in args.resources:
        kind, separator, raw_path = item.partition(":")
        if not separator:
            kind, raw_path = "auto", item
        result = agent.adapt(
            kind,
            path=raw_path,
            execute=not args.no_execute,
            force=True,
            preserve_source=True,
            start_after=args.start_after,
        )
        rows = result if isinstance(result, list) else [result]
        for row in rows:
            counts[str(row.status)] += 1
            sources[str(row.source_type)] += 1
            if row.library_entry:
                registered.append(str(row.library_entry))
        print(
            json.dumps(
                {
                    "resource": raw_path,
                    "kind": kind,
                    "processed": len(rows),
                    "status": dict(Counter(str(row.status) for row in rows)),
                }
            ),
            flush=True,
        )
    print(
        json.dumps(
            {
                "processed": sum(counts.values()),
                "status": dict(counts),
                "source_types": dict(sources),
                "registered_asset_ids": registered,
                "elapsed_sec": round(time.time() - started, 3),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
