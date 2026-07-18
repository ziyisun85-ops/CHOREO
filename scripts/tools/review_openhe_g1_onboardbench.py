"""Review OpenHE G1 onboarding benchmark results."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.qpos.openhe_g1_onboardbench import (  # noqa: E402
    replay_benchmark_review,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-report", required=True)
    parser.add_argument("--include", default="passed,failed")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--pause", action="store_true")
    args = parser.parse_args()

    result = replay_benchmark_review(
        benchmark_report=args.benchmark_report,
        include=tuple(item.strip() for item in args.include.split(",") if item.strip()),
        render=args.render,
        pause=args.pause,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
