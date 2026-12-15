"""Download the OpenHE G1 retargeted motion dataset."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.qpos.openhe_g1_onboardbench import (  # noqa: E402
    OPENHE_DATASET_REVISION,
    download_openhe_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        default="external_assets/motion_sources/openhe_g1/raw",
    )
    parser.add_argument("--revision", default=OPENHE_DATASET_REVISION)
    args = parser.parse_args()
    path = download_openhe_dataset(raw_root=args.raw_root, revision=args.revision)
    print(path)


if __name__ == "__main__":
    main()
