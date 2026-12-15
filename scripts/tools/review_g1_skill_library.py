"""Serve the current G1 library review page with existing trace evidence only."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-root", type=Path, default=ROOT / "assets/actions/skills")
    parser.add_argument("--state-dir", type=Path, default=ROOT / "outputs/g1_skill_review_current_v1")
    parser.add_argument("--evidence-root", type=Path, default=ROOT / "outputs/canonical_human_cycle_parallel_full_20261004_v1/merged")
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "4"
    os.environ.setdefault("MUJOCO_GL", "egl")
    from source_adapter.g1_review import G1Review, make_server

    review = G1Review(args.library_root, args.state_dir, args.evidence_root)
    try:
        with make_server(review, args.port) as server:
            print(f"Current G1 review: {len(review.assets)} assets at http://127.0.0.1:{args.port}/", flush=True)
            server.serve_forever()
    finally:
        review.close()


if __name__ == "__main__":
    main()
