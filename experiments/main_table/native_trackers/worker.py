"""Isolated, CPU-only worker; never constructs a hardware transport."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import random
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.main_table.native_trackers.common import dump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    output = args.manifest.parent
    request = json.loads(args.manifest.read_text())
    if request["protocol"] != "non_g1_tracker_integration_v1":
        raise ValueError("unapproved native protocol")
    import numpy as np
    random.seed(request["seed"])
    np.random.seed(request["seed"])
    packages = {}
    for name in ["numpy", "scipy", "mujoco", "torch", "onnxruntime", "pydantic", "joblib"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    dump(output / "environment.json", {"python": sys.executable, "version": sys.version,
                                       "platform": platform.platform(), "packages": packages})
    try:
        if packages["torch"]:
            import torch
            torch.manual_seed(request["seed"])
            torch.set_num_threads(4)
            torch.set_num_interop_threads(1)
        tracker = request["tracker_id"]
        if tracker == "sonic_a3":
            from experiments.main_table.native_trackers.a3 import run
        elif tracker in {"hact_h1", "robojudo_h2h_h1"}:
            from experiments.main_table.native_trackers.h1 import run
        elif tracker in {"engineai_pm01", "roboparty_origin"}:
            from experiments.main_table.native_trackers.onnx_mujoco import run
        else:
            raise ValueError(f"no native worker for {tracker}")
        run(request, output)
    except Exception as exc:
        dump(output / "worker_error.json", {"type": type(exc).__name__, "message": str(exc)})
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
