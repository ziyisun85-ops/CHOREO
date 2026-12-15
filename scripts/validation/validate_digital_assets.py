"""Aggregate non-mutating motion, robot-model, and Tracker asset checks."""
from __future__ import annotations

import argparse
from pathlib import Path

from _validation_group import run_group


REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="inspect the real GMT checkpoint and MuJoCo model")
    args = parser.parse_args()
    validators = [
        ["scripts/validation/validate_digital_asset_inventory.py"],
        ["scripts/validation/validate_skill_schema.py"],
        ["scripts/validation/validate_skill_features.py"],
        ["scripts/validation/validate_motion_resolver.py"],
        ["scripts/validation/validate_tracker_dimensions.py", *(["--real"] if args.real else [])],
    ]
    if args.real:
        validators.append(["scripts/validation/validate_tracker_adapter_parity.py"])
    run_group(
        REPO_ROOT,
        validators,
        [REPO_ROOT / "configs", REPO_ROOT / "assets/actions/skills"],
    )
    print("Digital asset validation passed.")


if __name__ == "__main__":
    main()
