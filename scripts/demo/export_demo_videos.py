"""Batch-export 3-panel demo videos for a set of language instructions.

For each instruction:
  1. run demo/demo.py --headless --record (LLM decomposition or manual skills)
2. render the 3-panel video with scripts/demo/render_three_panel.py

Usage:
  python scripts/demo/export_demo_videos.py                 # all 6 instructions
  python scripts/demo/export_demo_videos.py --only 1 3 5     # subset by 1-based index
  python scripts/demo/export_demo_videos.py --manual         # use curated skill maps
                                                       # instead of live LLM
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_CONFIG = Path("demo/app_config.yaml")
OUTPUT_ROOT = Path("outputs/demo_videos")

# (label, instruction, manual skill sequence).
# Manual skill sequences use validated action_ids from configs/skills.yaml.
# jump and bow are NOT in the library; closest available motions are used
# and clearly noted so they can be edited.
INSTRUCTIONS = [
    (
        "wave_horsesquat_turnright",
        "Wave your hand, perform a horse squat, and then turn to the right.",
        ["raise_right_hand_fast", "rl_horse_squat", "rl_turn_right_45"],
    ),
    (
        "turnleft_kick_wave",
        "Turn to the left, perform a kick, and then wave your hand.",
        # rl_turn_left needs an external RL checkpoint; turn_left_crouched has a cached asset.
        ["turn_left_crouched", "kick_leg", "raise_right_hand_fast"],
    ),
    (
        "stand_jump_wave",
        "Stand upright, jump once, and then wave your hand.",
        # jump is unavailable; jolt_then_stand_tall is the closest available.
        ["stand_idle", "0028_jumping1_stageii", "raise_right_hand_fast"],
    ),
    (
        "turnright_bow_stand",
        "Turn to the right, bow, and then return to a standing pose.",
        # bow is unavailable; raise_arms_then_lean_forward is the closest available.
        ["rl_turn_right_45", "d7_-_walk_to_bow_stageii", "stand_idle"],
    ),
    (
        "wave_dance_turnleft",
        "Wave your hand, perform a dance, and then turn to the left.",
        ["raise_right_hand_fast", "dance", "turn_left_crouched"],
    ),
    (
        "walk_horsesquat_walk",
        "Walk forward, perform a horse squat, and then continue walking forward.",
        ["stable_stand_bridge", "rl_horse_squat", "stable_stand_bridge"],
    ),
]


def _run_one(label: str, instruction: str, skills: list[str], use_manual: bool) -> Path:
    run_dir = OUTPUT_ROOT / label
    cmd = [
        sys.executable, "demo/demo.py",
        "--config", str(APP_CONFIG),
        "--headless", "--record",
        "--output-dir", str(run_dir),
    ]
    if use_manual:
        cmd += ["--skills", *skills]
    else:
        cmd += ["--instruction", instruction]
    print(f"\n=== {label} ===")
    print(f"instruction: {instruction}")
    print(f"skills: {skills}")
    print("$ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"demo.py failed for {label} (exit {proc.returncode})")
    return REPO_ROOT / run_dir


def _render_one(run_dir: Path, instruction: str, skills: list[str]) -> Path:
    from demo.render_three_panel import render_three_panel

    out = run_dir / "three_panel.mp4"
    if out.exists():
        out.unlink()
    return render_three_panel(run_dir, instruction, skills, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", type=int, default=None,
                        help="1-based indices of instructions to export")
    parser.add_argument("--manual", action="store_true",
                        help="use curated skill maps instead of live LLM decomposition")
    args = parser.parse_args()

    indices = args.only or list(range(1, len(INSTRUCTIONS) + 1))
    results = []
    for i in indices:
        label, instruction, skills = INSTRUCTIONS[i - 1]
        t0 = time.time()
        try:
            run_dir = _run_one(label, instruction, skills, args.manual)
            video = _render_one(run_dir, instruction, skills)
            elapsed = time.time() - t0
            print(f"  done in {elapsed:.0f}s -> {video}")
            results.append((label, str(video), None))
        except Exception as exc:
            print(f"  FAILED: {exc}")
            results.append((label, None, str(exc)))

    print("\n=== summary ===")
    for label, video, err in results:
        if video:
            print(f"  OK   {label}: {video}")
        else:
            print(f"  FAIL {label}: {err}")


if __name__ == "__main__":
    main()
