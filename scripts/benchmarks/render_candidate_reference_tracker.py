"""Render a side-by-side reference-vs-tracker video for an audited asset."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source_adapter.skill import load_skill  # noqa: E402
from scripts.demo.render_three_panel import render_three_panel  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--tracker-video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tracker_video = args.tracker_video if args.tracker_video.is_absolute() else ROOT / args.tracker_video
    output = args.output if args.output.is_absolute() else ROOT / args.output
    skill = load_skill(str(ROOT / "assets/actions/candidates/generated/pending"), args.asset_id)
    work = output.parent / f".{output.stem}_render_work"
    work.mkdir(parents=True, exist_ok=True)
    segment_dir = work / "segment"
    segment_dir.mkdir(parents=True, exist_ok=True)
    video = segment_dir / "execution.mp4"
    shutil.copy2(tracker_video, video)
    qpos = np.asarray(skill.qpos, dtype=np.float32)
    np.savez(
        segment_dir / "reference_frames.npz",
        fps=np.float32(skill.fps),
        root_pos=qpos[:, :3],
        root_rot=qpos[:, [4, 5, 6, 3]],  # MuJoCo wxyz -> renderer xyzw
        dof_pos=qpos[:, 7:],
    )
    (work / "demo_summary.json").write_text(
        json.dumps({"segments": [{"video_path": str(video), "action_id": skill.action_id, "segment_type": "skill"}]}),
        encoding="utf-8",
    )
    (work / "resolved_config.yaml").write_text(
        yaml.safe_dump({"gmt": {"model_path": "assets/robots/g1/g1.xml"}}),
        encoding="utf-8",
    )
    rendered = render_three_panel(
        work,
        instruction=f"Execute {skill.action_id} with stable exit",
        actions=[skill.action_id],
        output_path=output,
    )
    shutil.rmtree(work, ignore_errors=True)
    print(rendered.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
