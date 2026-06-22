import argparse
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from middle_architecture.skill_motion import save_skillmotion
from middle_architecture.source_adapters.lafan1_csv_clip import (
    load_lafan1_g1_csv,
    make_lafan1_skillmotion_from_rows,
    non_overlapping_frame_ranges,
)


def _safe_stem(stem: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", stem).strip("_").lower()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        default="external/motion_sources/datasets/lafan1_retargeting_lvhaidong",
    )
    parser.add_argument("--glob", default="g1/*.csv")
    parser.add_argument("--output", default="skillmotion_library")
    parser.add_argument("--window-frames", type=int, default=240)
    parser.add_argument("--max-segments", type=int, default=None)
    parser.add_argument("--prefix", default="lafan1_g1_seg")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    csv_files = sorted(dataset_root.glob(args.glob))
    if not csv_files:
        raise SystemExit(f"no CSV files matched {dataset_root / args.glob}")
    output_root = Path(args.output)

    segment_index = 0
    written = 0
    visited = 0
    for csv_path in csv_files:
        raw = load_lafan1_g1_csv(csv_path)
        rel = str(csv_path)
        stem = _safe_stem(csv_path.stem)
        ranges = non_overlapping_frame_ranges(
            total_frames=int(raw.shape[0]),
            window_frames=int(args.window_frames),
        )
        for start, end in ranges:
            if args.max_segments is not None and written >= args.max_segments:
                print(f"written={written} visited={visited}")
                return
            name = f"{args.prefix}_{segment_index:04d}_{stem}_{start:06d}_{end:06d}"
            segment_index += 1
            entry = output_root / name
            if entry.exists():
                visited += 1
                continue
            motion = make_lafan1_skillmotion_from_rows(
                name=name,
                raw_rows=raw[start:end],
                original_asset=rel,
                source_frame_start=start,
                source_frame_end=end,
                description=(
                    f"Non-overlapping {args.window_frames}-frame LAFAN1 G1 "
                    f"segment from {csv_path.name} frames [{start}, {end})."
                ),
            )
            save_skillmotion(motion, str(output_root))
            written += 1
            visited += 1
            print(
                f"{name}: source={csv_path.name} frames=[{start},{end}) "
                f"qpos={tuple(motion.qpos.shape)} qvel={tuple(motion.qvel.shape)}"
            )

    print(f"written={written} visited={visited}")


if __name__ == "__main__":
    main()
