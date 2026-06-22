import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from middle_architecture.source_adapters.lafan1_csv_clip import convert_lafan1_csv_files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        default="external/motion_sources/datasets/lafan1_retargeting_lvhaidong",
    )
    parser.add_argument("--glob", default="g1/*.csv")
    parser.add_argument("--output", default="skillmotion_library")
    parser.add_argument("--prefix", default="lafan1_g1")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    csv_files = sorted(dataset_root.glob(args.glob))
    if args.limit is not None:
        csv_files = csv_files[: args.limit]
    if not csv_files:
        raise SystemExit(f"no CSV files matched {dataset_root / args.glob}")

    converted = convert_lafan1_csv_files(
        csv_files=csv_files,
        output_root=args.output,
        motions_root=".",
        prefix=args.prefix,
    )
    for name, motion in sorted(converted.items()):
        print(
            f"{name}: frames={motion.num_frames} fps={motion.fps:.6f} "
            f"qpos={tuple(motion.qpos.shape)} qvel={tuple(motion.qvel.shape)}"
        )


if __name__ == "__main__":
    main()
