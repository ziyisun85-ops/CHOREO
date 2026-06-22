"""Validate non-overlapping LAFAN1 segment export helpers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from middle_architecture.source_adapters.lafan1_csv_clip import (
    load_lafan1_g1_csv,
    make_lafan1_skillmotion_from_rows,
    non_overlapping_frame_ranges,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = (
    REPO_ROOT
    / "external"
    / "motion_sources"
    / "datasets"
    / "lafan1_retargeting_lvhaidong"
    / "g1"
    / "walk1_subject1.csv"
)


ranges = non_overlapping_frame_ranges(total_frames=725, window_frames=240)
assert ranges == [(0, 240), (240, 480), (480, 720)], ranges
assert non_overlapping_frame_ranges(total_frames=240, window_frames=240) == [(0, 240)]
assert non_overlapping_frame_ranges(total_frames=239, window_frames=240) == []
assert non_overlapping_frame_ranges(total_frames=1000, window_frames=240, max_segments=2) == [
    (0, 240),
    (240, 480),
]

raw = load_lafan1_g1_csv(SAMPLE)
segment = make_lafan1_skillmotion_from_rows(
    name="lafan1_g1_walk1_subject1_seg0000",
    raw_rows=raw[240:480],
    original_asset=str(SAMPLE.relative_to(REPO_ROOT)),
    source_frame_start=240,
    source_frame_end=480,
    description="validation segment",
)

assert segment.source.type == "qpos_clip"
assert segment.source.adapter == "Lafan1CsvClipAdapter"
assert segment.source.metadata["segment_source"] == "non_overlapping_lafan1_window"
assert segment.source.metadata["source_frame_start"] == 240
assert segment.source.metadata["source_frame_end"] == 480
assert segment.source.metadata["source_window_frames"] == 240
assert segment.qpos.shape == (240, 30)
assert segment.qvel.shape == (240, 29)
assert np.allclose(segment.qpos[:, 0:7], raw[240:480, 0:7])
assert np.all(np.isfinite(segment.qpos))
assert np.all(np.isfinite(segment.qvel))

print("LAFAN1 segment export validation passed.")
