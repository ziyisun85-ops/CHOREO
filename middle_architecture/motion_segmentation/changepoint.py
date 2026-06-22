"""Change-point detection that turns frame signals into segment boundaries.

Strategy (deterministic):
1. Find "rest valleys": smoothed-activity local minima that sit below a clip
   adaptive rest threshold. These are natural, low-velocity cut points.
2. Walk the trajectory left to right. From each segment start, prefer the
   lowest-activity rest valley inside the ``[min_len, max_len]`` window. If no
   rest valley exists there, force a split at the lowest-activity frame in the
   window so segments never exceed ``max_len``.
3. Merge a too-short trailing remainder back into the previous segment.

Because cuts are placed at low-activity frames, the resulting segment
boundaries land on the most "stand-still / transition" moments available, which
is what makes the variable-length segments better for tracker hand-off than
arbitrary fixed 8-second windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from middle_architecture.motion_segmentation.features import FrameSignals


@dataclass
class ChangepointConfig:
    min_segment_sec: float = 1.0
    max_segment_sec: float = 6.0
    rest_quantile: float = 0.40
    min_valley_separation_sec: float = 0.5


def _local_minima(x: np.ndarray, min_separation: int) -> List[int]:
    n = x.size
    if n < 3:
        return []
    minima: List[int] = []
    for i in range(1, n - 1):
        if x[i] <= x[i - 1] and x[i] < x[i + 1]:
            minima.append(i)
    # Enforce minimum separation, keeping the deeper valley when too close.
    if not minima:
        return []
    pruned: List[int] = [minima[0]]
    for idx in minima[1:]:
        if idx - pruned[-1] < min_separation:
            if x[idx] < x[pruned[-1]]:
                pruned[-1] = idx
        else:
            pruned.append(idx)
    return pruned


def detect_segment_boundaries(
    signals: FrameSignals, config: ChangepointConfig = None
) -> List[int]:
    """Return sorted boundary frames including 0 and N.

    Segments are consecutive boundary pairs ``[b[i], b[i+1])``.
    """
    cfg = config or ChangepointConfig()
    n = signals.num_frames
    fps = signals.fps
    min_len = max(1, int(round(cfg.min_segment_sec * fps)))
    max_len = max(min_len + 1, int(round(cfg.max_segment_sec * fps)))
    sep = max(1, int(round(cfg.min_valley_separation_sec * fps)))

    if n <= max_len:
        return [0, n]

    activity = np.asarray(signals.activity, dtype=np.float64)
    rest_threshold = float(np.quantile(activity, cfg.rest_quantile))
    minima = _local_minima(activity, sep)
    rest_valleys = [i for i in minima if activity[i] <= rest_threshold]
    valley_set = sorted(set(rest_valleys))

    boundaries: List[int] = [0]
    start = 0
    while True:
        if n - start <= max_len:
            boundaries.append(n)
            break
        lo = start + min_len
        hi = min(start + max_len, n - min_len)
        if hi < lo:
            # Clip just over max_len; close at n to keep a valid tail.
            boundaries.append(n)
            break
        candidates = [b for b in valley_set if lo <= b <= hi]
        if candidates:
            cut = min(candidates, key=lambda b: activity[b])
        else:
            window = activity[lo : hi + 1]
            cut = lo + int(np.argmin(window))
        boundaries.append(int(cut))
        start = int(cut)

    # Merge a too-short trailing remainder into the previous segment.
    if len(boundaries) >= 3 and (boundaries[-1] - boundaries[-2]) < min_len:
        boundaries.pop(-2)

    return boundaries
