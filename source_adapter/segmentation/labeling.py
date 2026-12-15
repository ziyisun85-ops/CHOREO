"""Coarse semantic labeling for motion segments.

Labels are intentionally coarse and heuristic. Two evidence sources are fused:

1. ``source_label_hint`` derived from the source clip filename (LAFAN1 clip
   names such as ``walk1``, ``run1``, ``dance2``, ``fight1``, ``jumps1``,
   ``fallandgetup2``). This is a prior, not ground truth.
2. Kinematic statistics of the segment (planar speed, vertical excursion,
   dof activity, heading spin, root height trend).

The output is one of:
``walk, run, dance, jump, fall, get_up, fight, kick, stand, unknown``
plus a confidence in ``[0, 1]``. This is NOT language understanding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from source_adapter.segmentation.features import FrameSignals


COARSE_LABELS = {
    "walk",
    "run",
    "dance",
    "jump",
    "fall",
    "get_up",
    "fight",
    "kick",
    "stand",
    "unknown",
}

DYNAMIC_LABELS = {"jump", "fall", "fight"}


@dataclass
class SegmentLabel:
    label: str
    confidence: float
    source_hint: str


def source_label_hint(source_name: str) -> str:
    text = str(source_name).lower()
    compact = text.replace("_", "").replace("-", "").replace(" ", "")
    if "fallandgetup" in compact or "getup" in compact or "standup" in compact:
        return "fall_getup"
    if "kick" in text:
        return "kick"
    if (
        "fightandsports" in compact
        or any(token in text for token in ("fight", "sport", "karate", "punch", "chop", "attack", "fence"))
    ):
        return "fight"
    if "sprint" in text or "run" in text:
        return "run"
    if "jump" in text:
        return "jump"
    if "dance" in text or "waltz" in text:
        return "dance"
    if "walk" in text:
        return "walk"
    return ""


def label_segment(
    signals: FrameSignals,
    start: int,
    end: int,
    source_name: str,
) -> SegmentLabel:
    start = max(0, int(start))
    end = min(signals.num_frames, int(end))
    if end <= start:
        return SegmentLabel("unknown", 0.0, "")

    planar = np.asarray(signals.planar_speed, dtype=np.float64)[start:end]
    height = np.asarray(signals.height, dtype=np.float64)[start:end]
    dof_speed = np.asarray(signals.dof_speed, dtype=np.float64)[start:end]
    yaw_rate = np.asarray(signals.yaw_rate, dtype=np.float64)[start:end]
    vertical = np.asarray(signals.vertical_speed, dtype=np.float64)[start:end]
    activity = np.asarray(signals.activity, dtype=np.float64)[start:end]

    avg_planar = float(np.mean(planar)) if planar.size else 0.0
    avg_dof = float(np.mean(dof_speed)) if dof_speed.size else 0.0
    avg_yaw = float(np.mean(yaw_rate)) if yaw_rate.size else 0.0
    avg_activity = float(np.mean(activity)) if activity.size else 0.0
    max_vertical = float(np.max(vertical)) if vertical.size else 0.0
    height_trend = float(height[-1] - height[0]) if height.size >= 2 else 0.0
    height_drop = float(np.median(height) - np.min(height)) if height.size else 0.0

    hint = source_label_hint(source_name)

    # --- Kinematic classification (independent of filename) ---
    if avg_activity < 0.08 and avg_planar < 0.15:
        kin_label = "stand"
    elif avg_planar >= 1.6:
        kin_label = "run"
    elif avg_planar >= 0.4:
        kin_label = "walk"
    elif avg_dof > 3.0 and avg_yaw > 0.6:
        kin_label = "dance"
    elif max_vertical > 0.9:
        kin_label = "jump"
    else:
        kin_label = "unknown"

    # --- Fuse hint + kinematics ---
    label = "unknown"
    confidence = 0.2

    if hint == "fall_getup":
        if height_trend > 0.12:
            label, confidence = "get_up", 0.6
        elif height_trend < -0.12 or height_drop > 0.25:
            label, confidence = "fall", 0.6
        else:
            label, confidence = "get_up", 0.45
    elif hint == "kick":
        label, confidence = "kick", 0.6
    elif hint == "fight":
        label, confidence = "fight", 0.6
    elif hint == "jump":
        # confirm with vertical excursion
        if max_vertical > 0.6 or kin_label == "jump":
            label, confidence = "jump", 0.65
        else:
            label, confidence = "jump", 0.5
    elif hint == "dance":
        label, confidence = "dance", 0.6
    elif hint in {"walk", "run"}:
        # refine walk vs run from speed
        if kin_label in {"walk", "run"}:
            label, confidence = kin_label, 0.7
        elif kin_label == "stand":
            label, confidence = "stand", 0.55
        else:
            label = "run" if hint == "run" else "walk"
            confidence = 0.5
    else:
        label, confidence = kin_label, (0.45 if kin_label != "unknown" else 0.2)

    if label not in COARSE_LABELS:
        label, confidence = "unknown", 0.2

    return SegmentLabel(label=label, confidence=round(float(confidence), 3), source_hint=hint)
