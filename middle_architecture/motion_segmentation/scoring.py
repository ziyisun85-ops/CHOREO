"""Per-segment quality scoring.

All scores are in ``[0, 1]`` and are heuristic. They mirror the philosophy of
``scripts/curate_skillmotion_library.py`` so the two pipelines stay comparable:
low velocity / clean rest at the cut boundaries -> high stability and transition
suitability and low tracker risk.

``tracker_risk_score`` is a reference-statistics heuristic. It is NOT a MuJoCo
tracking pass/fail result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from middle_architecture.motion_segmentation.features import FrameSignals


@dataclass
class SegmentScores:
    boundary_quality: float
    start_stability_score: float
    end_stability_score: float
    transition_suitability_score: float
    tracker_risk_score: float


def _clamp01(value: float) -> float:
    if not np.isfinite(value):
        return 1.0
    return float(max(0.0, min(1.0, value)))


def _window_stability(activity: np.ndarray) -> float:
    if activity.size == 0:
        return 0.0
    mean_a = float(np.mean(activity))
    # activity 0..1; map mean activity 0 -> 1.0, >=0.35 -> 0.0
    return _clamp01(1.0 - mean_a / 0.35)


def score_segment(
    signals: FrameSignals,
    start: int,
    end: int,
    dynamic_label: bool,
    contact_available: bool,
) -> SegmentScores:
    n = signals.num_frames
    start = max(0, int(start))
    end = min(n, int(end))
    length = max(1, end - start)
    win = max(3, min(10, length // 4))

    activity = np.asarray(signals.activity, dtype=np.float64)
    planar = np.asarray(signals.planar_speed, dtype=np.float64)
    dof_speed = np.asarray(signals.dof_speed, dtype=np.float64)
    heading = np.asarray(signals.heading, dtype=np.float64)

    start_act = activity[start : start + win]
    end_act = activity[max(start, end - win) : end]
    start_stab = _window_stability(start_act)
    end_stab = _window_stability(end_act)

    # Boundary cleanliness: low activity exactly at the cut frames.
    b_start = float(activity[start])
    b_end = float(activity[min(end - 1, n - 1)])
    boundary_rest = 1.0 - 0.5 * (_clamp01(b_start / 0.5) + _clamp01(b_end / 0.5))
    boundary_quality = _clamp01(
        0.6 * 0.5 * (start_stab + end_stab) + 0.4 * boundary_rest
    )

    seg_planar = planar[start:end]
    seg_dof = dof_speed[start:end]
    max_planar = float(np.max(seg_planar)) if seg_planar.size else 0.0
    max_dof = float(np.max(seg_dof)) if seg_dof.size else 0.0
    if heading.size and end > start:
        heading_change = abs(float(heading[end - 1] - heading[start]))
    else:
        heading_change = 0.0

    min_stab = min(start_stab, end_stab)
    risk = (
        0.35 * _clamp01(max_planar / 3.0)
        + 0.25 * _clamp01(max_dof / 20.0)
        + 0.25 * (1.0 - min_stab)
        + 0.10 * _clamp01(np.degrees(heading_change) / 360.0)
    )
    if dynamic_label:
        risk += 0.10
    if not contact_available:
        risk += 0.08
    tracker_risk = _clamp01(risk)

    transition = _clamp01(
        0.50 * min_stab + 0.40 * (1.0 - tracker_risk) + 0.10 * boundary_quality
    )

    return SegmentScores(
        boundary_quality=round(boundary_quality, 4),
        start_stability_score=round(start_stab, 4),
        end_stability_score=round(end_stab, 4),
        transition_suitability_score=round(transition, 4),
        tracker_risk_score=round(tracker_risk, 4),
    )
