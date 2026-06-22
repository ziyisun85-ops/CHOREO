"""Orchestrate semantic segmentation of a single trajectory.

Input: a normalized G1 ``qpos`` / ``qvel`` trajectory (CHOREO SkillMotion
contract). Output: a list of ``SemanticSegment`` records with frame ranges,
quality scores, coarse label, and planner/runtime candidacy flags.

Method id: ``stability_contact_changepoint_v1``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from middle_architecture.motion_segmentation.changepoint import (
    ChangepointConfig,
    detect_segment_boundaries,
)
from middle_architecture.motion_segmentation.features import compute_frame_signals
from middle_architecture.motion_segmentation.labeling import (
    DYNAMIC_LABELS,
    label_segment,
)
from middle_architecture.motion_segmentation.scoring import score_segment


SEGMENTATION_METHOD = "stability_contact_changepoint_v1"


@dataclass
class SegmentationConfig:
    min_segment_sec: float = 1.0
    max_segment_sec: float = 6.0
    rest_quantile: float = 0.40
    min_valley_separation_sec: float = 0.5
    smooth_window: int = 5

    def changepoint(self) -> ChangepointConfig:
        return ChangepointConfig(
            min_segment_sec=self.min_segment_sec,
            max_segment_sec=self.max_segment_sec,
            rest_quantile=self.rest_quantile,
            min_valley_separation_sec=self.min_valley_separation_sec,
        )


@dataclass
class SemanticSegment:
    index: int
    source_name: str
    frame_start: int
    frame_end: int
    fps: float
    duration_sec: float
    boundary_quality: float
    start_stability_score: float
    end_stability_score: float
    transition_suitability_score: float
    tracker_risk_score: float
    semantic_hint: str
    semantic_confidence: float
    source_label_hint: str
    planner_candidate: bool
    material_only: bool
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.frame_end - self.frame_start)


def _is_planner_candidate(label: str, duration: float, scores, confidence: float) -> bool:
    if label in {"unknown", "fall", "fight"}:
        return False
    if not (1.0 <= duration <= 6.0):
        return False
    if min(scores.start_stability_score, scores.end_stability_score) < 0.35:
        return False
    if scores.tracker_risk_score > 0.60:
        return False
    if confidence < 0.5:
        return False
    return True


def segment_trajectory(
    qpos: np.ndarray,
    qvel: np.ndarray,
    fps: float,
    source_name: str,
    config: Optional[SegmentationConfig] = None,
    local_body_pos: Optional[np.ndarray] = None,
) -> List[SemanticSegment]:
    cfg = config or SegmentationConfig()
    signals = compute_frame_signals(
        qpos, qvel, fps, local_body_pos=local_body_pos, smooth_window=cfg.smooth_window
    )
    boundaries = detect_segment_boundaries(signals, cfg.changepoint())

    segments: List[SemanticSegment] = []
    for i in range(len(boundaries) - 1):
        start = int(boundaries[i])
        end = int(boundaries[i + 1])
        if end <= start:
            continue
        seg_label = label_segment(signals, start, end, source_name)
        dynamic = seg_label.label in DYNAMIC_LABELS
        scores = score_segment(
            signals, start, end, dynamic_label=dynamic, contact_available=signals.contact_available
        )
        duration = round((end - start) / float(fps), 4)
        planner = _is_planner_candidate(
            seg_label.label, duration, scores, seg_label.confidence
        )
        stats = {
            "avg_planar_speed_mps": round(
                float(np.mean(signals.planar_speed[start:end])), 5
            ),
            "max_planar_speed_mps": round(
                float(np.max(signals.planar_speed[start:end])), 5
            ),
            "avg_dof_speed": round(float(np.mean(signals.dof_speed[start:end])), 5),
            "avg_activity": round(float(np.mean(signals.activity[start:end])), 5),
            "heading_change_deg": round(
                float(
                    np.degrees(
                        signals.heading[end - 1] - signals.heading[start]
                    )
                ),
                4,
            ),
            "height_trend_m": round(
                float(signals.height[end - 1] - signals.height[start]), 5
            ),
        }
        segments.append(
            SemanticSegment(
                index=i,
                source_name=source_name,
                frame_start=start,
                frame_end=end,
                fps=float(fps),
                duration_sec=duration,
                boundary_quality=scores.boundary_quality,
                start_stability_score=scores.start_stability_score,
                end_stability_score=scores.end_stability_score,
                transition_suitability_score=scores.transition_suitability_score,
                tracker_risk_score=scores.tracker_risk_score,
                semantic_hint=seg_label.label,
                semantic_confidence=seg_label.confidence,
                source_label_hint=seg_label.source_hint,
                planner_candidate=planner,
                material_only=not planner,
                stats=stats,
            )
        )
    return segments
