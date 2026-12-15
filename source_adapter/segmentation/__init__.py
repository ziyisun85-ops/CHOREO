"""Heuristic semantic-level motion segmentation for CHOREO Skill data.

This package turns a long G1 qpos/qvel trajectory into variable-length
candidate segments using stability, contact, velocity, pose-change, and
heading-change signals. It is explicitly heuristic: it does not claim general
semantic/language understanding. Coarse labels are derived from kinematic
statistics plus source-filename hints.

Method id: ``stability_contact_changepoint_v1``.
"""

from source_adapter.segmentation.features import (
    FrameSignals,
    compute_frame_signals,
)
from source_adapter.segmentation.changepoint import (
    ChangepointConfig,
    detect_segment_boundaries,
)
from source_adapter.segmentation.scoring import (
    SegmentScores,
    score_segment,
)
from source_adapter.segmentation.labeling import (
    SegmentLabel,
    label_segment,
    source_label_hint,
)
from source_adapter.segmentation.segmenter import (
    SegmentationConfig,
    SemanticSegment,
    segment_trajectory,
    SEGMENTATION_METHOD,
)

__all__ = [
    "FrameSignals",
    "compute_frame_signals",
    "ChangepointConfig",
    "detect_segment_boundaries",
    "SegmentScores",
    "score_segment",
    "SegmentLabel",
    "label_segment",
    "source_label_hint",
    "SegmentationConfig",
    "SemanticSegment",
    "segment_trajectory",
    "SEGMENTATION_METHOD",
]
