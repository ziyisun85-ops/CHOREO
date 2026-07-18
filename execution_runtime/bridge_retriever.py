"""Single-bridge retrieval from the curated transition candidate pool.

Given a source exit state and target entry frame, scores every active
candidate in the pool and returns Top-K results with interpretable
per-term scores.

Only single-segment retrieval is supported (no multi-bridge chaining).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from execution_runtime.gmt_motion_adapter import get_kinematic_frame
from execution_runtime.robot_state import KinematicFrame, RobotState
from execution_runtime.transition_candidate_pool import (
    BridgeCandidate,
    get_active_candidates,
)


@dataclass
class TermScore:
    """One scoring term with interpretable value."""
    name: str
    value: float  # lower = better (0 = perfect match)
    weight: float
    threshold: float  # max acceptable value; above = term failed
    passed: bool
    description: str = ""


@dataclass
class RetrievalResult:
    """One scored bridge candidate."""
    candidate: BridgeCandidate
    total_score: float  # weighted sum, lower = better
    terms: List[TermScore]
    entry_frame: int  # recommended entry frame in bridge asset
    exit_frame: int  # recommended exit frame
    num_frames: int
    decision: str  # "retrieved", "below_threshold", "rejected"
    rejection_reason: str = ""


@dataclass
class RetrievalReport:
    """Full retrieval output for one transition."""
    source_skill: str
    target_skill: str
    results: List[RetrievalResult]  # sorted by total_score ascending
    top_k: int
    pool_size: int
    active_candidates: int
    retrieval_attempted: bool


def _normalize_quat_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q)
    if norm < 1e-8:
        return q
    return q / norm


def _roll_pitch_from_wxyz(q) -> Tuple[float, float]:
    w, x, y, z = (float(v) for v in np.asarray(q, dtype=np.float32))
    roll = float(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = float(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    return roll, pitch


def _extract_state_features(state: RobotState) -> Dict[str, float]:
    """Extract scalar features from a RobotState for bridge matching."""
    root_pos = np.asarray(state.root_pos, dtype=np.float32)
    root_quat = np.asarray(state.root_quat, dtype=np.float32)
    lin_vel = np.asarray(state.root_lin_vel, dtype=np.float32)
    dof_vel = np.asarray(state.dof_vel, dtype=np.float32)

    roll, pitch = _roll_pitch_from_wxyz(root_quat)
    return {
        "root_height": float(root_pos[2]),
        "torso_roll": abs(roll),
        "torso_pitch": abs(pitch),
        "torso_tilt": max(abs(roll), abs(pitch)),
        "root_lin_vel_norm": float(np.linalg.norm(lin_vel)),
        "dof_vel_norm": float(np.linalg.norm(dof_vel)),
    }


def _extract_frame_features(frame: KinematicFrame) -> Dict[str, float]:
    """Extract scalar features from a KinematicFrame for bridge matching."""
    root_pos = np.asarray(frame.root_pos, dtype=np.float32)
    root_quat = np.asarray(frame.root_quat, dtype=np.float32)
    dof_pos = np.asarray(frame.dof_pos, dtype=np.float32)

    # xyzw → wxyz for roll/pitch
    q_xyzw = root_quat
    w, x, y, z = float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])
    roll = float(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = float(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))

    return {
        "root_height": float(root_pos[2]),
        "torso_roll": abs(roll),
        "torso_pitch": abs(pitch),
        "torso_tilt": max(abs(roll), abs(pitch)),
        "dof_pos_mean": float(np.mean(dof_pos)),
        "dof_pos_std": float(np.std(dof_pos)),
    }


class BridgeRetriever:
    """Retrieves the best single bridge from the curated candidate pool.

    Scoring strategy:
    - entry_match: how well bridge start frame aligns with source exit state
    - exit_match: how well bridge end frame aligns with target entry pose
    - duration_quality: bridge duration is appropriate (not too short/long)
    - quality_factor: candidate's inherent quality from pool metadata
    """

    def __init__(self, motion_adapter, config: Optional[Dict] = None):
        self.motion_adapter = motion_adapter
        self.config = config or {}
        self.top_k = int(self.config.get("top_k", 5))
        self.min_bridge_frames = int(self.config.get("min_bridge_frames", 30))
        self.score_threshold = float(self.config.get("score_threshold", 3.0))

    def retrieve(
        self,
        source_skill: str,
        target_skill: str,
        source_exit_state: RobotState,
        target_entry_frame: KinematicFrame,
        candidate_pool: Optional[List[BridgeCandidate]] = None,
    ) -> RetrievalReport:
        """Retrieve Top-K bridge candidates for source→target transition."""
        if candidate_pool is None:
            candidate_pool = get_active_candidates()

        pool = [c for c in candidate_pool if c.rejection_reason is None]
        source_feats = _extract_state_features(source_exit_state)
        target_feats = _extract_frame_features(target_entry_frame)

        results: List[RetrievalResult] = []
        for cand in pool:
            result = self._score_candidate(cand, source_feats, target_feats)
            results.append(result)

        results.sort(key=lambda r: r.total_score)
        return RetrievalReport(
            source_skill=source_skill,
            target_skill=target_skill,
            results=results[: self.top_k],
            top_k=self.top_k,
            pool_size=len(candidate_pool) if candidate_pool is not None else 0,
            active_candidates=len(pool),
            retrieval_attempted=True,
        )

    def _score_candidate(
        self,
        cand: BridgeCandidate,
        source_feats: Dict[str, float],
        target_feats: Dict[str, float],
    ) -> RetrievalResult:
        """Score one candidate against source exit and target entry features."""
        terms: List[TermScore] = []

        # ── Entry match (bridge start vs source exit state) ──
        entry_height_err = max(
            0.0,
            cand.entry_root_height_min - source_feats["root_height"],
            source_feats["root_height"] - cand.entry_root_height_max,
        )
        terms.append(TermScore(
            name="entry_root_height",
            value=entry_height_err,
            weight=1.5,
            threshold=0.10,
            passed=entry_height_err <= 0.10,
            description=f"height offset {entry_height_err:.3f}m",
        ))

        entry_vel_err = max(0.0, source_feats["root_lin_vel_norm"] - cand.entry_root_velocity_max)
        terms.append(TermScore(
            name="entry_root_velocity",
            value=entry_vel_err,
            weight=1.0,
            threshold=0.15,
            passed=entry_vel_err <= 0.15,
            description=f"velocity excess {entry_vel_err:.3f} m/s",
        ))

        entry_tilt_err = max(0.0, source_feats["torso_tilt"] - cand.entry_torso_tilt_max)
        terms.append(TermScore(
            name="entry_torso_tilt",
            value=entry_tilt_err,
            weight=1.0,
            threshold=0.10,
            passed=entry_tilt_err <= 0.10,
            description=f"tilt excess {entry_tilt_err:.3f} rad",
        ))

        # ── Exit match (bridge end vs target entry frame) ──
        exit_height_err = max(
            0.0,
            cand.exit_root_height_min - target_feats["root_height"],
            target_feats["root_height"] - cand.exit_root_height_max,
        )
        terms.append(TermScore(
            name="exit_root_height",
            value=exit_height_err,
            weight=1.5,
            threshold=0.10,
            passed=exit_height_err <= 0.10,
            description=f"height offset {exit_height_err:.3f}m",
        ))

        exit_tilt_err = max(0.0, target_feats["torso_tilt"] - cand.exit_torso_tilt_max)
        terms.append(TermScore(
            name="exit_torso_tilt",
            value=exit_tilt_err,
            weight=0.8,
            threshold=0.10,
            passed=exit_tilt_err <= 0.10,
            description=f"tilt excess {exit_tilt_err:.3f} rad",
        ))

        # ── Duration quality ──
        num_frames = cand.end_frame_exclusive - cand.start_frame
        duration_penalty = max(0.0, (self.min_bridge_frames - num_frames) / float(self.min_bridge_frames))
        terms.append(TermScore(
            name="duration",
            value=duration_penalty,
            weight=0.5,
            threshold=0.5,
            passed=num_frames >= self.min_bridge_frames,
            description=f"{num_frames} frames (min {self.min_bridge_frames})",
        ))

        # ── Quality factor (inverted: 1.0 - quality_factor) ──
        quality_penalty = max(0.0, 1.0 - cand.quality_factor)
        terms.append(TermScore(
            name="quality_factor",
            value=quality_penalty,
            weight=1.0,
            threshold=0.5,
            passed=cand.quality_factor >= 0.5,
            description=f"quality {cand.quality_factor:.2f}",
        ))

        # ── Recovery tag penalty ──
        recovery_penalty = 0.0
        if cand.recovery_tag == "dynamic":
            recovery_penalty = 0.15
        elif cand.recovery_tag == "high_risk":
            recovery_penalty = 0.30
        terms.append(TermScore(
            name="recovery_tag",
            value=recovery_penalty,
            weight=0.5,
            threshold=0.2,
            passed=cand.recovery_tag in ("normal", "safe_reentry"),
            description=f"tag={cand.recovery_tag}",
        ))

        total = sum(t.value * t.weight for t in terms)
        all_passed = all(t.passed for t in terms)

        # Decision
        if total > self.score_threshold:
            decision = "below_threshold"
            reason = f"score {total:.3f} > threshold {self.score_threshold}"
        elif not all_passed:
            decision = "below_threshold"
            failed = [t.name for t in terms if not t.passed]
            reason = f"failed terms: {', '.join(failed)}"
        else:
            decision = "retrieved"
            reason = ""

        return RetrievalResult(
            candidate=cand,
            total_score=total,
            terms=terms,
            entry_frame=cand.start_frame,
            exit_frame=cand.end_frame_exclusive,
            num_frames=num_frames,
            decision=decision,
            rejection_reason=reason,
        )


def build_retrieval_diagnostics(report: RetrievalReport) -> Dict:
    """Build a structured diagnostics dict from a retrieval report."""
    return {
        "source_skill": report.source_skill,
        "target_skill": report.target_skill,
        "retrieval_attempted": report.retrieval_attempted,
        "pool_size": report.pool_size,
        "active_candidates": report.active_candidates,
        "top_k": report.top_k,
        "results": [
            {
                "rank": i + 1,
                "candidate": r.candidate.name,
                "action_id": r.candidate.action_id,
                "total_score": round(r.total_score, 4),
                "decision": r.decision,
                "rejection_reason": r.rejection_reason,
                "frame_range": [r.entry_frame, r.exit_frame],
                "num_frames": r.num_frames,
                "terms": [
                    {
                        "name": t.name,
                        "value": round(t.value, 4),
                        "weight": t.weight,
                        "passed": t.passed,
                        "description": t.description,
                    }
                    for t in r.terms
                ],
            }
            for i, r in enumerate(report.results)
        ],
    }
