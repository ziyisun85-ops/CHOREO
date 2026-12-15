from dataclasses import dataclass
from typing import Optional

import numpy as np

from execution_runtime.robot_state import DEFAULT_SCORE_WEIGHTS, MatchConfig


@dataclass
class MatchResult:
    motion_path: str
    start_frame: int
    end_frame: Optional[int]
    score: float
    reason: str
    diagnostics: Optional[dict] = None


def _local_derive_frame_vel(motion, frame_idx: int) -> np.ndarray:
    fps = float(motion.fps)
    n = motion.num_frames
    if frame_idx <= 0:
        return fps * (motion.root_pos[1] - motion.root_pos[0])
    if frame_idx >= n - 1:
        return fps * (motion.root_pos[-1] - motion.root_pos[-2])
    return fps * (motion.root_pos[frame_idx + 1] - motion.root_pos[frame_idx - 1]) / 2.0


def _local_derive_dof_vel(motion, frame_idx: int) -> np.ndarray:
    fps = float(motion.fps)
    if frame_idx <= 0:
        return fps * (motion.dof_pos[1] - motion.dof_pos[0])
    if frame_idx >= motion.num_frames - 1:
        return fps * (motion.dof_pos[-1] - motion.dof_pos[-2])
    return fps * (motion.dof_pos[frame_idx + 1] - motion.dof_pos[frame_idx - 1]) / 2.0


def contact_aligned_frame(start_frame, first_frame, last_frame, left, right, live) -> int:
    candidates = (
        frame
        for frame in range(max(0, int(first_frame)), min(int(last_frame), len(left) - 1, len(right) - 1) + 1)
        if bool(left[frame] > 0.5) == bool(live["left"])
        and bool(right[frame] > 0.5) == bool(live["right"])
    )
    return min(candidates, key=lambda frame: abs(frame - int(start_frame)), default=int(start_frame))


class MotionMatcher:
    def __init__(self, match_config: Optional[MatchConfig] = None) -> None:
        self.match_config = match_config or MatchConfig()

    def select(
        self,
        robot_state,
        skill_spec,
        motion,
        duration=None,
        *,
        entry_matching_contract: Optional[dict] = None,
        selected_asset_id: Optional[str] = None,
    ) -> MatchResult:
        if self.match_config.force_first_frame:
            return self._static_select(robot_state, skill_spec, motion, duration, first_frame=True)
        mode = getattr(skill_spec, "matching_mode", None) or self.match_config.mode
        if mode == "pose_search":
            return self._pose_search_select(
                robot_state,
                skill_spec,
                motion,
                duration,
                entry_matching_contract=entry_matching_contract,
                selected_asset_id=selected_asset_id,
            )
        return self._static_select(robot_state, skill_spec, motion, duration)

    def _static_select(self, robot_state, skill_spec, motion, duration=None, *, first_frame=False) -> MatchResult:
        start_frame = 0 if first_frame else int(skill_spec.default_start_frame)
        if duration is not None:
            num_frames = int(round(float(duration) * float(motion.fps)))
            end_frame = min(start_frame + num_frames, motion.num_frames)
        else:
            end_frame = skill_spec.default_end_frame
        if end_frame is None:
            end_frame = motion.num_frames
        return MatchResult(
            motion_path=f"skill:{skill_spec.library_entry}",
            start_frame=start_frame,
            end_frame=int(end_frame),
            score=0.0,
            reason="static_skill_spec_match",
        )

    def _pose_search_select(
        self,
        robot_state,
        skill_spec,
        motion,
        duration=None,
        *,
        entry_matching_contract: Optional[dict] = None,
        selected_asset_id: Optional[str] = None,
    ) -> MatchResult:
        default_start = int(skill_spec.default_start_frame)
        window = self.match_config.search_window
        max_search_frame = max(0, motion.num_frames - 2)
        search_end = min(max_search_frame, default_start + window)
        source_candidates = (
            skill_spec.source_candidates()
            if callable(getattr(skill_spec, "source_candidates", None))
            else []
        )
        inferred_source = next(
            (
                source
                for source in source_candidates
                if str(source.get("asset_id") or "")
                == str(getattr(skill_spec, "library_entry", "") or "")
            ),
            source_candidates[0] if source_candidates else {},
        )
        entry_contract = (
            dict(entry_matching_contract)
            if entry_matching_contract is not None
            else dict(
                (inferred_source.get("runtime_contract") or {}).get(
                    "entry_matching"
                )
                or {}
            )
        )
        asset_id = (
            str(selected_asset_id)
            if selected_asset_id is not None
            else str(inferred_source.get("asset_id") or "") or None
        )
        min_search_offset = entry_contract.get("min_search_frame_offset")
        if min_search_offset is not None:
            min_search_offset = int(min_search_offset)
            if min_search_offset < 0:
                raise ValueError("min_search_frame_offset must be non-negative")
        search_start = min(
            max_search_frame,
            default_start + int(min_search_offset or 0),
        )
        max_search_offset = entry_contract.get("max_search_frame_offset")
        if max_search_offset is not None:
            max_search_offset = int(max_search_offset)
            if max_search_offset < 0:
                raise ValueError("max_search_frame_offset must be non-negative")
            # Explicit per-asset phase contracts are authoritative and may
            # intentionally select a frame beyond the global search window.
            search_end = min(
                max_search_frame,
                default_start + max_search_offset,
            )
        else:
            search_end = max(search_end, search_start)
        if search_start > search_end:
            raise ValueError(
                "min_search_frame_offset must not exceed max_search_frame_offset"
            )
        weights = dict(self.match_config.score_weights or DEFAULT_SCORE_WEIGHTS)
        weights.update(dict(entry_contract.get("score_weights") or {}))
        near_optimal_margin = float(
            entry_contract.get(
                "near_optimal_score_margin",
                self.match_config.near_optimal_score_margin,
            )
        )
        if not np.isfinite(near_optimal_margin) or near_optimal_margin < 0.0:
            raise ValueError("near_optimal_score_margin must be finite and non-negative")

        best_frame = search_start
        best_score = float("inf")
        frame_scores: list[tuple[int, float]] = []
        for frame_idx in range(search_start, search_end + 1):
            s = self._pose_score(robot_state, motion, frame_idx, weights)
            frame_scores.append((frame_idx, s))
            if s < best_score:
                best_score = s
                best_frame = frame_idx

        exact_best_frame = int(best_frame)
        exact_best_score = float(best_score)
        reason = "pose_search_match"
        if near_optimal_margin > 0.0:
            # Pose-search scores can have several nearly equal phase minima.
            # Choosing the exact floating-point minimum makes entry frames
            # jump after tiny closed-loop state perturbations and can discard
            # a large part of the target action. Prefer the earliest candidate
            # inside an explicit score margin so the decision is stable while
            # remaining state- and geometry-conditioned.
            selected_frame, selected_score = next(
                (frame_idx, score)
                for frame_idx, score in frame_scores
                if score <= best_score + near_optimal_margin
            )
            if selected_frame != best_frame:
                best_frame = selected_frame
                best_score = selected_score
                reason += "+earliest_near_optimal"
        if entry_contract:
            reason += "+asset_entry_contract"

        frame_shift = best_frame - default_start
        if duration is not None:
            num_frames = int(round(float(duration) * float(motion.fps)))
            end_frame = min(best_frame + num_frames, motion.num_frames)
        elif skill_spec.default_end_frame is not None:
            end_frame = min(skill_spec.default_end_frame + frame_shift, motion.num_frames)
        else:
            end_frame = motion.num_frames

        return MatchResult(
            motion_path=f"skill:{skill_spec.library_entry}",
            start_frame=best_frame,
            end_frame=int(end_frame),
            score=float(best_score),
            reason=reason,
            diagnostics={
                "selection_basis": (
                    "validated_asset_entry_contract"
                    if entry_contract
                    else "global_matching_config"
                ),
                "asset_id": asset_id,
                "search_frame_range": [int(search_start), int(search_end)],
                "exact_best_frame": exact_best_frame,
                "exact_best_score": exact_best_score,
                "selected_frame": int(best_frame),
                "selected_score": float(best_score),
                "near_optimal_score_margin": near_optimal_margin,
                "entry_contract": entry_contract or None,
            },
        )

    def _pose_score(self, robot_state, motion, frame_idx: int, weights: dict) -> float:
        w_dof = float(weights.get("dof_pos", 1.0))
        w_quat = float(weights.get("root_quat", 0.5))
        w_vel = float(weights.get("velocity", 0.3))
        w_dof_vel = float(weights.get("dof_velocity", 0.0))
        w_height = float(weights.get("root_height", 0.2))

        # DOF position error
        dof_err = float(np.mean(np.abs(motion.dof_pos[frame_idx] - robot_state.dof_pos)))

        # Root quaternion geodesic distance
        ref_xyzw = np.asarray(motion.root_rot[frame_idx], dtype=np.float32)
        q_wxyz = np.asarray(robot_state.root_quat, dtype=np.float32)
        tracked_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float32)
        ref_norm = np.linalg.norm(ref_xyzw)
        trk_norm = np.linalg.norm(tracked_xyzw)
        if ref_norm > 1e-8:
            ref_xyzw = ref_xyzw / ref_norm
        if trk_norm > 1e-8:
            tracked_xyzw = tracked_xyzw / trk_norm
        # Root linear velocity error
        ref_vel = _local_derive_frame_vel(motion, frame_idx)
        dot = float(np.clip(np.abs(np.dot(ref_xyzw, tracked_xyzw)), 0.0, 1.0))
        quat_err = 2.0 * float(np.arccos(dot))
        vel_err = float(np.linalg.norm(ref_vel - robot_state.root_lin_vel))
        dof_vel_err = float(
            np.mean(np.abs(_local_derive_dof_vel(motion, frame_idx) - robot_state.dof_vel))
        )

        # Root height error
        height_err = abs(float(motion.root_pos[frame_idx, 2]) - float(robot_state.root_pos[2]))

        return (
            w_dof * dof_err
            + w_quat * quat_err
            + w_vel * vel_err
            + w_dof_vel * dof_vel_err
            + w_height * height_err
        )
