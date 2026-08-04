from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np

from execution_runtime.metrics import SegmentMetrics
from execution_runtime.monitor import ExecutionMonitor
from execution_runtime.matcher import MotionMatcher, contact_aligned_frame
from execution_runtime.gmt_motion_adapter import get_kinematic_frame
from execution_runtime.tracker.registry import (
    CompatibilityMatrix,
    TrackerFactory,
    TrackerRegistry,
    TrackerRouter,
)
from execution_runtime.canonical import CanonicalReference
from execution_runtime.reference_ops import (
    concat_reference_frames,
    interpolate_reference_frames,
    compute_transition_metrics,
    reanchor_kinematic_frame,
    reanchor_reference_frames,
    slice_motion_to_reference_frames,
)
from execution_runtime.motion_timing import apply_timing, timing_requested
from execution_runtime.skill_resolver import SkillResolver
from execution_runtime.robot_state import MatchConfig, ReferenceFrames, ReferenceSegment, RobotState, TransitionMetrics
from source_adapter.skill import SkillLibraryAdapter
from execution_runtime.recovery import RecoveryManager
from execution_runtime.trajectory_generation import (
    PreparedSkillSource,
    TrajectoryGenerationError,
    prepare_skill_source,
)
from execution_runtime.transition.builder import TransitionBuilder
from execution_runtime.transition.planner import TransitionPlan, TransitionPlanner
from execution_runtime.transition.validation import (
    build_diagnostic,
    reference_frame_count,
    validate_reference_frames,
)


def _short_path_id(prefix: str, value: str) -> str:
    return f"{prefix}_{hashlib.sha256(value.encode('utf-8')).hexdigest()[:16]}"


@dataclass
class _RecoveryMatch:
    """Match-shaped frame range for an inserted recovery segment (N8)."""

    start_frame: int
    end_frame: int
    reason: str = "compiled_or_recovery_range"


@dataclass
class ExecutionResult:
    segment_id: str
    segment_type: str
    skill_name: Optional[str]
    success: bool
    final_state: Optional[Any]
    num_frames: int
    action_id: Optional[str] = None
    asset_id: Optional[str] = None
    source_motion_path: Optional[str] = None
    log_path: Optional[str] = None
    video_path: Optional[str] = None
    failed_reason: Optional[str] = None
    metrics: Optional[SegmentMetrics] = None
    diagnostics: Optional[dict] = None
    timing: Optional[dict] = None
    transition_plan: Optional[dict] = None


class HarnessOrchestrator:
    def __init__(
        self,
        runner,
        skill_registry,
        transition_registry,
        motion_adapter,
        config,
        tracker_adapter=None,
    ):
        self.runner = runner
        self.skill_registry = skill_registry
        self.transition_registry = transition_registry
        self.config = config or {}
        self.skill_config = self.config.get("skill", {}) or {}
        self.skill_adapter = SkillLibraryAdapter(
            self.skill_config.get("library_root", "assets/actions/skills"),
            skill_registry,
        )
        self._owns_tracker_adapter = tracker_adapter is None
        if tracker_adapter is not None:
            self.tracker_adapter = tracker_adapter
        else:
            tracker_config = self.config.get("trackers", {}) or {}
            tracker_registry = TrackerRegistry.from_directory(
                tracker_config.get("profiles_dir", "configs/trackers")
            )
            tracker_factory = TrackerFactory(
                tracker_registry,
                repo_root=Path(__file__).resolve().parents[1],
                gmt_runner=runner,
            )
            self.tracker_adapter = TrackerRouter(
                tracker_registry,
                tracker_factory,
                CompatibilityMatrix(
                    tracker_config.get(
                        "compatibility_matrix",
                        "assets/trackers/compatibility_matrix.json",
                    )
                ),
            )
        m = self.config.get("matching", {})
        match_config = MatchConfig(
            mode=m.get("mode", "static"),
            search_window=int(m.get("search_window", 60)),
            score_weights=m.get("score_weights"),
        )
        self.matcher = MotionMatcher(match_config=match_config)
        self.reference_fps = float(
            ((self.config.get("runner_timing") or {}).get("reference_fps")) or 30.0
        )
        self.transition_builder = TransitionBuilder(
            motion_source=skill_registry,
            motion_adapter=self.skill_adapter,
            reference_fps=self.reference_fps,
        )
        self.transition_planner = TransitionPlanner(
            skill_registry=skill_registry,
            motion_adapter=self.skill_adapter,
            config=self.config.get("transition_planner", {}),
        )
        runtime = self.config.get("runtime", {})
        self.output_root = Path(runtime.get("output_root", "outputs"))
        self.stop_on_failure = bool(runtime.get("stop_on_failure", True))
        self.reference_contract = self.config.get("reference_contract", {})
        monitor_config = self.config.get("execution_monitor", {}) or {}
        self.execution_monitor_enabled = bool(monitor_config.get("enabled", False))
        self.execution_monitor = (
            ExecutionMonitor(monitor_config) if self.execution_monitor_enabled else None
        )
        self.recovery_manager = (
            RecoveryManager(
                (monitor_config.get("recovery") or {}),
                skill_adapter=self.skill_adapter,
            )
            if self.execution_monitor_enabled
            else None
        )
        self.recovery_events = []
        self.runtime_events = []
        self.transition_diagnostics = []
        self.temporal_executions = []
        self.runtime_transition_replans = []
        self.pruned_segments = []
        self._last_recovery_strategy = None
        self._last_monitor_events = []
        self._recovery_insert_count = 0
        self._force_runtime_rematch = False
        self._last_recovery_context = None
        self._pending_runtime_replan = None
        self._pending_temporal_execution = None
        self._requested_skill_names = []
        self.asset_selections = []
        self._applied_perturbation_boundaries = set()

    def execute(self, skill_plan) -> list:
        self._initialize_tracker()
        self.recovery_events = []
        self.runtime_events = []
        self.transition_diagnostics = []
        self.temporal_executions = []
        self.runtime_transition_replans = []
        self.pruned_segments = []
        self._last_recovery_strategy = None
        self._last_monitor_events = []
        self._recovery_insert_count = 0
        self._force_runtime_rematch = False
        self._last_recovery_context = None
        self.asset_selections = []
        self._applied_perturbation_boundaries = set()
        self._pending_runtime_replan = None
        self._pending_temporal_execution = None
        task_output_dir = self.output_root / _short_path_id("trial", skill_plan.task_id)
        task_output_dir.mkdir(parents=True, exist_ok=True)
        (task_output_dir / "trial_manifest.json").write_text(
            json.dumps(
                {
                    "task_id": skill_plan.task_id,
                    "action_ids": [item.skill for item in skill_plan.sequence],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        results = []
        state = self._get_robot_state()
        previous_skill = None
        transition_count = 0
        self._requested_skill_names = [
            item.skill for item in skill_plan.sequence if str(getattr(item, "kind", "skill")) == "skill"
        ]

        stabilization_segment = self._build_initial_stabilization_segment(
            state, task_output_dir
        )
        if stabilization_segment is not None:
            if bool(self.config.get("initial_stabilization", {}).get("reset_to_stand_ready", False)):
                reset_fn = getattr(self.tracker_adapter, "reset_to_reference_frame", None)
                if reset_fn is not None:
                    reset_fn(stabilization_segment.reference_frames)
                    state = self._get_robot_state()
            stabilization_result = self._execute_segment(stabilization_segment, task_output_dir)
            results.append(stabilization_result)
            state = stabilization_result.final_state
            if not stabilization_result.success and self.stop_on_failure:
                self._write_summary(skill_plan.task_id, results, task_output_dir)
                return results

        for index, item in enumerate(skill_plan.sequence, start=1):
            if getattr(item, "status", "ready") not in {"ready", "generated"}:
                self._record_runtime_event(
                    task_output_dir,
                    {
                        "event_type": "sequence_item_skipped",
                        "segment_id": f"sequence_{index:03d}_{item.skill}",
                        "status": getattr(item, "status", "unknown"),
                        "skill": item.skill,
                        "failure_reason": getattr(item, "failure_reason", None),
                    },
                )
                if getattr(item, "status", "") == "pruned_non_executable":
                    self._record_pruned_segment(
                    task_output_dir,
                    {
                        "segment_id": f"sequence_{index:03d}_{item.skill}",
                        "skill": item.skill,
                        "kind": str(getattr(item, "kind", "skill")),
                            "source_start_frame": int(getattr(item, "source_start_frame", 0) or 0),
                            "source_end_frame_exclusive": int(
                                getattr(item, "source_end_frame_exclusive", 0) or 0
                            ),
                            "actual_frame_count": int(
                                getattr(item, "remaining_frame_count", None)
                                if getattr(item, "remaining_frame_count", None) is not None
                                else max(
                                    0,
                                    int(getattr(item, "end_frame_exclusive", 0) or 0)
                                    - int(getattr(item, "start_frame", 0) or 0),
                                )
                            ),
                            "rematch_candidate": None,
                            "fallback_attempts": [],
                            "prune_reason": str(
                                getattr(item, "prune_reason", None)
                                or getattr(item, "failure_reason", None)
                                or "insufficient_reference_frames"
                            ),
                            "task_semantics_affected": bool(
                                str(getattr(item, "kind", "skill")) == "skill"
                            ),
                            "original_skill": getattr(item, "original_skill", None) or item.skill,
                            "original_frame_range": getattr(item, "original_frame_range", None)
                            or {
                                "start_frame": int(getattr(item, "source_start_frame", 0) or 0),
                                "end_frame_exclusive": int(
                                    getattr(item, "source_end_frame_exclusive", 0) or 0
                                ),
                            },
                            "remaining_frame_count": getattr(item, "remaining_frame_count", None),
                            "task_semantic_impact": getattr(item, "task_semantic_impact", None),
                            "status": "pruned_non_executable",
                        },
                    )
                continue
            kind = str(getattr(item, "kind", "skill") or "skill")
            skill_spec = self.skill_registry.get(item.skill)
            skill_spec, generation = self._prepare_skill_spec(
                item.skill,
                skill_spec,
                task_output_dir,
                f"{kind}_{index:03d}_{item.skill}",
                robot_state=state,
            )
            motion = self._load_motion_for_skill(item.skill, skill_spec)
            match = self._select_match_for_item(state, skill_spec, motion, item)
            target_frame_idx = int(getattr(item, "entry_frame_hint", None) or match.start_frame)
            if self._pending_runtime_replan is not None and previous_skill is None:
                self._record_runtime_replan(
                    task_output_dir,
                    target_skill=item.skill,
                    final_state=state,
                    match=match,
                    target_frame_idx=int(match.start_frame),
                )

            if kind != "bridge" and previous_skill is not None:
                transition_count += 1
                state = self._apply_boundary_perturbation(
                    transition_count, state, task_output_dir
                )
                fallback_spec = self.transition_registry.get(previous_skill, item.skill)
                transition_plan = self.transition_planner.plan(
                    fallback_spec=fallback_spec,
                    robot_state=state,
                    next_skill_spec=skill_spec,
                    next_motion=motion,
                    match=match,
                )
                transition_spec = transition_plan.spec
                selected_entry = getattr(transition_spec, "selected_entry_motion_frame", None)
                if selected_entry is not None:
                    target_frame_idx = int(selected_entry)
                    match = dataclasses.replace(match, start_frame=target_frame_idx)
                tag = f"transition_{transition_count:03d}_{previous_skill}_to_{item.skill}"

                if transition_plan.decision == "reject":
                    rejection = ExecutionResult(
                        segment_id=tag,
                        segment_type="transition",
                        skill_name=None,
                        success=False,
                        final_state=state,
                        num_frames=0,
                        failed_reason="transition_rejected",
                        diagnostics=transition_plan.diagnostics,
                        transition_plan=dataclasses.asdict(transition_plan),
                    )
                    results.append(rejection)
                    self.transition_diagnostics.append({
                        "transition_id": tag,
                        "mode": "reject",
                        "from_skill": previous_skill,
                        "to_skill": item.skill,
                        **transition_plan.diagnostics,
                    })
                    self._write_transition_diagnostics(task_output_dir)
                    self._write_summary(skill_plan.task_id, results, task_output_dir)
                    return results
                elif transition_spec.mode == "bridge":
                    selected_transitions = list(
                        transition_plan.diagnostics.get("selected_transitions") or []
                    )
                    for bridge_index, selected_bridge in enumerate(selected_transitions, 1):
                        if int(selected_bridge["entry_frame"]) >= int(selected_bridge["exit_frame"]):
                            raise ValueError(
                                "invalid transition bridge frame range "
                                f"[{selected_bridge['entry_frame']}, {selected_bridge['exit_frame'] + 1})"
                            )
                        bridge_action = str(selected_bridge["action_id"])
                        bridge_spec = self.skill_registry.get(bridge_action)
                        seam_spec = dataclasses.replace(
                            transition_spec,
                            from_skill=previous_skill if bridge_index == 1 else str(selected_transitions[bridge_index - 2]["action_id"]),
                            to_skill=bridge_action,
                            mode="interpolation",
                            bridge_skill=None,
                            num_frames=int(transition_spec.pre_bridge_interp_frames or 24),
                            selected_entry_motion_frame=int(selected_bridge["entry_frame"]),
                        )
                        seam = self.transition_builder.build_transition(seam_spec, state, bridge_spec)
                        seam.segment_id = f"{tag}_seam_{bridge_index:02d}"
                        self._attach_transition_plan(seam, transition_plan)
                        seam_result = self._execute_segment(seam, task_output_dir)
                        results.append(seam_result)
                        state = seam_result.final_state
                        if not seam_result.success:
                            self._write_summary(skill_plan.task_id, results, task_output_dir)
                            return results

                        body = self._build_retrieved_bridge_body(
                            str(selected_bridge["asset_id"]),
                            [int(selected_bridge["entry_frame"]), int(selected_bridge["exit_frame"]) + 1],
                            state,
                            action_id=bridge_action,
                            from_skill=seam_spec.from_skill,
                            to_skill=item.skill,
                        )
                        body.segment_id = f"{tag}_bridge_{bridge_index:02d}_{bridge_action}"
                        self._attach_transition_plan(body, transition_plan)
                        body_result = self._execute_segment(body, task_output_dir)
                        results.append(body_result)
                        state = body_result.final_state
                        if not body_result.success:
                            self._write_summary(skill_plan.task_id, results, task_output_dir)
                            return results

                    post_spec = dataclasses.replace(
                        transition_spec,
                        from_skill=str(selected_transitions[-1]["action_id"]),
                        mode="interpolation",
                        bridge_skill=None,
                        num_frames=int(transition_spec.post_bridge_interp_frames or 24),
                    )
                    post_seg = self.transition_builder.build_transition(
                        post_spec, state, skill_spec, target_frame_idx=target_frame_idx
                    )
                    post_seg.segment_id = f"{tag}_post"
                    self._attach_transition_plan(post_seg, transition_plan)
                    future_frames = self._prepare_skill_frames(
                        motion,
                        match,
                        self._reference_tail_state(post_seg.reference_frames),
                        item,
                    )
                    self._attach_transition_metrics(post_seg, future_frames, "hermite")
                    post_result = self._execute_segment(
                        post_seg,
                        task_output_dir,
                        future_reference_frames=future_frames,
                        next_entry_context=(item.skill, target_frame_idx),
                    )
                    results.append(post_result)
                    state = post_result.final_state
                    if not post_result.success:
                        self._write_summary(skill_plan.task_id, results, task_output_dir)
                        return results
                else:
                    transition_segment = self.transition_builder.build_transition(
                        transition_spec, state, skill_spec, target_frame_idx=target_frame_idx,
                    )
                    transition_segment.segment_id = tag
                    self._attach_transition_plan(transition_segment, transition_plan)
                    future_frames = self._prepare_skill_frames(
                        motion,
                        match,
                        self._reference_tail_state(transition_segment.reference_frames),
                        item,
                    )
                    self._attach_transition_metrics(
                        transition_segment,
                        future_frames,
                        transition_spec.interpolation_mode,
                    )
                    result = self._execute_segment(
                        transition_segment,
                        task_output_dir,
                        future_reference_frames=future_frames,
                        next_entry_context=(item.skill, target_frame_idx),
                    )
                    results.append(result)
                    state = result.final_state
                    if (
                        not result.success
                        and str(result.failed_reason or "") == "pruned_non_executable"
                    ):
                        previous_skill = None
                        continue
                    recovered, state, stop_run = self._recover_after_successful_segment(
                        transition_segment,
                        state,
                        task_output_dir,
                        results,
                    )
                    if stop_run:
                        self._write_summary(skill_plan.task_id, results, task_output_dir)
                        return results
                    if recovered is not None:
                        self._queue_runtime_replan(
                            transition_segment.segment_id,
                            pre_recovery_entry_frame=target_frame_idx,
                            recovery_result=recovered,
                        )
                        previous_skill = None
                        self._force_runtime_rematch = True
                    if not result.success and (recovered is None or not recovered.success) and self.stop_on_failure:
                        self._write_summary(skill_plan.task_id, results, task_output_dir)
                        return results

            if (
                kind != "bridge"
                and previous_skill is not None
                and transition_plan.reason == "compatibility_reject_hermite_fallback"
                and bool(self.config.get("matching", {}).get("rematch_after_transition", False))
            ):
                self._force_runtime_rematch = True
            if self._force_runtime_rematch:
                match = self._select_match_for_item(state, skill_spec, motion, item)
                matching = self.config.get("matching", {})
                if bool(matching.get("contact_align_after_transition", False)):
                    live = self._get_runtime_diagnostics(state).get("foot_contacts") or {}
                    skill = self.skill_adapter.load_skill(item.skill)
                    features = skill.features or {}
                    left = np.asarray(features.get("left_foot_contact", []))
                    right = np.asarray(features.get("right_foot_contact", []))
                    confidence = np.asarray(features.get("foot_contact_confidence", []))
                    if (
                        {"left", "right"} <= live.keys()
                        and left.size
                        and right.size
                        and np.any(confidence > 0.0)
                    ):
                        match = dataclasses.replace(
                            match,
                            start_frame=contact_aligned_frame(
                                match.start_frame,
                                skill_spec.default_start_frame,
                                min(
                                    int(skill_spec.default_start_frame)
                                    + int(matching.get("search_window", 60)),
                                    int(match.end_frame or motion.num_frames) - 1,
                                ),
                                left,
                                right,
                                live,
                            ),
                            reason=f"{match.reason}+contact_phase",
                        )
                target_frame_idx = int(getattr(item, "entry_frame_hint", None) or match.start_frame)
                self._record_runtime_replan(
                    task_output_dir,
                    target_skill=item.skill,
                    final_state=state,
                    match=match,
                    target_frame_idx=int(match.start_frame),
                )
            skill_frames = self._prepare_skill_frames(motion, match, state, item)
            next_entry_context = None
            if kind == "bridge" and index < len(skill_plan.sequence):
                next_item = skill_plan.sequence[index]
                if getattr(next_item, "status", "ready") in {"ready", "generated"}:
                    next_entry_context = (
                        next_item.skill,
                        int(
                            getattr(next_item, "entry_frame_hint", None)
                            or getattr(next_item, "source_start_frame", None)
                            or 0
                        ),
                    )

            metadata = {
                "motion_source": self._motion_source_block(item.skill, skill_spec)
            }
            if self.asset_selections:
                latest = self.asset_selections[-1]
                if latest.get("action_id") == item.skill:
                    metadata["asset_selection"] = latest
            if generation.get("generated"):
                metadata["trajectory_generation"] = generation
            metadata["runtime_entry_window"] = {
                "source_start_frame": int(
                    getattr(item, "source_start_frame", None)
                    if getattr(item, "source_start_frame", None) is not None
                    else match.start_frame
                ),
                "source_end_frame_exclusive": int(
                    getattr(item, "source_end_frame_exclusive", None)
                    if getattr(item, "source_end_frame_exclusive", None) is not None
                    else (match.end_frame or motion.num_frames)
                ),
                "entry_frame_hint": (
                    int(getattr(item, "entry_frame_hint"))
                    if getattr(item, "entry_frame_hint", None) is not None
                    else None
                ),
                "reference_fps": float(self.reference_fps),
                "source_fps": float(getattr(item, "source_fps", None) or motion.fps),
            }
            if getattr(item, "temporal_contract", None):
                metadata["temporal_contract"] = dict(item.temporal_contract)
            if kind == "bridge" and getattr(item, "bridge_for", None):
                metadata["bridge_for"] = dict(item.bridge_for)
                metadata["transition_plan"] = self._compiled_bridge_transition_plan(item)

            skill_segment = ReferenceSegment(
                segment_id=f"{kind}_{index:03d}_{item.skill}",
                segment_type=kind,
                skill_name=item.skill,
                reference_frames=skill_frames,
                source_motion_path=f"skill:{skill_spec.library_entry}",
                start_frame=match.start_frame,
                end_frame=match.end_frame,
                target_duration=item.duration,
                timing=self._pending_timing_report,
                reason=match.reason,
                metadata=metadata,
            )
            result = self._execute_segment(
                skill_segment,
                task_output_dir,
                next_entry_context=next_entry_context,
            )
            results.append(result)
            state = result.final_state
            if kind != "bridge" and getattr(item, "temporal_contract", None):
                self._start_temporal_execution(
                    item=item,
                    result=result,
                    next_entry_context=next_entry_context,
                    task_output_dir=task_output_dir,
                )
            elif kind == "bridge" and getattr(item, "bridge_for", None):
                self._finalize_temporal_execution(
                    transition_result=result,
                    bridge_for=dict(item.bridge_for),
                    task_output_dir=task_output_dir,
                )
            if not result.success:
                if str(result.failed_reason or "") == "pruned_non_executable":
                    previous_skill = None
                    continue
                recovery_result = self._attempt_recovery(
                    skill_segment, state, task_output_dir
                )
                if recovery_result is not None:
                    results.append(recovery_result)
                    state = recovery_result.final_state
                    if recovery_result.success:
                        self._queue_runtime_replan(
                            skill_segment.segment_id,
                            pre_recovery_entry_frame=int(
                                (next_entry_context or (None, match.start_frame))[1]
                            ),
                            recovery_result=recovery_result,
                        )
                        # Resume the remaining sequence from the recovered safe
                        # state; the next skill is entry-matched directly from
                        # it (no configured transition from a recovery skill).
                        self._force_runtime_rematch = True
                        previous_skill = None
                        continue
                elif self._last_recovery_strategy == "replan_remaining_skills":
                    # Drop the failed skill and continue with the rest from the
                    # current (safe) state instead of stopping.
                    previous_skill = None
                    continue
                elif self._last_recovery_strategy == "safe_stop":
                    self._write_summary(skill_plan.task_id, results, task_output_dir)
                    return results
                if recovery_result is None and self._step_fallback(item) == "recover_to_stand":
                    # Top-layer fallback.on_failure -> runtime recovery loop, even when
                    # the execution monitor / executable recovery is disabled.
                    bridge_result = self._recover_to_stand(
                        skill_segment, state, task_output_dir
                    )
                    if bridge_result is not None:
                        results.append(bridge_result)
                        state = bridge_result.final_state
                        if bridge_result.success:
                            self._queue_runtime_replan(
                                skill_segment.segment_id,
                                pre_recovery_entry_frame=int(
                                    (next_entry_context or (None, match.start_frame))[1]
                                ),
                                recovery_result=bridge_result,
                            )
                            self._force_runtime_rematch = True
                            previous_skill = None
                            continue
                if self.stop_on_failure:
                    self._write_summary(skill_plan.task_id, results, task_output_dir)
                    return results
            else:
                recovered, state, stop_run = self._recover_after_successful_segment(
                    skill_segment,
                    state,
                    task_output_dir,
                    results,
                )
                if stop_run:
                    self._write_summary(skill_plan.task_id, results, task_output_dir)
                    return results
                if recovered is not None:
                    self._queue_runtime_replan(
                        skill_segment.segment_id,
                        pre_recovery_entry_frame=int(
                            (next_entry_context or (None, match.start_frame))[1]
                        ),
                        recovery_result=recovered,
                    )
                    previous_skill = None
                    self._force_runtime_rematch = True
                    continue
            previous_skill = None if kind == "bridge" else item.skill

        self._finalize_temporal_execution(
            transition_result=None,
            bridge_for=None,
            task_output_dir=task_output_dir,
        )
        self._write_summary(skill_plan.task_id, results, task_output_dir)
        return results

    def _apply_boundary_perturbation(self, boundary_index, state, task_output_dir):
        specs = list(self.config.get("experiment_perturbations") or [])
        if boundary_index in self._applied_perturbation_boundaries:
            return state
        spec = next(
            (item for item in specs if int(item.get("boundary_index", -1)) == boundary_index),
            None,
        )
        if spec is None:
            return state
        apply = getattr(self.tracker_adapter, "apply_perturbation", None)
        if not callable(apply):
            raise RuntimeError("configured experiment perturbation requires runner.apply_perturbation")
        realized = apply(dict(spec))
        self._applied_perturbation_boundaries.add(boundary_index)
        self._record_runtime_event(
            task_output_dir,
            {
                "event_type": "perturbation_injected",
                "boundary_index": int(boundary_index),
                "perturbation": realized,
            },
        )
        return self._get_robot_state()

    def _attempt_recovery(self, failed_segment, state, task_output_dir):
        """N8 recovery insertion: execute one gated recovery Skill.

        Returns the recovery ExecutionResult, or None when recovery does not
        execute (log-only mode, gates failed, or no Skill adapter) --
        in which case the caller keeps the original stop_on_failure behavior.
        """
        self._last_recovery_strategy = None
        if self.recovery_manager is None or not getattr(
            self.recovery_manager, "executable", False
        ):
            return None
        if self.skill_adapter is None:
            return None
        self._prepare_recovery_candidates(task_output_dir, failed_segment.segment_id)
        decisions = self.recovery_manager.decide(
            self._last_monitor_events, failed_segment.segment_id, state
        )
        executable = [d for d in decisions if d.get("execute")]
        if decisions:
            self.recovery_events.append(
                {
                    "segment_id": failed_segment.segment_id,
                    "recovery_decisions": decisions,
                }
            )
            self._write_recovery_events(task_output_dir)
        if not executable:
            # No insertion, but a non-executing strategy (safe_stop / replan) still
            # governs how the caller proceeds.
            for decision in decisions:
                if decision.get("strategy") in {"safe_stop", "replan_remaining_skills"}:
                    self._last_recovery_strategy = decision.get("strategy")
                    break
            return None
        decision = executable[0]
        self._last_recovery_strategy = decision.get("strategy")
        skill_name = decision["skill"]
        self._last_recovery_context = {
            "trigger_segment": failed_segment.segment_id,
            "trigger_event": decision.get("event_type"),
            "recovery_skill": skill_name,
        }

        skill = self.skill_adapter.load_skill(skill_name)
        motion = self.skill_adapter.load_for_skill(skill_name)
        start_frame = int(skill.boundaries.entry_window_start or 0)
        end_frame = int(motion.num_frames)
        recovery_frames = self._prepare_skill_frames(
            motion,
            _RecoveryMatch(start_frame=start_frame, end_frame=end_frame),
            state,
        )
        self._recovery_insert_count += 1
        recovery_asset_id = self.skill_adapter.entry_for_skill(skill_name)
        segment = ReferenceSegment(
            segment_id=f"recovery_{self._recovery_insert_count:03d}_{skill_name}",
            segment_type="recovery",
            skill_name=skill_name,
            reference_frames=recovery_frames,
            source_motion_path=f"skill:{recovery_asset_id}",
            start_frame=start_frame,
            end_frame=end_frame,
            reason=decision.get("reason"),
            metadata={
                "recovery_decision": decision,
                "trigger_segment": failed_segment.segment_id,
                "motion_source": self._motion_source_block(skill_name),
            },
        )
        result = self._execute_segment(segment, task_output_dir)
        self.recovery_events.append(
            {
                "segment_id": segment.segment_id,
                "recovery_insertion": {
                    "action_id": result.action_id,
                    "asset_id": result.asset_id,
                    "trigger_segment": failed_segment.segment_id,
                    "decision": decision,
                    "inserted_segment": segment.segment_id,
                    "resume": {
                        "recovery_success": bool(result.success),
                        "rematch_next_skill": bool(
                            decision.get("rematch_next_skill", True)
                        ),
                        "previous_skill_reset": True,
                    },
                },
            }
        )
        self._write_recovery_events(task_output_dir)
        return result

    @staticmethod
    def _step_fallback(item) -> str:
        fallback = getattr(item, "fallback", None) or {}
        return str(fallback.get("on_failure", "")).strip()

    def _recover_to_stand(self, failed_segment, state, task_output_dir, bridge_skill="stable_stand_bridge"):
        """Step-level fallback.on_failure == 'recover_to_stand': bring the robot
        back to a stable standing pose via the stand bridge Skill and let
        the caller resume the remaining sequence. Returns the recovery
        ExecutionResult, or None when the bridge skill is unavailable."""
        if bridge_skill not in getattr(self.skill_registry, "skills", {}):
            return None
        if self.skill_adapter is None:
            return None
        skill = self.skill_adapter.load_skill(bridge_skill)
        motion = self.skill_adapter.load_for_skill(bridge_skill)
        self._last_recovery_context = {
            "trigger_segment": failed_segment.segment_id,
            "trigger_event": "step_fallback_recover_to_stand",
            "recovery_skill": bridge_skill,
        }
        start_frame = int(skill.boundaries.entry_window_start or 0)
        end_frame = int(motion.num_frames)
        recovery_frames = self._prepare_skill_frames(
            motion, _RecoveryMatch(start_frame=start_frame, end_frame=end_frame), state
        )
        self._recovery_insert_count += 1
        recovery_asset_id = self.skill_adapter.entry_for_skill(bridge_skill)
        segment = ReferenceSegment(
            segment_id=f"recovery_{self._recovery_insert_count:03d}_{bridge_skill}",
            segment_type="recovery",
            skill_name=bridge_skill,
            reference_frames=recovery_frames,
            source_motion_path=f"skill:{recovery_asset_id}",
            start_frame=start_frame,
            end_frame=end_frame,
            reason="step_fallback_recover_to_stand",
            metadata={
                "recovery_decision": {
                    "strategy": "recover_to_stand",
                    "action": "insert_recovery_segment",
                    "skill": bridge_skill,
                    "source": "step_fallback",
                },
                "trigger_segment": failed_segment.segment_id,
                "motion_source": self._motion_source_block(bridge_skill),
            },
        )
        result = self._execute_segment(segment, task_output_dir)
        self.recovery_events.append(
            {
                "segment_id": segment.segment_id,
                "recovery_insertion": {
                    "action_id": result.action_id,
                    "asset_id": result.asset_id,
                    "trigger_segment": failed_segment.segment_id,
                    "decision": {"strategy": "recover_to_stand", "source": "step_fallback"},
                    "inserted_segment": segment.segment_id,
                    "resume": {
                        "recovery_success": bool(result.success),
                        "rematch_next_skill": True,
                        "previous_skill_reset": True,
                    },
                },
            }
        )
        self._write_recovery_events(task_output_dir)
        return result

    def _select_match_for_item(self, state, skill_spec, motion, item):
        hint = getattr(item, "entry_frame_hint", None)
        if hint is not None and not self._force_runtime_rematch:
            start_frame = max(0, min(int(hint), int(motion.num_frames) - 1))
            if (
                getattr(item, "source_start_frame", None) is not None
                and getattr(item, "source_end_frame_exclusive", None) is not None
            ):
                requested = max(
                    1,
                    int(item.source_end_frame_exclusive) - int(item.source_start_frame),
                )
                end_frame = min(int(motion.num_frames), start_frame + requested)
            else:
                end_frame = int(getattr(item, "source_end_frame_exclusive", None) or motion.num_frames)
            return _RecoveryMatch(
                start_frame=start_frame,
                end_frame=max(start_frame + 1, end_frame),
                reason="compiled_entry_frame_hint",
            )
        if (
            not self._force_runtime_rematch
            and getattr(item, "source_start_frame", None) is not None
            and getattr(item, "source_end_frame_exclusive", None) is not None
        ):
            return _RecoveryMatch(
                start_frame=int(item.source_start_frame),
                end_frame=int(item.source_end_frame_exclusive),
            )
        hinted_skill = skill_spec
        if hint is not None:
            hinted_skill = dataclasses.replace(skill_spec, default_start_frame=int(hint))
        self._force_runtime_rematch = False
        return self.matcher.select(
            robot_state=state,
            skill_spec=hinted_skill,
            motion=motion,
            duration=item.duration,
        )

    def _recover_after_successful_segment(self, segment, state, task_output_dir, results):
        if self.recovery_manager is None or not getattr(self.recovery_manager, "executable", False):
            return None, state, False
        trigger_events = getattr(self.recovery_manager, "trigger_events", set())
        event_types = {event.event_type for event in self._last_monitor_events}
        if not (event_types & trigger_events):
            return None, state, False
        recovery_result = self._attempt_recovery(segment, state, task_output_dir)
        if recovery_result is not None:
            results.append(recovery_result)
            return recovery_result, recovery_result.final_state, False
        if self._last_recovery_strategy == "safe_stop":
            return None, state, True
        return None, state, False

    def _resolve_loopable(self, item) -> bool:
        if item is not None and item.loopable is not None:
            return bool(item.loopable)
        try:
            return self.skill_adapter.load_skill(item.skill).role.skill_type == "locomotion"
        except Exception:  # noqa: BLE001 - default to non-cyclic when role is unavailable
            return False

    def _prepare_skill_frames(self, motion, match, anchor_state, item=None) -> ReferenceFrames:
        self._pending_timing_report = None
        loopable = self._resolve_loopable(item) if item is not None else False
        needs_loop = False
        explicit_frames = None
        if (
            item is not None
            and getattr(item, "start_frame", None) is not None
            and getattr(item, "end_frame_exclusive", None) is not None
        ):
            explicit_frames = max(1, int(item.end_frame_exclusive) - int(item.start_frame))
        if item is not None and item.duration is not None and loopable:
            needed = int(round(float(item.duration) * float(self.reference_fps)))
            avail = int(motion.num_frames) - int(match.start_frame)
            needs_loop = needed > avail
        if item is not None and (
            explicit_frames is not None
            or timing_requested(item.duration, item.speed, item.start_offset)
            or needs_loop
            or abs(float(motion.fps) - float(self.reference_fps)) > 1e-3
        ):
            skill_frames, report = apply_timing(
                motion,
                start_frame=match.start_frame,
                base_end_frame=match.end_frame,
                fps=motion.fps,
                duration=item.duration,
                speed=item.speed,
                start_offset=item.start_offset,
                loopable=loopable,
                output_fps=self.reference_fps,
                requested_frames=explicit_frames,
            )
            self._pending_timing_report = dataclasses.asdict(report)
        else:
            skill_frames = slice_motion_to_reference_frames(
                motion,
                match.start_frame,
                match.end_frame,
            )
        if self.reference_contract.get("reanchor_skill_clip") is True:
            skill_frames = reanchor_reference_frames(
                skill_frames,
                anchor_state,
                {
                    "root_reference_mode": self.reference_contract.get(
                        "root_reference_mode", "root_relative"
                    ),
                    "reanchor_yaw_only": self.reference_contract.get(
                        "reanchor_yaw_only", True
                    ),
                },
            )
        return skill_frames

    def _build_initial_stabilization_segment(
        self, state, task_output_dir: Path
    ) -> Optional[ReferenceSegment]:
        config = self.config.get("initial_stabilization", {})
        if not bool(config.get("enabled", False)):
            return None

        stand_skill_name = config.get("stand_ready_skill", "stable_stand_bridge")
        blend_frames = int(config.get("blend_frames", 20))
        hold_frames = int(config.get("hold_frames", 40))
        if blend_frames <= 0 and hold_frames <= 0:
            return None

        stand_skill = self.skill_registry.get(stand_skill_name)
        stand_skill, generation = self._prepare_skill_spec(
            stand_skill_name,
            stand_skill,
            task_output_dir,
            "stabilization_000_stand_ready",
            robot_state=state,
        )
        stand_motion = self._load_motion_for_skill(stand_skill_name, stand_skill)
        stand_idx = int(stand_skill.default_start_frame)
        stand_frame = get_kinematic_frame(stand_motion, stand_idx)
        anchored_stand = reanchor_kinematic_frame(stand_frame, state)
        if bool(config.get("preserve_initial_root_height", True)):
            anchored_stand.root_pos = anchored_stand.root_pos.copy()
            anchored_stand.root_pos[2] = np.asarray(state.root_pos, dtype=np.float32)[2]
        reset_to_stand_ready = bool(config.get("reset_to_stand_ready", False))

        parts = []
        if reset_to_stand_ready:
            parts.append(
                interpolate_reference_frames(
                    anchored_stand,
                    anchored_stand,
                    num_frames=max(1, blend_frames + hold_frames),
                    fps=stand_motion.fps,
                )
            )
        elif blend_frames > 0:
            parts.append(
                interpolate_reference_frames(
                    state,
                    anchored_stand,
                    num_frames=blend_frames,
                    fps=stand_motion.fps,
                )
            )
        if not reset_to_stand_ready and hold_frames > 0:
            parts.append(
                interpolate_reference_frames(
                    anchored_stand,
                    anchored_stand,
                    num_frames=hold_frames,
                    fps=stand_motion.fps,
                )
            )

        return ReferenceSegment(
            segment_id="stabilization_000_stand_ready",
            segment_type="stabilization",
            skill_name=stand_skill_name,
            reference_frames=concat_reference_frames(parts),
            source_motion_path=f"skill:{stand_skill.library_entry}",
            start_frame=stand_idx,
            end_frame=stand_idx,
            transition_type="initial_stabilization",
            reason="hold_stand_ready_before_first_skill",
            metadata={
                "blend_frames": blend_frames,
                "hold_frames": hold_frames,
                "stand_ready_skill": stand_skill_name,
                "control_mode": config.get("control_mode", "policy"),
                "action_ramp_steps": int(config.get("action_ramp_frames", 0)),
                "motion_source": self._motion_source_block(stand_skill_name, stand_skill),
                **(
                    {"trajectory_generation": generation}
                    if generation.get("generated")
                    else {}
                ),
            },
        )

    def _initialize_tracker(self) -> None:
        self.tracker_adapter.initialize()

    def _get_robot_state(self) -> RobotState:
        return self.tracker_adapter.get_state().to_robot_state()

    @staticmethod
    def _summary_status(*, requested_skill_count: int, impacted_skills: set[str], failed_results: list) -> str:
        if len(impacted_skills) >= max(1, requested_skill_count):
            return "FAILED"
        if impacted_skills:
            return "PARTIAL"
        if failed_results:
            return "FAILED"
        return "PASS"

    def _record_pruned_segment(self, task_output_dir: Path, record: dict) -> None:
        self.pruned_segments.append(record)
        self._write_pruned_segments(task_output_dir)

    def _record_non_executable_replan(
        self,
        *,
        task_output_dir: Path,
        segment: ReferenceSegment,
        diagnostic_code: str,
        actual_frame_count: int,
        rematch_candidate: Optional[int],
        fallback_attempts: list[dict],
        accepted: bool,
    ) -> dict:
        runtime_window = dict((segment.metadata or {}).get("runtime_entry_window") or {})
        record = {
            "segment_id": segment.segment_id,
            "skill": segment.skill_name,
            "kind": segment.segment_type,
            "diagnostic_code": diagnostic_code,
            "source_start_frame": runtime_window.get("source_start_frame", segment.start_frame),
            "source_end_frame_exclusive": runtime_window.get("source_end_frame_exclusive", segment.end_frame),
            "actual_frame_count": int(actual_frame_count),
            "rematch_candidate": rematch_candidate,
            "fallback_attempts": list(fallback_attempts),
            "accepted": bool(accepted),
            "rejection_reason": "" if accepted else diagnostic_code,
        }
        self.runtime_transition_replans.append(record)
        self._write_runtime_transition_replans(task_output_dir)
        return record

    def _try_runtime_entry_fallback(self, segment: ReferenceSegment, actual_frame_count: int):
        runtime_window = dict((segment.metadata or {}).get("runtime_entry_window") or {})
        if segment.skill_name is None or not runtime_window:
            return None, []

        skill_spec = self.skill_registry.get(segment.skill_name)
        motion = self._load_motion_for_skill(segment.skill_name, skill_spec)
        source_end = int(runtime_window.get("source_end_frame_exclusive") or motion.num_frames)
        requested_start = int(runtime_window.get("source_start_frame", segment.start_frame or 0))
        if source_end > int(motion.num_frames):
            source_end = int(motion.num_frames)
        fallback_attempts = []
        candidate = min(requested_start, source_end - 1) - 1
        top_k = int((self.config.get("matching") or {}).get("search_window", 12))

        # ponytail: fallback rebuild uses the raw remaining tail window; upgrade to timing-aware rebuild if timed entries start depending on this path.
        for _ in range(max(1, top_k)):
            if candidate < 0:
                break
            candidate_frame_count = max(0, source_end - candidate)
            attempt = {
                "candidate_start_frame": int(candidate),
                "candidate_end_frame_exclusive": int(source_end),
                "candidate_frame_count": int(candidate_frame_count),
                "accepted": bool(candidate_frame_count >= 2),
            }
            fallback_attempts.append(attempt)
            if candidate_frame_count >= 2:
                rebuilt = slice_motion_to_reference_frames(motion, candidate, source_end)
                if self.reference_contract.get("reanchor_skill_clip") is True:
                    rebuilt = reanchor_reference_frames(
                        rebuilt,
                        self._get_robot_state(),
                        {
                            "root_reference_mode": self.reference_contract.get(
                                "root_reference_mode", "root_relative"
                            ),
                            "reanchor_yaw_only": self.reference_contract.get(
                                "reanchor_yaw_only", True
                            ),
                        },
                    )
                segment.reference_frames = rebuilt
                segment.start_frame = int(candidate)
                segment.end_frame = int(source_end)
                updated_window = dict(runtime_window)
                updated_window["source_start_frame"] = int(candidate)
                updated_window["fallback_attempts"] = list(fallback_attempts)
                updated_window["rematch_candidate"] = int(candidate)
                segment.metadata = {**(segment.metadata or {}), "runtime_entry_window": updated_window}
                return int(candidate), fallback_attempts
            candidate -= 1
        return None, fallback_attempts

    def _guard_segment_before_track(
        self,
        segment: ReferenceSegment,
        task_output_dir: Path,
    ) -> Optional[dict]:
        diagnostics = validate_reference_frames(
            segment.reference_frames,
            segment_id=segment.segment_id,
            skill=segment.skill_name,
            kind=segment.segment_type,
        )
        if not diagnostics:
            return None

        actual_frame_count = reference_frame_count(segment.reference_frames)
        rematch_candidate, fallback_attempts = self._try_runtime_entry_fallback(
            segment,
            actual_frame_count,
        )
        if rematch_candidate is not None:
            self._record_runtime_event(
                task_output_dir,
                {
                    "event_type": "entry_invalid",
                    "segment_id": segment.segment_id,
                    "skill": segment.skill_name,
                    "kind": segment.segment_type,
                    "actual_frame_count": int(actual_frame_count),
                    "rematch_candidate": int(rematch_candidate),
                    "fallback_attempts": list(fallback_attempts),
                },
            )
            self._record_non_executable_replan(
                task_output_dir=task_output_dir,
                segment=segment,
                diagnostic_code="entry_invalid",
                actual_frame_count=actual_frame_count,
                rematch_candidate=int(rematch_candidate),
                fallback_attempts=fallback_attempts,
                accepted=True,
            )
            return None

        diagnostic = build_diagnostic(
            "non_executable_segment",
            "runtime refused to call tracker with fewer than two reference frames",
            segment_id=segment.segment_id,
            skill=segment.skill_name,
            kind=segment.segment_type,
            source_start_frame=(segment.metadata or {}).get("runtime_entry_window", {}).get(
                "source_start_frame", segment.start_frame
            ),
            source_end_frame_exclusive=(segment.metadata or {}).get("runtime_entry_window", {}).get(
                "source_end_frame_exclusive", segment.end_frame
            ),
            actual_frame_count=int(actual_frame_count),
            rematch_candidate=None,
            fallback_attempts=list(fallback_attempts),
        )
        diagnostic["status"] = "pruned_non_executable"
        self._record_runtime_event(
            task_output_dir,
            {
                "event_type": "non_executable_segment",
                **diagnostic,
            },
        )
        self._record_non_executable_replan(
            task_output_dir=task_output_dir,
            segment=segment,
            diagnostic_code="non_executable_segment",
            actual_frame_count=actual_frame_count,
            rematch_candidate=None,
            fallback_attempts=fallback_attempts,
            accepted=False,
        )
        self._record_pruned_segment(
            task_output_dir,
            {
                "segment_id": segment.segment_id,
                "skill": segment.skill_name,
                "kind": segment.segment_type,
                "source_start_frame": diagnostic.get("source_start_frame"),
                "source_end_frame_exclusive": diagnostic.get("source_end_frame_exclusive"),
                "actual_frame_count": int(actual_frame_count),
                "rematch_candidate": None,
                "fallback_attempts": list(fallback_attempts),
                "prune_reason": str(diagnostic["code"]),
                "task_semantics_affected": bool(segment.segment_type == "skill"),
                "original_skill": segment.skill_name,
                "original_frame_range": {
                    "start_frame": int(diagnostic.get("source_start_frame") or 0),
                    "end_frame_exclusive": int(diagnostic.get("source_end_frame_exclusive") or 0),
                },
                "remaining_frame_count": int(actual_frame_count),
                "task_semantic_impact": "partial_or_failed"
                if segment.segment_type == "skill"
                else "none",
                "status": "pruned_non_executable",
            },
        )
        return diagnostic

    def _track_segment(
        self,
        reference_frames: ReferenceFrames,
        future_reference_frames: Optional[ReferenceFrames],
        kwargs: dict,
    ):
        kwargs = dict(kwargs)
        kwargs.pop("future_reference_frames", None)
        return self.tracker_adapter.track(
            CanonicalReference.from_reference_frames(reference_frames),
            future_reference=(
                CanonicalReference.from_reference_frames(future_reference_frames)
                if future_reference_frames is not None
                else None
            ),
            **kwargs,
        )

    def _load_motion_for_skill(self, skill_name: str, skill_spec):
        return self.skill_adapter.load_for_skill(skill_name)

    def _motion_source_block(self, skill_name: Optional[str], skill_spec=None) -> dict:
        if skill_name is not None:
            return self.skill_adapter.motion_source_block(skill_name)
        return {
            "type": "skill",
            "action_id": None,
            "asset_id": None,
            "source_type": "generated_reference",
            "source_asset": None,
            "role": None,
        }

    def _tracker_context(self, segment: ReferenceSegment) -> dict:
        source = (segment.metadata or {}).get("motion_source")
        if not source and segment.skill_name:
            source = self._motion_source_block(segment.skill_name)
        source = dict(source or {})
        action_id = str(source.get("action_id") or segment.skill_name or "")
        role = dict(source.get("role") or {})
        category = str((segment.metadata or {}).get("semantic_category") or "").lower()
        if not category:
            lowered = action_id.lower()
            if any(
                word in lowered
                for word in (
                    "dance", "wave", "clap", "sway", "gesture", "arm",
                    "sit", "ready", "pose", "posture",
                )
            ):
                category = "expressive"
            elif any(
                word in lowered
                for word in (
                    "kick", "jump", "fall", "fight", "punch", "crouch", "squat",
                    "throw", "catch", "cartwheel",
                )
            ):
                category = "dynamic"
            elif any(
                word in lowered
                for word in ("walk", "run", "jog", "turn", "side_step", "treadmill")
            ):
                category = "locomotion"
            elif role.get("skill_type") == "recovery":
                category = "recovery"
            elif role.get("skill_type") == "upper_body_gesture":
                category = "expressive"
            elif role.get("skill_type") in {"locomotion", "stabilization"}:
                category = "locomotion"
            else:
                category = "unknown"
        return {
            "skill_name": segment.skill_name,
            "action_id": action_id,
            "asset_id": str(source.get("asset_id") or ""),
            "category": category,
            "preferred_tracker": str(
                (segment.metadata or {}).get("preferred_tracker") or ""
            ),
        }

    def _prepare_skill_spec(
        self,
        skill_name: str,
        skill_spec,
        task_output_dir: Path,
        generation_label: str,
        robot_state=None,
    ):
        resolution = SkillResolver(
            library_root=str(
                getattr(skill_spec, "library_root", None)
                or self.skill_config.get("library_root", "assets/actions/skills")
            )
        ).resolve_skill(
            self.skill_registry,
            skill_name,
            entry_state=(
                {
                    "root_height": float(robot_state.root_pos[2]),
                    "root_lin_vel_norm": float(np.linalg.norm(robot_state.root_lin_vel)),
                    "root_lin_vel": np.asarray(robot_state.root_lin_vel).tolist(),
                    "root_quat": np.asarray(robot_state.root_quat).tolist(),
                    "dof_pos": np.asarray(robot_state.dof_pos).tolist(),
                }
                if robot_state is not None
                else None
            ),
            strategy=str((self.config.get("asset_selection") or {}).get("strategy", "priority")),
            fixed_asset_id=(self.config.get("asset_selection") or {}).get("fixed_asset_id"),
        )
        if resolution.status not in {"available", "generatable"}:
            raise TrajectoryGenerationError(f"{skill_name}: {resolution.message}")
        prepared = prepare_skill_source(
            repo_root=Path(__file__).resolve().parents[1],
            skill_name=skill_name,
            source_type=resolution.source_type,
            source_config=resolution.source_config,
            library_entry=resolution.asset_id or skill_name,
            library_root=resolution.library_root,
            runtime_output_root=task_output_dir / "runtime_skills",
            generation_label=generation_label,
        )
        self.skill_adapter.select(
            skill_name,
            prepared.library_entry,
            prepared.library_root,
        )
        selection = {
            "action_id": skill_name,
            "asset_id": prepared.library_entry,
            "strategy": resolution.selection_strategy,
            "reason": resolution.selection_reason,
            "elapsed_ns": resolution.selection_elapsed_ns,
            "candidates": resolution.candidates,
        }
        self.asset_selections.append(selection)
        if prepared.generation.get("generated"):
            skill_spec = dataclasses.replace(
                skill_spec,
                sources=[{
                    "source_type": "skill",
                    "asset_id": prepared.library_entry,
                    "skills_root": prepared.library_root,
                    "priority": 100,
                    "validation": {
                        "single_skill": {"status": "passed"},
                        "stand_transition": {"status": "passed"},
                    },
                }],
            )
            self.skill_registry.skills[skill_name] = skill_spec
        return skill_spec, prepared.generation

    def _prepare_recovery_candidates(
        self,
        task_output_dir: Path,
        trigger_segment_id: str,
    ) -> None:
        if self.recovery_manager is None:
            return
        candidate_names = []
        for name in list(self.recovery_manager.preferred_skills) + [self.recovery_manager.default_reentry_skill]:
            if name and name not in candidate_names:
                candidate_names.append(name)
        for name in candidate_names:
            if name not in getattr(self.skill_registry, "skills", {}):
                continue
            skill_spec = self.skill_registry.get(name)
            resolution = SkillResolver(
                library_root=str(
                    getattr(skill_spec, "library_root", None)
                    or self.skill_config.get("library_root", "assets/actions/skills")
                )
            ).resolve_skill(self.skill_registry, name)
            if resolution.source_type != "rl":
                continue
            try:
                self._prepare_skill_spec(
                    name,
                    skill_spec,
                    task_output_dir,
                    f"recovery_prepare_{trigger_segment_id}_{name}",
                )
            except TrajectoryGenerationError as exc:
                self._record_runtime_event(
                    task_output_dir,
                    {
                        "event_type": "trajectory_generation_failed",
                        "segment_id": trigger_segment_id,
                        "skill": name,
                        "reason": str(exc),
                    },
                )

    @staticmethod
    def _timing_duration_seconds(timing: Optional[dict]) -> float:
        if isinstance(timing, dict) and timing.get("realized_duration") is not None:
            return float(timing["realized_duration"])
        return 0.0

    def _compiled_bridge_transition_plan(self, item) -> Optional[dict]:
        bridge_for = dict(getattr(item, "bridge_for", None) or {})
        if not bridge_for:
            return None
        spec = self.transition_registry.get(
            bridge_for["from_skill"], bridge_for["to_skill"]
        )
        return {
            "decision": "compiled_transition_route",
            "reason": str((getattr(spec, "route", None) or {}).get("kind", "library_bridge")),
            "diagnostics": {
                "compiled_route_locked": True,
                "route": getattr(spec, "route", None),
                "preflight": getattr(spec, "preflight", None),
                "selected_exit_frame": getattr(spec, "selected_exit_frame", None),
                "selected_entry_frame": getattr(spec, "selected_entry_frame", None),
                "selected_exit_motion_frame": getattr(spec, "selected_exit_motion_frame", None),
                "selected_entry_motion_frame": getattr(spec, "selected_entry_motion_frame", None),
                "diagnostics": getattr(spec, "diagnostics", None),
            },
        }

    def _start_temporal_execution(
        self,
        *,
        item,
        result: ExecutionResult,
        next_entry_context,
        task_output_dir: Path,
    ) -> None:
        if self._pending_temporal_execution is not None:
            self._finalize_temporal_execution(
                transition_result=None,
                bridge_for=None,
                task_output_dir=task_output_dir,
            )
        contract = dict(getattr(item, "temporal_contract", None) or {})
        if not contract:
            return
        self._pending_temporal_execution = {
            "skill_name": item.skill,
            "segment_id": result.segment_id,
            "log_path": result.log_path,
            "next_skill": (next_entry_context or (None, None))[0],
            "temporal_contract": contract,
            "requested_active_duration_s": float(
                contract.get("target_s") or getattr(item, "duration", 0.0) or 0.0
            ),
            "actual_active_duration_s": self._timing_duration_seconds(result.timing)
            or float(getattr(item, "duration", 0.0) or 0.0),
        }
        self._write_temporal_report(task_output_dir)

    def _finalize_temporal_execution(
        self,
        *,
        transition_result: Optional[ExecutionResult],
        bridge_for,
        task_output_dir: Path,
    ) -> None:
        pending = self._pending_temporal_execution
        if pending is None:
            return
        if bridge_for is not None and pending["skill_name"] != bridge_for.get("from_skill"):
            return
        contract = dict(pending["temporal_contract"] or {})
        requested = float(pending["requested_active_duration_s"])
        actual = float(pending["actual_active_duration_s"])
        tolerance = float(contract.get("tolerance_s") or 0.0)
        budget = float(contract.get("transition_budget_s") or 0.0)
        transition_duration_s = (
            self._timing_duration_seconds(transition_result.timing)
            if transition_result is not None
            else 0.0
        )
        active_error_s = actual - requested
        within_tolerance = abs(active_error_s) <= tolerance + 1e-6
        budget_exceeded = transition_duration_s > budget + 1e-6
        failed = bool(transition_result is not None and not transition_result.success)
        if failed:
            reason = str(
                transition_result.failed_reason
                or "transition segment failed before satisfying temporal contract"
            )
        elif budget_exceeded:
            reason = (
                f"transition_duration {transition_duration_s:.3f}s exceeded "
                f"budget {budget:.3f}s"
            )
        elif within_tolerance:
            reason = "active duration honored and transition stayed within budget"
        else:
            reason = (
                f"active duration error {active_error_s:.3f}s exceeded "
                f"tolerance {tolerance:.3f}s"
            )
        record = {
            "segment_id": pending["segment_id"],
            "skill_name": pending["skill_name"],
            "next_skill": (
                bridge_for.get("to_skill")
                if isinstance(bridge_for, dict) and bridge_for.get("to_skill")
                else pending.get("next_skill")
            ),
            "requested_active_duration_s": requested,
            "actual_active_duration_s": actual,
            "active_duration_error_s": active_error_s,
            "active_duration_within_tolerance": bool(within_tolerance),
            "transition_duration_s": transition_duration_s,
            "transition_budget_s": budget,
            "transition_budget_exceeded": bool(budget_exceeded),
            "total_elapsed_until_next_skill_s": actual + transition_duration_s,
            "semantic_fidelity": (
                "failed"
                if failed
                else (
                    "degraded"
                    if budget_exceeded or not within_tolerance
                    else ("exact" if abs(active_error_s) <= 1e-6 else "within_tolerance")
                )
            ),
            "reason": reason,
        }
        self.temporal_executions.append(record)
        if pending.get("log_path"):
            log_path = Path(pending["log_path"])
            if log_path.exists():
                payload = json.loads(log_path.read_text(encoding="utf-8"))
                payload["temporal_contract"] = contract
                payload["temporal_execution"] = record
                log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._pending_temporal_execution = None
        self._write_temporal_report(task_output_dir)

    def _write_temporal_report(self, task_output_dir: Path) -> None:
        report = {
            "items": self.temporal_executions,
            "pending": self._pending_temporal_execution,
        }
        (task_output_dir / "temporal_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

    def _attach_transition_plan(self, segment: ReferenceSegment, plan: TransitionPlan) -> None:
        metadata = dict(segment.metadata or {})
        metadata["transition_plan"] = {
            "decision": plan.decision,
            "reason": plan.reason,
            "diagnostics": plan.diagnostics,
        }
        segment.metadata = metadata

    def _attach_transition_metrics(
        self,
        segment: ReferenceSegment,
        next_skill_frames: ReferenceFrames,
        interpolation_mode: str,
    ) -> None:
        metadata = dict(segment.metadata or {})
        metadata["transition_metrics"] = compute_transition_metrics(
            segment.reference_frames,
            next_skill_frames,
            interpolation_mode,
        )
        segment.metadata = metadata

    def _reference_tail_state(self, reference_frames: ReferenceFrames) -> RobotState:
        root_rot = reference_frames.root_rot[-1]
        return RobotState(
            root_pos=reference_frames.root_pos[-1].copy(),
            root_quat=np.array([root_rot[3], root_rot[0], root_rot[1], root_rot[2]], dtype=np.float32),
            dof_pos=reference_frames.dof_pos[-1].copy(),
            root_lin_vel=np.zeros(3, dtype=np.float32),
            root_ang_vel=np.zeros(3, dtype=np.float32),
            dof_vel=np.zeros(reference_frames.dof_pos.shape[1], dtype=np.float32),
        )

    def _get_runtime_diagnostics(self, state) -> dict:
        getter = getattr(self.tracker_adapter, "get_runtime_diagnostics", None)
        if callable(getter):
            return getter()
        capture = getattr(self.tracker_adapter, "_capture_runtime_diagnostics", None)
        if callable(capture):
            return capture(state)
        return {}

    def _build_entry_diagnostics(self, final_state, target_skill: str, target_frame_idx: int) -> dict:
        motion = self.skill_adapter.load_for_skill(target_skill)
        skill = self.skill_adapter.load_skill(target_skill)
        idx = max(0, min(int(target_frame_idx), int(motion.num_frames) - 1))
        qvel = np.asarray(skill.qvel[idx], dtype=np.float32)
        runtime_diag = self._get_runtime_diagnostics(final_state)
        target_root = np.asarray(motion.root_pos[idx], dtype=np.float32)
        target_dof = np.asarray(motion.dof_pos[idx], dtype=np.float32)
        target_yaw = self._yaw_from_xyzw(np.asarray(motion.root_rot[idx], dtype=np.float32))
        state_yaw = self._yaw_from_wxyz(np.asarray(final_state.root_quat, dtype=np.float32))
        target_contacts = {
            "left": bool(float(skill.features.get("left_foot_contact", np.zeros(1))[idx]) > 0.5),
            "right": bool(float(skill.features.get("right_foot_contact", np.zeros(1))[idx]) > 0.5),
        }
        live_contacts = dict(runtime_diag.get("foot_contacts") or {})
        left_mismatch = bool(target_contacts["left"]) != bool(live_contacts.get("left", False))
        right_mismatch = bool(target_contacts["right"]) != bool(live_contacts.get("right", False))
        foot_contact_mismatch = 0.5 * float(left_mismatch + right_mismatch)
        foot_linear_velocities = runtime_diag.get("foot_linear_velocities") or {}
        foot_slip_speed_mps = []
        for name in ("left", "right"):
            if not (bool(target_contacts[name]) or bool(live_contacts.get(name, False))):
                continue
            velocity = foot_linear_velocities.get(name)
            if velocity is None:
                continue
            velocity = np.asarray(velocity, dtype=np.float32)
            foot_slip_speed_mps.append(float(np.linalg.norm(velocity[:2])))
        if foot_slip_speed_mps:
            slip_value = max(foot_slip_speed_mps)
        else:
            slip_value = float(np.linalg.norm(np.asarray(final_state.root_lin_vel, dtype=np.float32)[:2]))
        pose_error = float(np.mean(np.abs(np.asarray(final_state.dof_pos) - target_dof)))
        velocity_error = float(np.mean(np.abs(np.asarray(final_state.dof_vel) - qvel[6:])))
        root_height_error = abs(float(final_state.root_pos[2]) - float(target_root[2]))
        yaw_error = abs(self._wrap_yaw(target_yaw - state_yaw))
        return {
            "target_skill": target_skill,
            "target_frame_idx": int(idx),
            "target_entry_mismatch": pose_error,
            "pose_error": pose_error,
            "velocity_error": velocity_error,
            "root_height_error": root_height_error,
            "yaw_error": yaw_error,
            "foot_contact_mismatch": foot_contact_mismatch,
            "foot_slip_speed_mps": slip_value,
            "target_contact": target_contacts,
            "live_contact": live_contacts,
        }

    def _queue_runtime_replan(self, transition_id: str, pre_recovery_entry_frame: int, recovery_result) -> None:
        context = self._last_recovery_context or {}
        trigger_segment = str(context.get("trigger_segment") or transition_id)
        self._pending_runtime_replan = {
            "transition_id": trigger_segment,
            "trigger_event": context.get("trigger_event"),
            "pre_recovery_entry_frame": int(pre_recovery_entry_frame),
            "recovery_skill": getattr(recovery_result, "skill_name", None),
        }

    def _record_runtime_replan(
        self,
        task_output_dir: Path,
        *,
        target_skill: str,
        final_state,
        match,
        target_frame_idx: int,
    ) -> None:
        pending = self._pending_runtime_replan
        if pending is None:
            return
        entry_diag = self._build_entry_diagnostics(final_state, target_skill, target_frame_idx)
        reasons = []
        if self.execution_monitor is not None:
            if float(entry_diag.get("target_entry_mismatch", 0.0)) > float(self.execution_monitor.max_target_entry_mismatch):
                reasons.append("target_entry_mismatch")
            if float(entry_diag.get("root_height_error", 0.0)) > float(self.execution_monitor.max_root_height_mismatch):
                reasons.append("root_height_mismatch")
            if float(entry_diag.get("foot_contact_mismatch", 0.0)) > float(self.execution_monitor.max_foot_contact_mismatch):
                reasons.append("foot_contact_mismatch")
            if float(entry_diag.get("foot_slip_speed_mps", 0.0)) > float(self.execution_monitor.max_foot_slip_speed_mps):
                reasons.append("foot_slip_speed_mps")
        if (
            not bool(self.reference_contract.get("reanchor_yaw_only", True))
            and float(entry_diag.get("yaw_error", 0.0)) > 0.45
        ):
            reasons.append("yaw_error")
        self.runtime_transition_replans.append(
            {
                "transition_id": pending["transition_id"],
                "trigger_event": pending.get("trigger_event"),
                "pre_recovery_entry_frame": int(pending["pre_recovery_entry_frame"]),
                "recovery_skill": pending.get("recovery_skill"),
                "post_recovery_entry_frame": int(target_frame_idx),
                "actual_state_match_score": float(getattr(match, "score", 0.0)),
                "actual_contact_match": bool(float(entry_diag.get("foot_contact_mismatch", 1.0)) <= 0.0),
                "actual_yaw_error": float(entry_diag.get("yaw_error", 0.0)),
                "accepted": not reasons,
                "rejection_reason": ",".join(reasons),
            }
        )
        self._pending_runtime_replan = None
        self._write_runtime_transition_replans(task_output_dir)

    def _execute_segment(
        self,
        segment: ReferenceSegment,
        task_output_dir: Path,
        future_reference_frames: Optional[ReferenceFrames] = None,
        next_entry_context: Optional[tuple[str, int]] = None,
    ) -> ExecutionResult:
        segment_dir = task_output_dir / _short_path_id("segment", segment.segment_id)
        segment_dir.mkdir(parents=True, exist_ok=True)
        (segment_dir / "segment_manifest.json").write_text(
            json.dumps(
                {
                    "segment_id": segment.segment_id,
                    "segment_type": segment.segment_type,
                    "action_id": segment.skill_name,
                    "asset_id": (segment.metadata or {}).get("asset_id"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        guard_diagnostic = self._guard_segment_before_track(segment, task_output_dir)
        if guard_diagnostic is None:
            track_kwargs = self._runner_track_kwargs(segment, future_reference_frames)
            track_kwargs["tracker_context"] = self._tracker_context(segment)
            track_kwargs["video_output_dir"] = str(segment_dir)
            track_kwargs["trajectory_output_path"] = str(segment_dir / "trajectory.npz")
            track_result = self._track_segment(
                segment.reference_frames,
                future_reference_frames,
                track_kwargs,
            )
        else:
            track_result = SimpleNamespace(
                success=False,
                num_frames=int(guard_diagnostic["actual_frame_count"]),
                failed_reason=str(guard_diagnostic.get("status") or guard_diagnostic["code"]),
                metrics=None,
                diagnostics={"validation": guard_diagnostic},
                video_path=None,
            )
        final_state = self._get_robot_state()
        self._write_robot_state(final_state, segment_dir / "robot_state_final.npz")

        # ── Save reference frames when configured ──
        _save_rf = bool((self.config.get("runtime") or {}).get("save_reference_frames", False))
        if _save_rf:
            self._save_reference_frames(segment.reference_frames, segment_dir)

        # ── Copy video to segment directory if not already there ──
        video_path = getattr(track_result, "video_path", None)
        if video_path:
            import shutil as _shutil
            src = Path(video_path)
            src_parent_resolved = src.parent.resolve()
            segment_dir_resolved = segment_dir.resolve()
            if (src_parent_resolved == segment_dir_resolved or
                    segment_dir_resolved in src_parent_resolved.parents or
                    src_parent_resolved in segment_dir_resolved.parents):
                pass  # already in or under segment_dir
            elif src.exists():
                if src.is_file():
                    dst = segment_dir / src.name
                    _shutil.copy2(str(src), str(dst))
                    video_path = str(dst)
                elif src.is_dir():
                    # Copy all frames from the temp dir
                    for f in src.iterdir():
                        if f.is_file():
                            _shutil.copy2(str(f), str(segment_dir / f.name))
                    video_path = str(segment_dir / "output.mp4") if (segment_dir / "output.mp4").exists() else str(segment_dir)

        # ── Write video manifest ──
        _record_requested = os.environ.get("HUMASKILL_RECORD", "").strip() == "1"
        _mp4_exists = bool(video_path and Path(video_path).exists() and Path(video_path).is_file())
        _mp4_size = Path(video_path).stat().st_size if _mp4_exists else 0
        _is_dir = bool(video_path and Path(video_path).exists() and Path(video_path).is_dir())
        video_manifest = {
            "render_requested": True,
            "record_requested": _record_requested,
            "recording_backend": "mujoco_offscreen",
            "mp4_path": video_path,
            "mp4_exists": _mp4_exists,
            "mp4_size_bytes": _mp4_size,
            "frame_count_if_available": track_result.num_frames,
            "fps_if_available": 30.0,
            "recording_status": (
                "VIDEO_PASS" if (_mp4_exists and _mp4_size > 1000)
                else "VIDEO_FRAMES_ONLY" if _is_dir
                else "VIDEO_FAILED" if _record_requested
                else "VIDEO_NOT_REQUESTED"
            ),
            "recording_error": (
                None if (_mp4_exists or _is_dir)
                else "no video output produced" if _record_requested
                else None
            ),
        }
        (segment_dir / "video_manifest.json").write_text(
            json.dumps(video_manifest, indent=2), encoding="utf-8"
        )

        result_json = segment_dir / "result.json"
        seg_metrics = track_result.metrics
        diagnostics = getattr(track_result, "diagnostics", None) or {}
        trans_metrics_raw = (segment.metadata or {}).get("transition_metrics")
        entry_diagnostics = (
            self._build_entry_diagnostics(final_state, *next_entry_context)
            if next_entry_context is not None
            else dict((segment.metadata or {}).get("entry_diagnostics") or {})
        )
        motion_source = (segment.metadata or {}).get("motion_source") or self._motion_source_block(
            segment.skill_name
        )
        action_id = motion_source.get("action_id") or (segment.metadata or {}).get("action_id")
        asset_id = motion_source.get("asset_id") or (segment.metadata or {}).get("asset_id")
        payload = {
            "segment_id": segment.segment_id,
            "segment_type": segment.segment_type,
            "skill_name": segment.skill_name,
            "action_id": action_id,
            "asset_id": asset_id,
            "success": track_result.success,
            "num_frames": track_result.num_frames,
            "source_motion_path": segment.source_motion_path,
            "start_frame": segment.start_frame,
            "end_frame": segment.end_frame,
            "target_duration": segment.target_duration,
            "timing": segment.timing,
            "transition_type": segment.transition_type,
            "from_skill": segment.from_skill,
            "to_skill": segment.to_skill,
            "failed_reason": track_result.failed_reason,
            "final_root_pos": final_state.root_pos.tolist(),
            "metrics": dataclasses.asdict(seg_metrics) if seg_metrics is not None else None,
            "diagnostics": diagnostics,
            "tracking_report": diagnostics.get("tracker_report"),
            "transition_metrics": dataclasses.asdict(trans_metrics_raw)
            if isinstance(trans_metrics_raw, TransitionMetrics)
            else trans_metrics_raw,
            "transition_plan": (segment.metadata or {}).get("transition_plan"),
            "temporal_contract": (segment.metadata or {}).get("temporal_contract"),
            "entry_diagnostics": entry_diagnostics or None,
            "trajectory_generation": (segment.metadata or {}).get("trajectory_generation"),
            "motion_source": motion_source,
        }
        recovery_block = self._monitor_segment(
            segment,
            track_result,
            final_state,
            trans_metrics_raw,
            entry_diagnostics=entry_diagnostics,
            task_output_dir=task_output_dir,
        )
        payload["recovery"] = recovery_block
        result_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if guard_diagnostic is not None or segment.segment_type in {"transition", "bridge", "recovery"}:
            self.transition_diagnostics.append(
                {
                    "segment_id": segment.segment_id,
                    "segment_type": segment.segment_type,
                    "transition_plan": (segment.metadata or {}).get("transition_plan"),
                    "entry_diagnostics": entry_diagnostics or None,
                    "validation": guard_diagnostic,
                }
            )
            self._write_transition_diagnostics(task_output_dir)
        self._write_recovery_events(task_output_dir)
        self._write_runtime_transition_replans(task_output_dir)

        return ExecutionResult(
            segment_id=segment.segment_id,
            segment_type=segment.segment_type,
            skill_name=segment.skill_name,
            success=track_result.success,
            final_state=final_state,
            num_frames=track_result.num_frames,
            action_id=action_id,
            asset_id=asset_id,
            source_motion_path=segment.source_motion_path,
            log_path=str(result_json),
            video_path=video_path,
            failed_reason=track_result.failed_reason,
            metrics=seg_metrics,
            diagnostics=diagnostics,
            timing=segment.timing,
            transition_plan=(segment.metadata or {}).get("transition_plan"),
        )

    def _build_retrieved_bridge_body(
        self, asset_id: str, frame_range: list, state,
        *, library_root: Optional[str] = None, action_id: Optional[str] = None,
        from_skill: str = "", to_skill: str = "",
    ) -> ReferenceSegment:
        """Build a bridge body from a retrieved candidate motion + frame range."""
        motion = self.skill_adapter.load_entry(asset_id, library_root=library_root)
        start_frame = int(frame_range[0])
        end_frame = int(frame_range[1])
        bridge_entry = get_kinematic_frame(motion, start_frame)
        anchored_entry = reanchor_kinematic_frame(bridge_entry, state)
        bridge_anchor_state = RobotState(
            root_pos=np.asarray(anchored_entry.root_pos, dtype=np.float32),
            root_quat=np.array([
                anchored_entry.root_quat[3],
                anchored_entry.root_quat[0],
                anchored_entry.root_quat[1],
                anchored_entry.root_quat[2],
            ], dtype=np.float32),
            dof_pos=np.asarray(anchored_entry.dof_pos, dtype=np.float32),
            root_lin_vel=np.zeros(3, dtype=np.float32),
            root_ang_vel=np.zeros(3, dtype=np.float32),
            dof_vel=np.zeros_like(np.asarray(anchored_entry.dof_pos, dtype=np.float32)),
        )
        bridge_frames = reanchor_reference_frames(
            slice_motion_to_reference_frames(motion, start_frame, end_frame),
            bridge_anchor_state,
            {"root_reference_mode": "absolute_root", "reanchor_yaw_only": True},
        )
        return ReferenceSegment(
            segment_id="",
            segment_type="transition",
            skill_name=None,
            reference_frames=bridge_frames,
            source_motion_path=f"skill:{asset_id}",
            start_frame=start_frame,
            end_frame=end_frame,
            transition_type="bridge_body",
            from_skill=from_skill,
            to_skill=to_skill,
            reason="retrieved_bridge",
            metadata={
                "action_id": action_id,
                "asset_id": asset_id,
                "retrieved_frame_range": [start_frame, end_frame],
                "bridge_reanchored_to_pre_target": True,
            },
        )

    def _write_summary(self, task_id: str, results: list, task_output_dir: Path):
        requested_skills = [
            record["original_skill"]
            for record in self.pruned_segments
            if record.get("task_semantics_affected") and record.get("original_skill")
        ]
        impacted_skills = set(requested_skills)
        failed_results = [
            item
            for item in results
            if not item.success and str(item.failed_reason or "") != "pruned_non_executable"
        ]
        log = []
        for result in results:
            log.append(
                {
                    "segment_id": result.segment_id,
                    "segment_type": result.segment_type,
                    "skill_name": result.skill_name,
                    "action_id": result.action_id,
                    "asset_id": result.asset_id,
                    "success": result.success,
                    "num_frames": result.num_frames,
                    "source_motion_path": result.source_motion_path,
                    "log_path": result.log_path,
                    "failed_reason": result.failed_reason,
                    "diagnostics": result.diagnostics or {},
                }
            )
        (task_output_dir / "execution_log.json").write_text(
            json.dumps(log, indent=2), encoding="utf-8"
        )
        summary = {
            "task_id": task_id,
            "status": self._summary_status(
                requested_skill_count=len(getattr(self, "_requested_skill_names", []) or []),
                impacted_skills=impacted_skills,
                failed_results=failed_results,
            ),
            "success": all(item.success for item in results) and not impacted_skills,
            "num_segments": len(results),
            "failed_segments": [
                item.segment_id for item in results if not item.success
            ],
            "pruned_segment_count": len(self.pruned_segments),
            "pruned_requested_skills": sorted(impacted_skills),
        }
        (task_output_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        self._write_metrics_summary(task_id, results, task_output_dir)
        self._write_recovery_events(task_output_dir)
        self._write_runtime_transition_replans(task_output_dir)
        self._write_pruned_segments(task_output_dir)
        self._write_temporal_report(task_output_dir)

    def _write_metrics_summary(self, task_id: str, results: list, task_output_dir: Path):
        per_segment = []
        tracking_fields = [
            "maje", "root_height_error", "root_pos_error", "root_rot_error",
            "velocity_error", "accel_error", "success_margin",
            "max_abs_roll", "max_abs_pitch", "mean_qvel_norm", "max_qvel_norm",
            "mean_root_velocity_norm", "max_root_velocity_norm",
            "foot_contact_switch_count", "foot_contact_consistency", "foot_sliding",
            "foot_sliding_mean_mps",
        ]
        tracking_vals: dict = {k: [] for k in tracking_fields}
        phase_lags = []
        trans_fields = [
            "seam_vel_delta", "seam_accel_delta", "peak_jerk", "mean_jerk", "auj",
            "root_position_jump", "root_yaw_jump_deg", "root_height_jump",
            "base_velocity_jump", "dof_position_jump_mean", "dof_position_jump_max",
            "dof_velocity_jump_mean", "dof_velocity_jump_max",
            "phase_compatibility_score",
        ]
        trans_vals: dict = {k: [] for k in trans_fields}
        hermite_count = 0
        linear_count = 0

        for r in results:
            m = dataclasses.asdict(r.metrics) if r.metrics is not None else None
            seg_row: dict = {
                "segment_id": r.segment_id,
                "success": r.success,
            }
            if r.diagnostics:
                seg_row["first_second_stability"] = r.diagnostics.get("first_second_stability")
            else:
                seg_row["first_second_stability"] = None
            if m:
                for k in tracking_fields:
                    v = m.get(k)
                    if v is not None:
                        tracking_vals[k].append(v)
                    seg_row[k] = v
                phase_lags.append(m.get("phase_lag_frame", 0))
                seg_row["phase_lag_frame"] = m.get("phase_lag_frame")
            else:
                for k in tracking_fields:
                    seg_row[k] = None
                seg_row["phase_lag_frame"] = None

            result_json_path = Path(r.log_path) if r.log_path else None
            if result_json_path and result_json_path.exists():
                try:
                    raw = json.loads(result_json_path.read_text(encoding="utf-8"))
                    tm = raw.get("transition_metrics")
                except Exception:
                    tm = None
            else:
                tm = None

            if tm:
                for k in trans_fields:
                    v = tm.get(k)
                    if v is not None:
                        trans_vals[k].append(v)
                    seg_row[k] = v
                if tm.get("interpolation_mode") == "hermite":
                    hermite_count += 1
                elif tm.get("interpolation_mode") == "linear":
                    linear_count += 1
            else:
                for k in trans_fields:
                    seg_row[k] = None

            per_segment.append(seg_row)

        def _safe_stat(vals, fn):
            return float(fn(vals)) if vals else None

        aggregate_tracking = {
            **{f"mean_{k}": _safe_stat(tracking_vals[k], np.mean) for k in tracking_fields},
            **{f"max_{k}": _safe_stat(tracking_vals[k], np.max)
               for k in [
                   "maje", "root_height_error", "max_abs_roll", "max_abs_pitch",
                   "max_qvel_norm", "max_root_velocity_norm", "foot_sliding",
                   "foot_sliding_mean_mps",
               ]},
            "min_success_margin": _safe_stat(tracking_vals["success_margin"], np.min),
            "min_foot_contact_consistency": _safe_stat(
                tracking_vals["foot_contact_consistency"], np.min
            ),
            "mean_phase_lag_frame": _safe_stat(phase_lags, np.mean),
            "max_phase_lag_frame": _safe_stat(phase_lags, np.max),
        }
        aggregate_transitions = {
            **{f"mean_{k}": _safe_stat(trans_vals[k], np.mean) for k in trans_fields},
            "max_seam_vel_delta": _safe_stat(trans_vals["seam_vel_delta"], np.max),
            "max_auj": _safe_stat(trans_vals["auj"], np.max),
            "mean_peak_jerk": _safe_stat(trans_vals["peak_jerk"], np.mean),
            "max_root_position_jump": _safe_stat(trans_vals["root_position_jump"], np.max),
            "max_root_yaw_jump_deg": _safe_stat(trans_vals["root_yaw_jump_deg"], np.max),
            "max_base_velocity_jump": _safe_stat(trans_vals["base_velocity_jump"], np.max),
            "min_phase_compatibility_score": _safe_stat(
                trans_vals["phase_compatibility_score"], np.min
            ),
            "hermite_count": hermite_count,
            "linear_count": linear_count,
        }
        doc = {
            "task_id": task_id,
            "total_segments": len(results),
            "aggregate_tracking": aggregate_tracking,
            "aggregate_transitions": aggregate_transitions,
            "per_segment": per_segment,
        }
        (task_output_dir / "summary_metrics.json").write_text(
            json.dumps(doc, indent=2), encoding="utf-8"
        )

    def _runner_track_kwargs(
        self,
        segment: ReferenceSegment,
        future_reference_frames: Optional[ReferenceFrames],
    ) -> dict:
        kwargs = {
            "future_reference_frames": future_reference_frames,
            "segment_label": segment.segment_id,
        }
        control_mode = (segment.metadata or {}).get("control_mode", "policy")
        if control_mode != "policy":
            kwargs["control_mode"] = control_mode
        action_ramp_steps = int((segment.metadata or {}).get("action_ramp_steps", 0))
        if action_ramp_steps > 0:
            kwargs["action_ramp_steps"] = action_ramp_steps
        if bool((self.config.get("gmt_tracker_audit", {}) or {}).get("capture_step_trace", False)):
            kwargs["capture_step_trace"] = True
        return kwargs

    @staticmethod
    def _save_reference_frames(reference_frames, segment_dir: Path) -> None:
        """Save reference frames as NPZ for offline reference playback rendering."""
        if reference_frames is None:
            return
        ref_path = segment_dir / "reference_frames.npz"
        try:
            data = {
                "fps": float(reference_frames.fps),
                "root_pos": np.asarray(reference_frames.root_pos, dtype=np.float32),
                "root_rot": np.asarray(reference_frames.root_rot, dtype=np.float32),
                "dof_pos": np.asarray(reference_frames.dof_pos, dtype=np.float32),
            }
            if reference_frames.local_body_pos is not None:
                data["local_body_pos"] = np.asarray(reference_frames.local_body_pos, dtype=np.float32)
            np.savez_compressed(ref_path, **data)
        except Exception as e:
            import sys as _sys
            print(f"WARNING: Failed to save reference frames to {ref_path}: {e}", file=_sys.stderr)

    def _write_robot_state(self, state, path: Path):
        np.savez(
            path,
            root_pos=state.root_pos,
            root_quat=state.root_quat,
            dof_pos=state.dof_pos,
            root_lin_vel=state.root_lin_vel,
            root_ang_vel=state.root_ang_vel,
            dof_vel=state.dof_vel,
        )

    def _monitor_segment(
        self,
        segment,
        track_result,
        final_state,
        transition_metrics,
        *,
        entry_diagnostics=None,
        task_output_dir: Optional[Path] = None,
    ) -> dict:
        if self.execution_monitor is None or self.recovery_manager is None:
            return {"enabled": False, "events": [], "recommendations": []}

        events = self.execution_monitor.analyze(
            segment=segment,
            track_result=track_result,
            final_state=final_state,
            transition_metrics=transition_metrics,
            entry_diagnostics=entry_diagnostics,
        )
        self._last_monitor_events = events
        recommendations = self.recovery_manager.recommend(events)
        event_dicts = [event.to_dict() for event in events]
        recovery_block = {
            "enabled": True,
            "events": event_dicts,
            "recommendations": recommendations,
        }
        if event_dicts or recommendations:
            self.recovery_events.append(
                {
                    "segment_id": segment.segment_id,
                    "events": event_dicts,
                    "recommendations": recommendations,
                }
            )
        for event in event_dicts:
            self.runtime_events.append(event)
        if task_output_dir is not None:
            self._write_runtime_events(task_output_dir)
            self._write_recovery_report(task_output_dir)
        return recovery_block

    def _write_recovery_events(self, task_output_dir: Path) -> None:
        if not self.execution_monitor_enabled:
            return
        (task_output_dir / "recovery_events.json").write_text(
            json.dumps(self.recovery_events, indent=2), encoding="utf-8"
        )
        self._write_recovery_report(task_output_dir)

    def _write_runtime_events(self, task_output_dir: Path) -> None:
        path = task_output_dir / "runtime_events.jsonl"
        lines = [json.dumps(event, ensure_ascii=False) for event in self.runtime_events]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def _write_transition_diagnostics(self, task_output_dir: Path) -> None:
        (task_output_dir / "transition_diagnostics.json").write_text(
            json.dumps(self.transition_diagnostics, indent=2), encoding="utf-8"
        )

    def _write_runtime_transition_replans(self, task_output_dir: Path) -> None:
        (task_output_dir / "runtime_transition_replans.json").write_text(
            json.dumps(self.runtime_transition_replans, indent=2), encoding="utf-8"
        )

    def _write_pruned_segments(self, task_output_dir: Path) -> None:
        (task_output_dir / "pruned_segments.json").write_text(
            json.dumps(
                {
                    "count": len(self.pruned_segments),
                    "items": self.pruned_segments,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _write_recovery_report(self, task_output_dir: Path) -> None:
        report = {
            "attempted": len(self.recovery_events),
            "runtime_event_count": len(self.runtime_events),
            "last_strategy": self._last_recovery_strategy,
            "recovery_events": self.recovery_events,
        }
        (task_output_dir / "recovery_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

    def close(self) -> None:
        if not self._owns_tracker_adapter:
            return
        close = getattr(self.tracker_adapter, "close", None)
        if callable(close):
            close()

    @staticmethod
    def _yaw_from_wxyz(q: np.ndarray) -> float:
        w, x, y, z = [float(v) for v in np.asarray(q, dtype=np.float32)]
        return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

    @staticmethod
    def _yaw_from_xyzw(q: np.ndarray) -> float:
        x, y, z, w = [float(v) for v in np.asarray(q, dtype=np.float32)]
        return HarnessOrchestrator._yaw_from_wxyz(np.array([w, x, y, z], dtype=np.float32))

    @staticmethod
    def _wrap_yaw(yaw_delta: float) -> float:
        return float((yaw_delta + np.pi) % (2.0 * np.pi) - np.pi)

    def _record_runtime_event(self, task_output_dir: Path, event: dict) -> None:
        self.runtime_events.append(event)
        self._write_runtime_events(task_output_dir)
