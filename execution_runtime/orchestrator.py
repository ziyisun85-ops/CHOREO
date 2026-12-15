from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
import zlib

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
    reference_fingerprint,
)
from execution_runtime.canonical import CanonicalReference, CanonicalRobotState
from execution_runtime.reference_ops import (
    concat_reference_frames,
    interpolate_reference_frames,
    compute_transition_metrics,
    quintic_interpolate_reference_frames,
    reanchor_kinematic_frame,
    reanchor_reference_frames,
    slice_motion_to_reference_frames,
)
from execution_runtime.motion_timing import apply_timing, timing_requested
from execution_runtime.skill_resolver import SkillResolver
from execution_runtime.robot_state import (
    KinematicFrame,
    MatchConfig,
    ReferenceFrames,
    ReferenceSegment,
    RobotState,
    TransitionMetrics,
)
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
            joint_order=self.skill_config.get("joint_order", "gmt_g1_23"),
        )
        self._owns_tracker_adapter = tracker_adapter is None
        if tracker_adapter is not None:
            self.tracker_adapter = tracker_adapter
        else:
            tracker_config = self.config.get("trackers", {}) or {}
            tracker_registry = TrackerRegistry.from_config(
                self.config, repo_root=Path(__file__).resolve().parents[1]
            )
            tracker_factory = TrackerFactory(
                tracker_registry,
                repo_root=Path(__file__).resolve().parents[1],
                gmt_runner=runner,
                worker_log_root=Path(
                    (self.config.get("runtime") or {}).get("output_root", "outputs")
                ) / "tracker_workers",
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
        configure_tracker = getattr(self.tracker_adapter, "configure", None)
        if callable(configure_tracker):
            configure_tracker(
                routing_config={
                    **(self.config.get("tracker_routing", {}) or {}),
                    "canonical_joint_order": self.skill_config.get("joint_order", "gmt_g1_23"),
                    "active_skill_library_root": self.skill_config.get("library_root", "assets/actions/skills"),
                },
                handoff_config=self.config.get("handoff", {}),
            )
        m = self.config.get("matching", {})
        match_config = MatchConfig(
            mode=m.get("mode", "static"),
            search_window=int(m.get("search_window", 60)),
            score_weights=m.get("score_weights"),
            force_first_frame=bool(m.get("force_first_frame", False)),
            near_optimal_score_margin=float(
                m.get("near_optimal_score_margin", 0.0)
            ),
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
        # B1(a): plan boundaries from the previous segment's reference nominal
        # endpoint instead of the measured robot state.  Defaults to off.
        self.nominal_state_transition = bool(
            (self.config.get("transition_planner") or {}).get(
                "nominal_state_transition", False
            )
        )
        self._last_segment_nominal_state = None
        runtime = self.config.get("runtime", {})
        self.output_root = Path(runtime.get("output_root", "outputs"))
        self.stop_on_failure = bool(runtime.get("stop_on_failure", True))
        self.reference_contract = self.config.get("reference_contract", {})
        self.asset_selection_config = dict(
            self.config.get("asset_selection", {}) or {}
        )
        self.fixed_assets = dict(
            self.asset_selection_config.get("fixed_assets") or {}
        )
        self.contextual_fixed_assets = list(
            self.asset_selection_config.get("contextual_fixed_assets") or []
        )
        manifest_path = self.asset_selection_config.get("manifest_path")
        if manifest_path:
            path = Path(manifest_path)
            if not path.is_absolute():
                path = Path(__file__).resolve().parents[1] / path
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("asset selection manifest must be a JSON object")
            self.fixed_assets.update(
                {str(action): str(asset) for action, asset in payload.items()}
            )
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
        self.tracker_sequence_plan: dict = {}
        self._planned_skill_trackers: list[str] = []
        self._planned_skill_details: list[Optional[dict]] = []
        self._active_tracker_plan_index: Optional[int] = None
        self._pending_target_tracker: Optional[str] = None
        self._pending_target_asset_id: Optional[str] = None
        self._pending_tracker_plan_detail: Optional[dict] = None
        self._previous_skill_asset_id: Optional[str] = None
        self._tracker_segment_index = 0
        self._current_task_id: Optional[str] = None

    def execute(self, skill_plan) -> list:
        self._current_task_id = str(skill_plan.task_id)
        tracker_routing_enabled = bool(
            (self.config.get("tracker_routing", {}) or {}).get("enabled", False)
        )
        if not tracker_routing_enabled:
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
        self.tracker_sequence_plan = {}
        self._planned_skill_trackers = []
        self._planned_skill_details = []
        self._active_tracker_plan_index = None
        self._pending_target_tracker = None
        self._pending_target_asset_id = None
        self._pending_tracker_plan_detail = None
        self._previous_skill_asset_id = None
        self._tracker_segment_index = 0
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
        if tracker_routing_enabled:
            self._prepare_tracker_sequence_plan(skill_plan, task_output_dir)
            self._initialize_tracker()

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
            self._remember_nominal_tail(stabilization_segment.reference_frames)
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
            initial_skill = (
                self._requested_skill_names[0]
                if self._requested_skill_names
                else None
            )
            if self._reset_controller_after_initial_stabilization(
                state, initial_skill=initial_skill
            ):
                state = self._get_robot_state()
                self._record_runtime_event(
                    task_output_dir,
                    {
                        "event_type": "controller_reset_after_initial_stabilization",
                        "tracker_id": getattr(
                            self.tracker_adapter, "active_tracker_id", None
                        ),
                        "physical_state_preserved": True,
                        "sequence_internal_resets": False,
                        "initial_skill": initial_skill,
                    },
                )

        state = self._apply_boundary_perturbation(0, state, task_output_dir)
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
            next_skill = (
                skill_plan.sequence[index].skill
                if index < len(skill_plan.sequence)
                else None
            )
            self._active_tracker_plan_index = index - 1
            self._pending_target_tracker = (
                self._planned_skill_trackers[index - 1]
                if index - 1 < len(self._planned_skill_trackers)
                else None
            )
            self._pending_tracker_plan_detail = (
                self._planned_skill_details[index - 1]
                if index - 1 < len(self._planned_skill_details)
                else None
            )
            skill_spec, generation = self._prepare_skill_spec(
                item.skill,
                skill_spec,
                task_output_dir,
                f"{kind}_{index:03d}_{item.skill}",
                robot_state=state,
                previous_skill=previous_skill,
                next_skill=next_skill,
            )
            self._pending_target_asset_id = self.skill_adapter.entry_for_skill(
                item.skill
            )
            motion = self._load_motion_for_skill(item.skill, skill_spec)
            self._refresh_autonomous_asset_route(item.skill, motion, task_output_dir)
            match = self._select_match_for_item(
                state,
                skill_spec,
                motion,
                item,
                previous_skill=previous_skill,
                next_skill=next_skill,
            )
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
                state = self._refresh_transition_state(state)
                state = self._apply_boundary_perturbation(
                    transition_count, state, task_output_dir
                )
                matching = self.config.get("matching", {}) or {}
                if bool(matching.get("live_state_before_transition", True)):
                    match = self._select_match_for_item(
                        state,
                        skill_spec,
                        motion,
                        item,
                        previous_skill=previous_skill,
                        next_skill=next_skill,
                    )
                if bool(matching.get("contact_align", True)):
                    match = self._align_match_to_contacts(
                        state, skill_spec, motion, match
                    )
                target_frame_idx = int(
                    getattr(item, "entry_frame_hint", None) or match.start_frame
                )
                fallback_spec = self.transition_registry.get(previous_skill, item.skill)
                set_live_context = getattr(
                    self.transition_planner, "set_live_context", None
                )
                if callable(set_live_context):
                    # B1(a) removes measured contact context together with the
                    # measured pose: the boundary is planned from the nominal
                    # reference endpoint only.
                    set_live_context(
                        {}
                        if self.nominal_state_transition
                        else self._get_runtime_diagnostics(state)
                    )
                transition_plan = self.transition_planner.plan(
                    fallback_spec=fallback_spec,
                    robot_state=state,
                    next_skill_spec=skill_spec,
                    next_motion=motion,
                    match=match,
                )
                if self.nominal_state_transition:
                    if transition_plan.diagnostics is None:
                        transition_plan.diagnostics = {}
                    transition_plan.diagnostics["nominal_state_transition"] = True
                    transition_plan.diagnostics["boundary_state_source"] = (
                        "previous_segment_reference_nominal_endpoint"
                    )
                    transition_plan.diagnostics["reanchor_state_source"] = (
                        "previous_segment_reference_nominal_endpoint"
                    )
                target_asset = self.skill_adapter.load_skill(item.skill)
                target_entry_control = dict(
                    (target_asset.tracking.playability or {}).get("entry_control") or {}
                )
                selected_source = next(
                    (
                        source
                        for source in skill_spec.source_candidates()
                        if str(source.get("asset_id") or "")
                        == str(target_asset.asset_id or "")
                    ),
                    {},
                )
                registry_entry_control = dict(
                    (selected_source.get("runtime_contract") or {}).get(
                        "entry_control"
                    )
                    or {}
                )
                entry_control_overrides = dict(
                    registry_entry_control.pop("predecessor_overrides", {}) or {}
                )
                predecessor_entry_control = dict(
                    entry_control_overrides.get(str(previous_skill), {}) or {}
                )
                registry_entry_control.update(predecessor_entry_control)
                target_entry_control.update(registry_entry_control)
                target_reference_control = self._resolve_context_runtime_control(
                    (selected_source.get("runtime_contract") or {}).get(
                        "reference_control"
                    ),
                    previous_skill=previous_skill,
                    next_skill=next_skill,
                )
                target_future_end_behavior = target_reference_control.get(
                    "future_reference_end_behavior"
                )
                if target_future_end_behavior is not None:
                    target_future_end_behavior = str(
                        target_future_end_behavior
                    ).strip().lower()
                    if target_future_end_behavior not in {"hold", "wrap"}:
                        raise ValueError(
                            f"{item.skill}: runtime_contract.reference_control."
                            "future_reference_end_behavior must be 'hold' or "
                            f"'wrap', got {target_future_end_behavior!r}"
                        )
                    transition_plan.diagnostics = dict(
                        transition_plan.diagnostics or {}
                    )
                    transition_plan.diagnostics[
                        "target_asset_reference_control"
                    ] = {
                        "asset_id": str(target_asset.asset_id or ""),
                        "action_id": item.skill,
                        "future_reference_end_behavior": (
                            target_future_end_behavior
                        ),
                        "selection_basis": (
                            "validated_registry_asset_runtime_contract"
                        ),
                    }
                target_entry_ramp_steps = int(
                    target_entry_control.get(
                        "transition_action_ramp_steps",
                        target_entry_control.get("action_ramp_steps", 0),
                    )
                    or 0
                )
                if target_entry_ramp_steps > 0:
                    transition_plan.diagnostics = dict(
                        transition_plan.diagnostics or {}
                    )
                    transition_plan.diagnostics["target_asset_entry_control"] = {
                        "asset_id": str(target_asset.asset_id or ""),
                        "action_id": item.skill,
                        "action_ramp_steps": target_entry_ramp_steps,
                        "ramp_scope": "transition_segments",
                        "selection_basis": (
                            "validated_registry_asset_runtime_contract"
                            if registry_entry_control
                            else "validated_asset_runtime_contract"
                        ),
                    }
                source_asset = self.skill_adapter.load_skill(previous_skill)
                source_skill_spec = self.skill_registry.get(previous_skill)
                selected_source_asset = next(
                    (
                        source
                        for source in source_skill_spec.source_candidates()
                        if str(source.get("asset_id") or "")
                        == str(source_asset.asset_id or "")
                    ),
                    {},
                )
                source_exit_control = dict(
                    (selected_source_asset.get("runtime_contract") or {}).get(
                        "exit_control"
                    )
                    or {}
                )
                transition_control_config = dict(
                    self.config.get("transition_control", {}) or {}
                )
                exit_contract_allowlist = {
                    str(action_id)
                    for action_id in transition_control_config.get(
                        "asset_exit_contract_allowlist", []
                    )
                }
                if not (
                    bool(
                        transition_control_config.get(
                            "use_asset_exit_contracts", True
                        )
                    )
                    or previous_skill in exit_contract_allowlist
                ):
                    source_exit_control = {}
                if source_exit_control:
                    transition_plan.diagnostics = dict(
                        transition_plan.diagnostics or {}
                    )
                    transition_plan.diagnostics["source_asset_exit_control"] = {
                        "asset_id": str(source_asset.asset_id or ""),
                        "action_id": previous_skill,
                        "selection_basis": (
                            "validated_registry_asset_runtime_contract"
                        ),
                        **source_exit_control,
                    }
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
                    transition_control = dict(
                        self.config.get("transition_control", {}) or {}
                    )
                    source_exit_control = dict(
                        (transition_plan.diagnostics or {}).get(
                            "source_asset_exit_control"
                        )
                        or {}
                    )
                    if bool(source_exit_control.get("preview_bridge_body", False)):
                        transition_control["preview_bridge_body"] = True
                        transition_control["preview_horizon_steps"] = int(
                            source_exit_control.get("preview_horizon_steps", 0)
                            or 0
                        )
                        # An asset-level preview contract supersedes a global
                        # live-state band that was tuned for ordinary assets.
                        # Optional contract-local bands can still constrain it.
                        for key in (
                            "preview_min_source_root_speed_m_s",
                            "preview_max_source_root_speed_m_s",
                            "preview_source_root_speed_bands_m_s",
                            "preview_source_state_bands",
                        ):
                            transition_control.pop(key, None)
                        for key in (
                            "preview_min_source_root_speed_m_s",
                            "preview_max_source_root_speed_m_s",
                            "preview_source_root_speed_bands_m_s",
                            "preview_source_state_bands",
                        ):
                            if key in source_exit_control:
                                transition_control[key] = source_exit_control[key]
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
                        self._remember_nominal_tail(seam.reference_frames)
                        seam.segment_id = f"{tag}_seam_{bridge_index:02d}"
                        self._attach_transition_plan(seam, transition_plan)
                        seam_future_frames = None
                        preview_speed_limit = transition_control.get(
                            "preview_max_source_root_speed_m_s"
                        )
                        preview_speed_min = transition_control.get(
                            "preview_min_source_root_speed_m_s"
                        )
                        source_root_speed = float(
                            np.linalg.norm(np.asarray(state.root_lin_vel))
                        )
                        source_mean_abs_dof_speed = float(
                            np.mean(np.abs(np.asarray(state.dof_vel)))
                        )
                        preview_state_bands = transition_control.get(
                            "preview_source_state_bands"
                        )
                        preview_speed_bands = transition_control.get(
                            "preview_source_root_speed_bands_m_s"
                        )
                        if preview_state_bands:
                            preview_speed_ok = any(
                                (
                                    band.get("min_root_speed_m_s") is None
                                    or source_root_speed
                                    >= float(band["min_root_speed_m_s"])
                                )
                                and (
                                    band.get("max_root_speed_m_s") is None
                                    or source_root_speed
                                    <= float(band["max_root_speed_m_s"])
                                )
                                and (
                                    band.get("max_mean_abs_dof_speed_rad_s") is None
                                    or source_mean_abs_dof_speed
                                    <= float(band["max_mean_abs_dof_speed_rad_s"])
                                )
                                for band in preview_state_bands
                            )
                        elif preview_speed_bands:
                            preview_speed_ok = any(
                                (band[0] is None or source_root_speed >= float(band[0]))
                                and (band[1] is None or source_root_speed <= float(band[1]))
                                for band in preview_speed_bands
                            )
                        else:
                            preview_speed_ok = (
                                (preview_speed_min is None or source_root_speed >= float(preview_speed_min))
                                and (preview_speed_limit is None or source_root_speed <= float(preview_speed_limit))
                            )
                        seam.metadata = dict(seam.metadata or {})
                        seam.metadata["future_preview_control"] = {
                            "enabled": bool(
                                transition_control.get("preview_bridge_body", False)
                                and preview_speed_ok
                            ),
                            "source_root_speed_m_s": source_root_speed,
                            "source_mean_abs_dof_speed_rad_s": source_mean_abs_dof_speed,
                            "state_bands": preview_state_bands,
                            "speed_bands_m_s": preview_speed_bands,
                            "selection_basis": (
                                source_exit_control.get("selection_basis")
                                if source_exit_control.get("preview_bridge_body")
                                else "runtime_transition_control"
                            ),
                        }
                        if bool(transition_control.get("preview_bridge_body", False)) and preview_speed_ok:
                            preview_body = self._build_retrieved_bridge_body(
                                str(selected_bridge["asset_id"]),
                                [
                                    int(selected_bridge["entry_frame"]),
                                    int(selected_bridge["exit_frame"]) + 1,
                                ],
                                self._reference_tail_state(seam.reference_frames),
                                action_id=bridge_action,
                                from_skill=seam_spec.from_skill,
                                to_skill=item.skill,
                            )
                            seam_future_frames = preview_body.reference_frames
                            preview_horizon_steps = int(
                                transition_control.get("preview_horizon_steps", 0)
                            )
                            if preview_horizon_steps > 0:
                                seam.metadata = dict(seam.metadata or {})
                                seam.metadata["future_preview_horizon_steps"] = (
                                    preview_horizon_steps
                                )
                        seam_result = self._execute_segment(
                            seam,
                            task_output_dir,
                            future_reference_frames=seam_future_frames,
                        )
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
                        self._remember_nominal_tail(body.reference_frames)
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
                    self._remember_nominal_tail(post_seg.reference_frames)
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
                elif transition_spec.mode == "direct":
                    # Direct concatenation enters the next skill without inserted control steps.
                    pass
                else:
                    transition_segment = self.transition_builder.build_transition(
                        transition_spec, state, skill_spec, target_frame_idx=target_frame_idx,
                    )
                    transition_segment.segment_id = tag
                    self._remember_nominal_tail(transition_segment.reference_frames)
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

            if self._force_runtime_rematch:
                match = self._select_match_for_item(
                    state, skill_spec, motion, item, previous_skill=previous_skill
                )
                matching = self.config.get("matching", {})
                if bool(matching.get("contact_align", True)):
                    match = self._align_match_to_contacts(
                        state, skill_spec, motion, match
                    )
                target_frame_idx = int(getattr(item, "entry_frame_hint", None) or match.start_frame)
                self._record_runtime_replan(
                    task_output_dir,
                    target_skill=item.skill,
                    final_state=state,
                    match=match,
                    target_frame_idx=int(match.start_frame),
                )
            skill_frames = self._prepare_skill_frames(
                motion, match, self._reanchor_state(state), item
            )
            self._remember_nominal_tail(skill_frames)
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
            if getattr(match, "diagnostics", None):
                metadata["entry_matching"] = dict(match.diagnostics)
            runtime_asset = self.skill_adapter.load_skill(item.skill)
            entry_control = dict(
                (runtime_asset.tracking.playability or {}).get("entry_control") or {}
            )
            selected_runtime_source = next(
                (
                    source
                    for source in skill_spec.source_candidates()
                    if str(source.get("asset_id") or "")
                    == str(runtime_asset.asset_id or "")
                ),
                {},
            )
            registry_reference_control = self._resolve_context_runtime_control(
                (selected_runtime_source.get("runtime_contract") or {}).get(
                    "reference_control"
                ),
                previous_skill=previous_skill,
                next_skill=next_skill,
            )
            registry_future_end_behavior = registry_reference_control.get(
                "future_reference_end_behavior"
            )
            if registry_future_end_behavior is not None:
                registry_future_end_behavior = str(
                    registry_future_end_behavior
                ).strip().lower()
                if registry_future_end_behavior not in {"hold", "wrap"}:
                    raise ValueError(
                        f"{item.skill}: runtime_contract.reference_control."
                        "future_reference_end_behavior must be 'hold' or 'wrap', "
                        f"got {registry_future_end_behavior!r}"
                    )
                metadata["future_reference_end_behavior"] = (
                    registry_future_end_behavior
                )
                metadata["future_reference_end_behavior_source"] = (
                    "validated_registry_asset_runtime_contract"
                )
            registry_entry_control = dict(
                (selected_runtime_source.get("runtime_contract") or {}).get(
                    "entry_control"
                )
                or {}
            )
            entry_control_overrides = dict(
                registry_entry_control.pop("predecessor_overrides", {}) or {}
            )
            predecessor_entry_control = dict(
                entry_control_overrides.get(str(previous_skill), {}) or {}
            )
            registry_entry_control.update(predecessor_entry_control)
            entry_control.update(registry_entry_control)
            entry_control_source = (
                "validated_registry_asset_runtime_contract"
                if registry_entry_control
                else "skill_tracking_playability"
            )
            asset_future_end_behavior = (
                runtime_asset.tracking.playability or {}
            ).get("future_reference_end_behavior")
            if asset_future_end_behavior is not None:
                metadata["future_reference_end_behavior"] = str(
                    asset_future_end_behavior
                )
                metadata["future_reference_end_behavior_source"] = (
                    "skill_tracking_playability"
                )
            if entry_control:
                action_ramp_steps = int(entry_control.get("action_ramp_steps", 0) or 0)
                pd_target_slew = entry_control.get("pd_target_slew_rate_rad_s")
                if action_ramp_steps > 0:
                    metadata["action_ramp_steps"] = action_ramp_steps
                    metadata["action_ramp_source"] = entry_control_source
                if pd_target_slew is not None:
                    pd_target_slew = float(pd_target_slew)
                    if pd_target_slew <= 0.0:
                        raise ValueError(
                            f"{item.skill}: pd_target_slew_rate_rad_s must be positive"
                        )
                    metadata["pd_target_slew_rate_rad_s"] = pd_target_slew
                    metadata["pd_target_slew_source"] = entry_control_source
                metadata["entry_control"] = {
                    "asset_id": str(runtime_asset.asset_id or "") or None,
                    "action_id": item.skill,
                    "selection_basis": entry_control_source,
                    **entry_control,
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

            entry_transition_frames = int(
                entry_control.get("entry_transition_frames", 0) or 0
            )
            generated_source = str(runtime_asset.source.type or "") in {
                "rl_rollout",
                "diffusion_generated",
                "text_motion_generated",
            }
            if (
                kind != "bridge"
                and previous_skill is None
                and generated_source
                and entry_transition_frames >= 3
            ):
                target_root_vel = np.zeros(3, dtype=np.float32)
                target_dof_vel = np.zeros(
                    skill_frames.dof_pos.shape[1], dtype=np.float32
                )
                if skill_frames.root_pos.shape[0] > 1:
                    target_root_vel = (
                        skill_frames.root_pos[1] - skill_frames.root_pos[0]
                    ) * float(skill_frames.fps)
                    target_dof_vel = (
                        skill_frames.dof_pos[1] - skill_frames.dof_pos[0]
                    ) * float(skill_frames.fps)
                state_quat = np.asarray(state.root_quat, dtype=np.float32)
                start_frame = KinematicFrame(
                    root_pos=np.asarray(state.root_pos, dtype=np.float32),
                    root_quat=np.asarray(
                        [state_quat[1], state_quat[2], state_quat[3], state_quat[0]],
                        dtype=np.float32,
                    ),
                    dof_pos=np.asarray(state.dof_pos, dtype=np.float32),
                )
                target_frame = KinematicFrame(
                    root_pos=skill_frames.root_pos[0],
                    root_quat=skill_frames.root_rot[0],
                    dof_pos=skill_frames.dof_pos[0],
                    local_body_pos=(
                        skill_frames.local_body_pos[0]
                        if skill_frames.local_body_pos is not None
                        else None
                    ),
                )
                entry_frames = quintic_interpolate_reference_frames(
                    start_frame,
                    np.asarray(state.root_lin_vel, dtype=np.float32),
                    np.asarray(state.dof_vel, dtype=np.float32),
                    target_frame,
                    target_root_vel,
                    target_dof_vel,
                    entry_transition_frames,
                    float(skill_frames.fps),
                    start_lin_acc=np.zeros(3, dtype=np.float32),
                    start_dof_acc=np.zeros_like(target_dof_vel),
                    target_lin_acc=np.zeros(3, dtype=np.float32),
                    target_dof_acc=np.zeros_like(target_dof_vel),
                )
                entry_segment = ReferenceSegment(
                    segment_id=f"transition_000_generated_entry_{item.skill}",
                    segment_type="transition",
                    skill_name=None,
                    reference_frames=entry_frames,
                    transition_type="generated_entry_c2",
                    to_skill=item.skill,
                    reason="align_stabilized_state_to_generated_skill_entry",
                    metadata={
                        "action_ramp_steps": int(
                            entry_control.get("action_ramp_steps", 0) or 0
                        ),
                        "pd_target_slew_rate_rad_s": entry_control.get(
                            "pd_target_slew_rate_rad_s"
                        ),
                        "entry_pose_mismatch_max_rad": float(
                            np.max(
                                np.abs(
                                    np.asarray(state.dof_pos)
                                    - skill_frames.dof_pos[0]
                                ),
                                initial=0.0,
                            )
                        ),
                        "entry_transition_frames": entry_transition_frames,
                        "interpolation_mode": "quintic_c2",
                    },
                )
                entry_result = self._execute_segment(
                    entry_segment,
                    task_output_dir,
                    future_reference_frames=skill_frames,
                    next_entry_context=(item.skill, int(match.start_frame)),
                )
                results.append(entry_result)
                state = entry_result.final_state
                if not entry_result.success and self.stop_on_failure:
                    self._write_summary(skill_plan.task_id, results, task_output_dir)
                    return results

            metadata = dict(metadata or {})
            metadata["tracker_plan_index"] = index - 1
            metadata["planned_tracker"] = self._pending_target_tracker
            metadata["tracker_plan"] = self._pending_tracker_plan_detail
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
            next_item_ready = (
                index < len(skill_plan.sequence)
                and str(getattr(skill_plan.sequence[index], "status", "ready"))
                in {"ready", "generated"}
                and str(
                    getattr(skill_plan.sequence[index], "kind", "skill") or "skill"
                )
                != "bridge"
            )
            schedule = self._boundary_perturbation_schedule(
                skill_frames,
                boundary_index=transition_count + 1,
                is_boundary=bool(kind != "bridge" and next_item_ready),
            )
            if schedule is not None:
                skill_segment.metadata = dict(skill_segment.metadata or {})
                skill_segment.metadata["perturbation_schedule"] = schedule
            result = self._execute_segment(
                skill_segment,
                task_output_dir,
                next_entry_context=next_entry_context,
            )
            results.append(result)
            state = result.final_state
            if kind != "bridge":
                self._previous_skill_asset_id = str(result.asset_id or "")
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
            self._pending_target_tracker = None
            self._pending_target_asset_id = None
            self._pending_tracker_plan_detail = None

        self._finalize_temporal_execution(
            transition_result=None,
            bridge_for=None,
            task_output_dir=task_output_dir,
        )
        self._write_summary(skill_plan.task_id, results, task_output_dir)
        return results

    def _refresh_transition_state(self, state):
        nominal = getattr(self, "_last_segment_nominal_state", None)
        if getattr(self, "nominal_state_transition", False) and nominal is not None:
            return nominal
        if bool((self.config.get("matching") or {}).get("live_state_before_transition", True)):
            return self._get_robot_state()
        return state

    def _reanchor_state(self, state):
        """B1(a): anchor the next skill clip to the nominal reference endpoint."""
        nominal = getattr(self, "_last_segment_nominal_state", None)
        if getattr(self, "nominal_state_transition", False) and nominal is not None:
            return nominal
        return state

    def _remember_nominal_tail(self, reference_frames: ReferenceFrames) -> None:
        """B1(a): keep the reference endpoint that a nominal-state boundary uses."""
        if self.nominal_state_transition:
            self._last_segment_nominal_state = self._nominal_tail_state(reference_frames)

    def _nominal_tail_state(self, reference_frames: ReferenceFrames) -> RobotState:
        state = self._reference_tail_state(reference_frames)
        count = int(reference_frames.root_pos.shape[0])
        if count < 2:
            return state
        fps = float(reference_frames.fps)
        state.root_lin_vel = (
            (reference_frames.root_pos[-1] - reference_frames.root_pos[-2]) * fps
        ).astype(np.float32)
        state.dof_vel = (
            (reference_frames.dof_pos[-1] - reference_frames.dof_pos[-2]) * fps
        ).astype(np.float32)
        q0 = np.asarray(reference_frames.root_rot[-2], dtype=np.float32)
        q1 = np.asarray(reference_frames.root_rot[-1], dtype=np.float32)
        # Relative rotation q_rel = q1 * conj(q0), expressed as xyzw.
        q0_conj = np.array([-q0[0], -q0[1], -q0[2], q0[3]], dtype=np.float32)
        x1, y1, z1, w1 = q1
        x2, y2, z2, w2 = q0_conj
        rel = np.array(
            [
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            ],
            dtype=np.float32,
        )
        norm = max(float(np.linalg.norm(rel)), 1e-9)
        rel = rel / norm
        w_comp = float(np.clip(rel[3], -1.0, 1.0))
        sin_theta = float(np.sqrt(max(0.0, 1.0 - w_comp**2)))
        angle = 2.0 * float(np.arccos(abs(w_comp)))
        axis = (
            rel[:3] / sin_theta
            if sin_theta > 1e-5
            else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        )
        state.root_ang_vel = (axis * angle * fps).astype(np.float32)
        return state

    def _boundary_perturbation_schedule(
        self,
        reference_frames: ReferenceFrames,
        *,
        boundary_index: int,
        is_boundary: bool,
    ) -> Optional[dict]:
        """B2: sample one horizontal velocity kick in the last second before a boundary.

        The seed depends only on the configured experiment seed, the sequence ID
        and the boundary index, so every method receives the same kick for a
        paired trial.  The runner receives ``time_from_end_s`` and resolves it
        to a control step once the segment length is known.
        """
        spec = dict(self.config.get("experiment_perturbation_schedule") or {})
        if not spec or not bool(spec.get("enabled", True)) or not is_boundary:
            return None
        magnitude = float(spec.get("magnitude", 0.0))
        if not np.isfinite(magnitude) or magnitude < 0.0:
            raise ValueError(
                "experiment_perturbation_schedule.magnitude must be finite and non-negative"
            )
        count = int(reference_frames.root_pos.shape[0])
        if count < 2:
            return None
        duration = (count - 1) / float(reference_frames.fps)
        if duration <= 0.0:
            return None
        base_seed = int(spec.get("seed", 0))
        task_hash = zlib.crc32(str(self._current_task_id or "").encode("utf-8"))
        rng = np.random.default_rng(
            np.random.SeedSequence([base_seed, int(task_hash), int(boundary_index)])
        )
        time_from_end = float(rng.uniform(0.0, min(1.0, duration)))
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        return {
            "enabled": True,
            "kind": "velocity",
            "magnitude": magnitude,
            "direction": [math.cos(angle), math.sin(angle), 0.0],
            "time_from_end_s": time_from_end,
            "segment_duration_s": duration,
            "boundary_index": int(boundary_index),
            "selection_basis": "seeded_uniform_last_second_before_boundary",
        }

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
        if self.nominal_state_transition and self._last_segment_nominal_state is not None:
            # B1(a): the perturbation still reaches the robot, but boundary
            # planning keeps using the nominal reference endpoint.
            return state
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

    @staticmethod
    def _resolve_context_runtime_control(
        raw_control,
        *,
        previous_skill=None,
        next_skill=None,
    ) -> dict:
        control = dict(raw_control or {})
        predecessor_overrides = dict(
            control.pop("predecessor_overrides", {}) or {}
        )
        initial_successor_overrides = dict(
            control.pop("initial_successor_overrides", {}) or {}
        )
        if previous_skill is not None:
            control.update(
                dict(predecessor_overrides.get(str(previous_skill), {}) or {})
            )
        elif next_skill is not None:
            control.update(
                dict(
                    initial_successor_overrides.get(str(next_skill), {}) or {}
                )
            )
        return control

    def _select_match_for_item(
        self,
        state,
        skill_spec,
        motion,
        item,
        *,
        previous_skill=None,
        next_skill=None,
    ):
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
        selected_asset = self.skill_adapter.load_skill(skill_spec.name)
        selected_source = next(
            (
                candidate
                for candidate in skill_spec.source_candidates()
                if str(candidate.get("asset_id") or "")
                == str(selected_asset.asset_id or "")
            ),
            {},
        )
        entry_matching_contract = dict(
            (selected_source.get("runtime_contract") or {}).get(
                "entry_matching"
            )
            or {}
        )
        predecessor_overrides = dict(
            entry_matching_contract.pop("predecessor_overrides", {}) or {}
        )
        initial_successor_overrides = dict(
            entry_matching_contract.pop("initial_successor_overrides", {}) or {}
        )
        predecessor_key = (
            "__initial__" if previous_skill is None else str(previous_skill)
        )
        context_override = dict(
            predecessor_overrides.get(
                predecessor_key,
                predecessor_overrides.get(str(previous_skill), {}),
            )
            or {}
        )
        if previous_skill is None and next_skill is not None:
            context_override.update(
                dict(initial_successor_overrides.get(str(next_skill), {}) or {})
            )
        score_weight_override = dict(
            context_override.pop("score_weights", {}) or {}
        )
        entry_matching_contract.update(context_override)
        if score_weight_override:
            entry_matching_contract.setdefault("score_weights", {}).update(
                score_weight_override
            )
        if context_override:
            entry_matching_contract["predecessor_action_id"] = predecessor_key
            if next_skill is not None:
                entry_matching_contract["successor_action_id"] = str(next_skill)
        selected = self.matcher.select(
            robot_state=state,
            skill_spec=hinted_skill,
            motion=motion,
            duration=item.duration,
            entry_matching_contract=entry_matching_contract,
            selected_asset_id=str(selected_asset.asset_id or "") or None,
        )
        source_end = getattr(item, "source_end_frame_exclusive", None)
        if source_end is None:
            source_end = self._semantic_exit_frame(skill_spec)
        if source_end is not None:
            capped_end = min(int(selected.end_frame), int(source_end))
            if capped_end > int(selected.start_frame):
                selected = dataclasses.replace(selected, end_frame=capped_end)
        return selected

    def _semantic_exit_frame(self, skill_spec) -> Optional[int]:
        """Return an admitted exit only after an explicit semantic event frame."""
        asset = self.skill_adapter.load_skill(skill_spec.name)
        source = next(
            (
                candidate
                for candidate in skill_spec.source_candidates()
                if str(candidate.get("asset_id") or "") == str(asset.asset_id or "")
            ),
            {},
        )
        control = dict(
            (source.get("runtime_contract") or {}).get("exit_control") or {}
        )
        semantic_frame = control.get("semantic_complete_frame")
        stable_frame = control.get("stable_exit_frame")
        if semantic_frame is None or stable_frame is None:
            return None
        semantic_frame = int(semantic_frame)
        stable_frame = int(stable_frame)
        if not 0 <= semantic_frame <= stable_frame < asset.num_frames:
            raise ValueError(
                f"{skill_spec.name}: invalid semantic/stable exit contract "
                f"{semantic_frame}/{stable_frame} for {asset.num_frames} frames"
            )
        return stable_frame + 1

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

    def _reset_controller_after_initial_stabilization(
        self, state: RobotState, *, initial_skill: Optional[str] = None
    ) -> bool:
        config = dict(self.config.get("initial_stabilization", {}) or {})
        if not bool(config.get("reset_controller_after_stabilization", False)):
            return False
        admitted_actions = {
            str(action_id)
            for action_id in config.get(
                "reset_controller_after_stabilization_actions", []
            )
        }
        if admitted_actions and str(initial_skill or "") not in admitted_actions:
            return False
        self.tracker_adapter.reset(CanonicalRobotState.from_robot_state(state))
        return True

    def _get_robot_state(self) -> RobotState:
        state = self.tracker_adapter.get_state()
        order = getattr(getattr(self, "skill_adapter", None), "joint_order", state.dof_order)
        return state.with_joint_order(order).to_robot_state()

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
        if not self.config.get("transition_planner", {}).get("runtime_adaptation_enabled", True):
            return None, []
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
        if (
            future_reference_frames is not None
            and reference_frame_count(future_reference_frames) < 2
        ):
            # GMT's preview sampler needs at least two frames. The target
            # segment still reaches the normal executable-segment guard, which
            # can rematch or prune it without turning a method outcome into an
            # infrastructure exception.
            future_reference_frames = None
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
        source.setdefault("action_id", (segment.metadata or {}).get("action_id"))
        source.setdefault("asset_id", (segment.metadata or {}).get("asset_id"))
        action_id = str(
            source.get("action_id")
            or segment.skill_name
            or segment.to_skill
            or segment.from_skill
            or ""
        )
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
        planned_tracker = str(
            (segment.metadata or {}).get("planned_tracker")
            or (
                self._pending_target_tracker
                if segment.segment_type in {"transition", "bridge", "skill"}
                else ""
            )
            or ""
        )
        segment_type = str(segment.segment_type or "skill")
        original_segment_type = segment_type
        if segment_type == "stabilization":
            segment_type = "skill"
        plan_detail = dict(
            (segment.metadata or {}).get("tracker_plan")
            or self._pending_tracker_plan_detail
            or {}
        )
        candidate_trackers = plan_detail.get("candidate_trackers")
        asset_fingerprint = (
            plan_detail.get("content_fingerprint")
            if plan_detail.get("asset_id") == source.get("asset_id")
            and original_segment_type == "skill"
            else None
        )
        previous_plan_index = int(getattr(self, "_active_tracker_plan_index", None) or 0) - 1
        previous_detail = (
            (getattr(self, "_planned_skill_details", []) or [])[previous_plan_index] or {}
            if previous_plan_index >= 0 and previous_plan_index < len(getattr(self, "_planned_skill_details", []) or [])
            else {}
        )
        defer_forced_switch = bool(
            (getattr(self, "config", {}).get("tracker_routing", {}) or {}).get(
                "defer_forced_switch_until_skill", False
            )
            and plan_detail.get("forced_pairwise", False)
        )
        if segment_type == "transition" and defer_forced_switch:
            # Pairwise validation keeps the bridge under the already-live
            # source controller, so the target gets a complete skill window
            # for a bounded physical delay and re-gate.
            planned_tracker = self.tracker_adapter.active_tracker_id
            candidate_trackers = [self.tracker_adapter.active_tracker_id]
        elif segment_type == "transition" and self._pending_target_tracker:
            candidate_trackers = sorted(
                {self.tracker_adapter.active_tracker_id, self._pending_target_tracker}
            )
        elif original_segment_type == "stabilization" or segment_type == "recovery":
            planned_tracker = self.tracker_adapter.active_tracker_id
            candidate_trackers = [self.tracker_adapter.active_tracker_id]
        try:
            live_state = self._get_robot_state()
            low_dynamic = bool(
                float(np.linalg.norm(live_state.root_lin_vel)) <= 0.35
                and float(np.linalg.norm(live_state.root_ang_vel)) <= 1.0
                and float(np.mean(np.abs(live_state.dof_vel))) <= 1.0
            )
        except Exception:
            low_dynamic = False
        return {
            "sequence_id": self._current_task_id,
            "skill_name": segment.skill_name,
            "action_id": action_id,
            "asset_id": str(source.get("asset_id") or ""),
            "category": category,
            "preferred_tracker": str(
                (segment.metadata or {}).get("preferred_tracker")
                or source.get("recommended_tracker")
                or ""
            ),
            "segment_type": segment_type,
            "planned_tracker": planned_tracker,
            "candidate_trackers": candidate_trackers,
            "asset_reference_fingerprint": asset_fingerprint,
            "source_asset_id": self._previous_skill_asset_id,
            "target_asset_id": self._pending_target_asset_id,
            "source_asset_fingerprint": (
                previous_detail.get("content_fingerprint")
                if previous_detail.get("asset_id") == self._previous_skill_asset_id else None
            ),
            "target_asset_fingerprint": plan_detail.get("content_fingerprint"),
            "has_bridge": bool(
                segment_type == "bridge"
                or "bridge" in str(segment.transition_type or "").lower()
            ),
            "high_dynamic": bool(category == "dynamic" and not low_dynamic),
            "low_dynamic": low_dynamic,
            "boundary_state_distance": (
                (plan_detail.get("boundary") or {}).get("state_distance")
            ),
            "boundary_contact_mismatch": (
                (plan_detail.get("boundary") or {}).get("contact_mismatch")
            ),
            "handoff_cost": plan_detail.get("handoff_cost"),
            "forced_pairwise": bool(plan_detail.get("forced_pairwise", False)),
        }

    @staticmethod
    def _routing_boundary(previous: CanonicalReference, current: CanonicalReference, category: str) -> dict:
        previous_dof = np.asarray(previous.dof_pos[-1], dtype=np.float32)
        current_dof = np.asarray(current.dof_pos[0], dtype=np.float32)
        joint_distance = float(np.mean(np.abs(previous_dof - current_dof)) / np.pi)
        previous_quat = np.asarray(previous.root_rot[-1], dtype=np.float64)
        current_quat = np.asarray(current.root_rot[0], dtype=np.float64)
        previous_quat /= max(1e-8, float(np.linalg.norm(previous_quat)))
        current_quat /= max(1e-8, float(np.linalg.norm(current_quat)))
        orientation_distance = float(
            2.0 * math.acos(min(1.0, abs(float(np.dot(previous_quat, current_quat)))))
            / np.pi
        )

        def quaternion_velocity(first: np.ndarray, second: np.ndarray, fps: float) -> np.ndarray:
            q0 = np.asarray(first, dtype=np.float64)
            q1 = np.asarray(second, dtype=np.float64)
            q0 /= max(1e-8, float(np.linalg.norm(q0)))
            q1 /= max(1e-8, float(np.linalg.norm(q1)))
            if float(np.dot(q0, q1)) < 0.0:
                q1 = -q1
            x0, y0, z0, w0 = q0
            x1, y1, z1, w1 = q1
            relative = np.asarray(
                [
                    -w1 * x0 + x1 * w0 - y1 * z0 + z1 * y0,
                    -w1 * y0 + x1 * z0 + y1 * w0 - z1 * x0,
                    -w1 * z0 - x1 * y0 + y1 * x0 + z1 * w0,
                    w1 * w0 + x1 * x0 + y1 * y0 + z1 * z0,
                ],
                dtype=np.float64,
            )
            vector_norm = float(np.linalg.norm(relative[:3]))
            if vector_norm < 1e-8:
                return np.zeros(3, dtype=np.float32)
            angle = 2.0 * math.atan2(vector_norm, abs(float(relative[3])))
            return (relative[:3] / vector_norm * angle * fps).astype(np.float32)

        def endpoint_velocity(
            reference: CanonicalReference, at_end: bool
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            root = np.asarray(reference.root_pos, dtype=np.float32)
            rotation = np.asarray(reference.root_rot, dtype=np.float32)
            dof = np.asarray(reference.dof_pos, dtype=np.float32)
            if len(root) < 2:
                return (
                    np.zeros(3, np.float32),
                    np.zeros(3, np.float32),
                    np.zeros(dof.shape[1], np.float32),
                )
            index = -1 if at_end else 0
            neighbor = -2 if at_end else 1
            sign = 1.0 if at_end else -1.0
            return (
                sign * (root[index] - root[neighbor]) * float(reference.fps),
                quaternion_velocity(
                    rotation[neighbor] if at_end else rotation[index],
                    rotation[index] if at_end else rotation[neighbor],
                    float(reference.fps),
                ),
                sign * (dof[index] - dof[neighbor]) * float(reference.fps),
            )

        (
            previous_root_velocity,
            previous_root_angular_velocity,
            previous_dof_velocity,
        ) = endpoint_velocity(previous, True)
        (
            current_root_velocity,
            current_root_angular_velocity,
            current_dof_velocity,
        ) = endpoint_velocity(current, False)

        def heading_local(velocity: np.ndarray, quaternion_xyzw: np.ndarray) -> np.ndarray:
            x, y, z, w = quaternion_xyzw
            yaw = math.atan2(
                2.0 * (w * z + x * y),
                1.0 - 2.0 * (y * y + z * z),
            )
            cosine, sine = math.cos(yaw), math.sin(yaw)
            return np.asarray(
                [
                    cosine * velocity[0] + sine * velocity[1],
                    -sine * velocity[0] + cosine * velocity[1],
                    velocity[2],
                ],
                dtype=np.float32,
            )

        previous_root_velocity = heading_local(previous_root_velocity, previous_quat)
        current_root_velocity = heading_local(current_root_velocity, current_quat)
        previous_root_angular_velocity = heading_local(
            previous_root_angular_velocity, previous_quat
        )
        current_root_angular_velocity = heading_local(
            current_root_angular_velocity, current_quat
        )
        root_linear_velocity_distance = float(
            min(
                1.0,
                np.linalg.norm(previous_root_velocity - current_root_velocity)
                / 2.0,
            )
        )
        root_angular_velocity_distance = float(
            min(
                1.0,
                np.linalg.norm(
                    previous_root_angular_velocity - current_root_angular_velocity
                )
                / 4.0,
            )
        )
        dof_velocity_distance = float(
            min(
                1.0,
                np.mean(np.abs(previous_dof_velocity - current_dof_velocity))
                / 4.0,
            )
        )
        velocity_distance = float(
            0.4 * root_linear_velocity_distance
            + 0.2 * root_angular_velocity_distance
            + 0.4 * dof_velocity_distance
        )
        contact_mismatch = 0.0
        previous_features = dict(previous.feature_channels or {})
        current_features = dict(current.feature_channels or {})
        contact_keys = sorted(
            key
            for key in set(previous_features) & set(current_features)
            if "contact" in key.lower()
        )
        if contact_keys:
            contact_mismatch = float(
                np.mean(
                    [
                        float(
                            np.mean(
                                np.asarray(
                                    np.asarray(previous_features[key])[-1], dtype=bool
                                )
                                != np.asarray(
                                    np.asarray(current_features[key])[0], dtype=bool
                                )
                            )
                        )
                        for key in contact_keys
                    ]
                )
            )
        return {
            "joint_distance": joint_distance,
            "root_orientation_distance": orientation_distance,
            "velocity_distance": velocity_distance,
            "root_linear_velocity_distance": root_linear_velocity_distance,
            "root_angular_velocity_distance": root_angular_velocity_distance,
            "dof_velocity_distance": dof_velocity_distance,
            "state_distance": float(
                0.5 * joint_distance
                + 0.2 * orientation_distance
                + 0.3 * velocity_distance
            ),
            "contact_mismatch": contact_mismatch,
            "has_bridge": False,
            "high_dynamic": bool(
                category == "dynamic"
                or np.linalg.norm(previous_root_velocity) > 1.0
                or np.linalg.norm(current_root_velocity) > 1.0
                or np.linalg.norm(previous_root_angular_velocity) > 4.0
                or np.linalg.norm(current_root_angular_velocity) > 4.0
            ),
            "heading_local": True,
            "tracker_pair_failure_rate": None,
        }

    def _prepare_tracker_sequence_plan(self, skill_plan, task_output_dir: Path) -> None:
        planner = getattr(self.tracker_adapter, "plan_sequence", None)
        if not callable(planner):
            raise RuntimeError("tracker-aware routing requires TrackerRouter.plan_sequence")
        segments = []
        plan_indices = []
        previous_reference = None
        sequence = list(skill_plan.sequence)
        planned_by_item = [self.tracker_adapter.registry.default_tracker_id] * len(sequence)
        details_by_item: list[Optional[dict]] = [None] * len(sequence)
        for index, item in enumerate(sequence):
            if getattr(item, "status", "ready") not in {"ready", "generated"}:
                continue
            action_id = str(item.skill)
            previous_action = str(sequence[index - 1].skill) if index > 0 else None
            next_action = str(sequence[index + 1].skill) if index + 1 < len(sequence) else None
            fixed_asset = self._contextual_fixed_asset(
                action_id,
                previous_skill=previous_action,
                next_skill=next_action,
            ) or self.fixed_assets.get(action_id)
            skill_spec = self.skill_registry.get(action_id)
            asset_id = str(fixed_asset or skill_spec.library_entry or action_id)
            try:
                motion = self.skill_adapter.load_entry(
                    asset_id,
                    library_root=str(
                        getattr(skill_spec, "library_root", None)
                        or self.skill_adapter.library_root
                    ),
                )
            except Exception:
                continue
            reference = CanonicalReference(
                fps=float(motion.fps),
                root_pos=np.asarray(motion.root_pos, dtype=np.float32),
                root_rot=np.asarray(motion.root_rot, dtype=np.float32),
                dof_pos=np.asarray(motion.dof_pos, dtype=np.float32),
                feature_channels={
                    str(key): np.asarray(value) for key, value in motion.features.items()
                },
            )
            role = {
                "skill_type": motion.role.skill_type,
                "recovery_tag": motion.role.recovery_tag,
            }
            probe = SimpleNamespace(
                skill_name=action_id,
                segment_type="skill",
                transition_type=None,
                metadata={
                    "motion_source": {
                        "action_id": action_id,
                        "asset_id": asset_id,
                        "role": role,
                        "recommended_tracker": motion.tracking.recommended_tracker,
                    }
                },
            )
            category = self._tracker_context(probe)["category"]
            boundary = (
                self._routing_boundary(previous_reference, reference, category)
                if previous_reference is not None
                else {}
            )
            segments.append(
                {
                    "segment_index": len(segments),
                    "segment_type": "skill",
                    "action_id": action_id,
                    "asset_id": asset_id,
                    "content_fingerprint": reference_fingerprint(reference),
                    "category": category,
                    "preferred_tracker": motion.tracking.recommended_tracker,
                    "boundary": boundary,
                }
            )
            plan_indices.append(index)
            previous_reference = reference
        plan = planner(segments)
        if plan.get("mode") == "evidence_lexicographic" and plan["planned_tracker_path"]:
            # Eq. (2): the instruction's single assigned tracker is selected
            # before initialization and runs every segment of the instruction.
            self.tracker_adapter.active_tracker_id = plan["planned_tracker_path"][0]
            plan["initial_tracker_selected_before_initialization"] = self.tracker_adapter.active_tracker_id
        automatic = bool((self.config.get("tracker_routing") or {}).get("autonomous", False))
        validated_handoff_routes = [] if automatic else list(
            (self.config.get("tracker_routing", {}) or {}).get(
                "validated_handoff_routes", []
            )
            or []
        )
        for target_index, segment in enumerate(segments):
            if target_index == 0:
                continue
            for route in validated_handoff_routes:
                if not isinstance(route, dict):
                    continue
                source_asset_id = str(route.get("source_asset_id") or "")
                target_asset_id = str(route.get("target_asset_id") or "")
                source_tracker_id = str(route.get("source_tracker_id") or "")
                target_tracker_id = str(route.get("target_tracker_id") or "")
                if (
                    source_asset_id != str(segments[target_index - 1].get("asset_id") or "")
                    or target_asset_id != str(segment.get("asset_id") or "")
                    or not source_tracker_id
                    or not target_tracker_id
                ):
                    continue
                for tracker_id in (source_tracker_id, target_tracker_id):
                    profile = self.tracker_adapter.registry.get(tracker_id)
                    if not profile.enabled or profile.status != "supported":
                        raise RuntimeError(
                            "validated handoff route names an unavailable tracker: "
                            f"{tracker_id}"
                        )
                source_detail = dict(plan["segments"][target_index - 1])
                target_detail = dict(plan["segments"][target_index])
                source_detail.update(
                    {
                        "planned_tracker": source_tracker_id,
                        "candidate_trackers": sorted(
                            set(source_detail.get("candidate_trackers") or [])
                            | {source_tracker_id}
                        ),
                    }
                )
                target_detail.update(
                    {
                        "planned_tracker": target_tracker_id,
                        "candidate_trackers": sorted(
                            set(target_detail.get("candidate_trackers") or [])
                            | {target_tracker_id}
                        ),
                        "validated_handoff_route": {
                            "source_asset_id": source_asset_id,
                            "target_asset_id": target_asset_id,
                            "source_tracker_id": source_tracker_id,
                            "target_tracker_id": target_tracker_id,
                            "pairwise_validation": route.get("pairwise_validation"),
                        },
                    }
                )
                plan["segments"][target_index - 1] = source_detail
                plan["segments"][target_index] = target_detail
                break
        if bool(
            (self.config.get("tracker_routing", {}) or {}).get(
                "require_validated_handoff_routes", False
            )
        ) and not automatic:
            # The scorer may rank a cross-tracker route highly, but a score is
            # not physical handoff evidence.  In the experimental protocol an
            # actual switch is legal only when the exact frozen asset pair and
            # directed controllers appear in the pairwise-admitted allowlist.
            # Suppress an unvalidated switch by retaining the live source
            # controller; never silently replace it with a different tracker.
            if plan["segments"]:
                initial_detail = dict(plan["segments"][0])
                initial_tracker_id = str(
                    self.tracker_adapter.active_tracker_id
                    or self.tracker_adapter.registry.default_tracker_id
                )
                requested_initial_tracker_id = str(
                    initial_detail.get("planned_tracker") or ""
                )
                if requested_initial_tracker_id != initial_tracker_id:
                    initial_detail.update(
                        {
                            "planned_tracker": initial_tracker_id,
                            "candidate_trackers": [initial_tracker_id],
                            "unvalidated_initial_tracker_suppressed": {
                                "initial_tracker_id": initial_tracker_id,
                                "requested_initial_tracker_id": requested_initial_tracker_id,
                            },
                        }
                    )
                    plan["segments"][0] = initial_detail
            for target_index in range(1, len(segments)):
                source_detail = dict(plan["segments"][target_index - 1])
                target_detail = dict(plan["segments"][target_index])
                source_tracker_id = str(source_detail.get("planned_tracker") or "")
                target_tracker_id = str(target_detail.get("planned_tracker") or "")
                if not source_tracker_id or source_tracker_id == target_tracker_id:
                    continue
                source_asset_id = str(
                    segments[target_index - 1].get("asset_id") or ""
                )
                target_asset_id = str(segments[target_index].get("asset_id") or "")
                route = next(
                    (
                        item
                        for item in validated_handoff_routes
                        if isinstance(item, dict)
                        and str(item.get("source_asset_id") or "") == source_asset_id
                        and str(item.get("target_asset_id") or "") == target_asset_id
                        and str(item.get("source_tracker_id") or "")
                        == source_tracker_id
                        and str(item.get("target_tracker_id") or "")
                        == target_tracker_id
                    ),
                    None,
                )
                if route is not None:
                    target_detail.setdefault(
                        "validated_handoff_route",
                        {
                            "source_asset_id": source_asset_id,
                            "target_asset_id": target_asset_id,
                            "source_tracker_id": source_tracker_id,
                            "target_tracker_id": target_tracker_id,
                            "pairwise_validation": route.get("pairwise_validation"),
                        },
                    )
                    plan["segments"][target_index] = target_detail
                    continue
                target_detail.update(
                    {
                        "planned_tracker": source_tracker_id,
                        "candidate_trackers": [source_tracker_id],
                        "unvalidated_cross_tracker_suppressed": {
                            "source_asset_id": source_asset_id,
                            "target_asset_id": target_asset_id,
                            "source_tracker_id": source_tracker_id,
                            "requested_target_tracker_id": target_tracker_id,
                        },
                    }
                )
                plan["segments"][target_index] = target_detail
        plan["planned_tracker_path"] = [
            str(detail["planned_tracker"]) for detail in plan["segments"]
        ]
        plan["planned_switch_count"] = sum(
            left != right
            for left, right in zip(
                plan["planned_tracker_path"], plan["planned_tracker_path"][1:]
            )
        )
        forced_path = (self.config.get("tracker_routing", {}) or {}).get(
            "forced_tracker_path"
        )
        if automatic and forced_path is not None:
            raise RuntimeError("autonomous routing cannot use a forced tracker path")
        if forced_path is not None:
            forced_path = [str(tracker_id) for tracker_id in forced_path]
            if len(forced_path) != len(plan_indices):
                raise RuntimeError(
                    "forced tracker path must contain exactly one tracker per "
                    f"planned skill ({len(forced_path)} != {len(plan_indices)})"
                )
            for segment_index, (tracker_id, detail) in enumerate(
                zip(forced_path, plan["segments"])
            ):
                profile = self.tracker_adapter.registry.get(tracker_id)
                if not profile.enabled or profile.status != "supported":
                    raise RuntimeError(
                        f"forced tracker is not enabled and supported: {tracker_id}"
                    )
                candidates = set(detail.get("candidate_trackers") or [])
                if tracker_id not in candidates:
                    # Directed pairwise validation intentionally exercises a
                    # frozen, enabled source/target pair even when the frozen
                    # offline scorer would not select it for this asset.  The
                    # scorer's candidate list is an admission preference, not
                    # a resource check.  Require a real native preflight here
                    # and retain the score-derived candidates in the plan for
                    # audit; never silently substitute another tracker.
                    preflight = self.tracker_adapter.factory.preflight(tracker_id)
                    if not bool(preflight.get("available", False)):
                        raise RuntimeError(
                            "forced tracker native resource preflight failed for "
                            f"skill {segment_index}: {tracker_id}"
                        )
                    detail = {
                        **detail,
                        "candidate_trackers": sorted(candidates | {tracker_id}),
                        "forced_tracker_resource_preflight": preflight,
                    }
                plan["segments"][segment_index] = {
                    **detail,
                    "planned_tracker": tracker_id,
                    "forced_pairwise": True,
                }
            plan = {
                **plan,
                "mode": "forced_pairwise",
                "planned_tracker_path": forced_path,
                "planned_switch_count": sum(
                    left != right for left, right in zip(forced_path, forced_path[1:])
                ),
                "forced_tracker_path": forced_path,
            }
        for index, tracker_id, detail in zip(
            plan_indices, plan["planned_tracker_path"], plan["segments"]
        ):
            planned_by_item[index] = tracker_id
            details_by_item[index] = detail
        self.tracker_sequence_plan = plan
        self._planned_skill_trackers = planned_by_item
        self._planned_skill_details = details_by_item
        if automatic and plan["planned_tracker_path"]:
            self.tracker_adapter.active_tracker_id = plan["planned_tracker_path"][0]
            plan["initial_tracker_selected_before_initialization"] = self.tracker_adapter.active_tracker_id
        (task_output_dir / "tracker_plan.json").write_text(
            json.dumps(plan, indent=2), encoding="utf-8"
        )

    def _refresh_autonomous_asset_route(self, action_id, motion, task_output_dir):
        if not bool((self.config.get("tracker_routing") or {}).get("autonomous", False)):
            return
        detail = dict(self._pending_tracker_plan_detail or {})
        asset_id = self.skill_adapter.entry_for_skill(action_id)
        reference = CanonicalReference(
            fps=float(motion.fps), root_pos=motion.root_pos,
            root_rot=motion.root_rot, dof_pos=motion.dof_pos,
        )
        fingerprint = reference_fingerprint(reference)
        if detail.get("asset_id") == asset_id and detail.get("content_fingerprint") == fingerprint:
            return
        # Changed input invalidates the old directed edge. Re-score the actual
        # asset under the live controller; a different switch needs new evidence.
        revised = self.tracker_adapter.plan_sequence([{
            "action_id": action_id, "asset_id": asset_id,
            "content_fingerprint": fingerprint,
            "category": detail.get("category", "unknown"),
            "candidate_trackers": [self.tracker_adapter.active_tracker_id],
        }])["segments"][0]
        revised["asset_changed_since_initial_plan"] = {
            "previous_asset_id": detail.get("asset_id"),
            "previous_fingerprint": detail.get("content_fingerprint"),
        }
        self._pending_tracker_plan_detail = revised
        self._pending_target_tracker = revised["planned_tracker"]
        index = self._active_tracker_plan_index
        if index is not None:
            self._planned_skill_trackers[index] = revised["planned_tracker"]
            self._planned_skill_details[index] = revised
        self._record_runtime_event(task_output_dir, {
            "event_type": "autonomous_asset_route_replanned", "action_id": action_id,
            "asset_id": asset_id, "planned_tracker": revised["planned_tracker"],
            "previous_asset_id": detail.get("asset_id"),
        })

    def _prepare_skill_spec(
        self,
        skill_name: str,
        skill_spec,
        task_output_dir: Path,
        generation_label: str,
        robot_state=None,
        previous_skill=None,
        next_skill=None,
    ):
        fixed_asset_id = self._contextual_fixed_asset(
            skill_name,
            previous_skill=previous_skill,
            next_skill=next_skill,
        ) or self.fixed_assets.get(skill_name)
        strategy = (
            "fixed"
            if fixed_asset_id
            else str(self.asset_selection_config.get("strategy", "priority"))
        )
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
            strategy=strategy,
            fixed_asset_id=(
                fixed_asset_id
                or self.asset_selection_config.get("fixed_asset_id")
            ),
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
                default_asset_id=prepared.library_entry,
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

    def _contextual_fixed_asset(
        self,
        skill_name: str,
        *,
        previous_skill=None,
        next_skill=None,
    ) -> Optional[str]:
        for raw_rule in self.contextual_fixed_assets:
            rule = dict(raw_rule or {})
            if str(rule.get("action_id") or "") != str(skill_name):
                continue
            previous_rule = rule.get("previous_action_id")
            if previous_rule is not None and str(previous_rule) != str(previous_skill):
                continue
            next_rule = rule.get("next_action_id")
            if next_rule is not None and str(next_rule) != str(next_skill):
                continue
            asset_id = str(rule.get("asset_id") or "")
            if asset_id:
                return asset_id
        return None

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
        target_reference_control = dict(
            (plan.diagnostics or {}).get("target_asset_reference_control") or {}
        )
        target_future_end_behavior = target_reference_control.get(
            "future_reference_end_behavior"
        )
        if target_future_end_behavior is not None:
            metadata["future_reference_end_behavior"] = str(
                target_future_end_behavior
            )
            metadata["future_reference_end_behavior_source"] = str(
                target_reference_control.get("selection_basis")
                or "validated_registry_asset_runtime_contract"
            )
        # Keep the frozen policy's command continuous when one logical
        # transition is executed as multiple closed-loop segments.  The runner
        # already preserves its action/history state across ``track`` calls;
        # this optional ramp only blends the first commands after a reference
        # switch and is configured per method by the experiment harness.
        configured_action_ramp_steps = int(
            (self.config.get("transition_control", {}) or {}).get(
                "action_ramp_steps", 0
            )
        )
        asset_entry_control = dict(
            (plan.diagnostics or {}).get("target_asset_entry_control") or {}
        )
        asset_action_ramp_steps = int(
            asset_entry_control.get("action_ramp_steps", 0) or 0
        )
        configured_transition_types = set(
            (self.config.get("transition_control", {}) or {}).get(
                "transition_types", []
            )
        )
        asset_transition_types = set(
            asset_entry_control.get("transition_types") or []
        )
        transition_type = str(segment.transition_type)
        candidates = []
        if configured_action_ramp_steps > 0 and (
            not configured_transition_types
            or transition_type in configured_transition_types
        ):
            candidates.append(
                (configured_action_ramp_steps, "runtime_transition_control")
            )
        if asset_action_ramp_steps > 0 and (
            not asset_transition_types or transition_type in asset_transition_types
        ):
            candidates.append(
                (
                    asset_action_ramp_steps,
                    str(
                        asset_entry_control.get("selection_basis")
                        or "validated_asset_runtime_contract"
                    ),
                )
            )
        if candidates:
            action_ramp_steps, action_ramp_source = max(
                candidates, key=lambda candidate: candidate[0]
            )
            metadata["action_ramp_steps"] = int(action_ramp_steps)
            metadata["action_ramp_source"] = action_ramp_source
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

    def _align_match_to_contacts(self, state, skill_spec, motion, match):
        entry_contract = dict((match.diagnostics or {}).get("entry_contract") or {})
        min_offset = entry_contract.get("min_search_frame_offset")
        max_offset = entry_contract.get("max_search_frame_offset")
        if (
            min_offset is not None
            and max_offset is not None
            and int(min_offset) == int(max_offset)
        ):
            # Equal bounds are an audited, exact phase contract.  Contact
            # alignment is a heuristic search and must not silently replace
            # that frame (or clamp it back into the global search window).
            return match
        live = self._get_runtime_diagnostics(state).get("foot_contacts") or {}
        if not {"left", "right"} <= live.keys():
            return match
        skill = self.skill_adapter.load_skill(skill_spec.name)
        features = skill.features or {}
        left = np.asarray(features.get("left_foot_contact", []))
        right = np.asarray(features.get("right_foot_contact", []))
        confidence = np.asarray(features.get("foot_contact_confidence", []))
        if not left.size or not right.size or not np.any(confidence > 0.0):
            return match
        search_window = int(
            (self.config.get("matching", {}) or {}).get("search_window", 60)
        )
        end_frame = min(
            int(skill_spec.default_start_frame) + search_window,
            int(match.end_frame or motion.num_frames) - 1,
        )
        aligned = contact_aligned_frame(
            match.start_frame,
            skill_spec.default_start_frame,
            end_frame,
            left,
            right,
            live,
        )
        if aligned == int(match.start_frame):
            return match
        return dataclasses.replace(
            match,
            start_frame=aligned,
            reason=f"{match.reason}+live_contact_phase",
        )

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
        canonical_reference = CanonicalReference.from_reference_frames(
            segment.reference_frames
        )
        tracker_context = self._tracker_context(segment)
        content_fingerprint = reference_fingerprint(canonical_reference)
        if str(segment.segment_type) in {"transition", "bridge", "recovery"}:
            transition_plan = dict((segment.metadata or {}).get("transition_plan") or {})
            fingerprint_payload = {
                "source_asset_id": tracker_context.get("source_asset_id"),
                "target_asset_id": tracker_context.get("target_asset_id"),
                "source_exit_frame": segment.start_frame,
                "target_entry_frame": segment.end_frame,
                "bridge_asset_id": (segment.metadata or {}).get("asset_id"),
                "transition_method": segment.transition_type,
                "transition_length": int(
                    np.asarray(segment.reference_frames.root_pos).shape[0]
                ),
                "transition_plan": transition_plan,
                "reference_fingerprint": content_fingerprint,
            }
            content_fingerprint = hashlib.sha256(
                json.dumps(
                    fingerprint_payload,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                ).encode("utf-8")
            ).hexdigest()
        tracker_context.update(
            {
                "segment_index": self._tracker_segment_index,
                "content_fingerprint": content_fingerprint,
            }
        )
        self._tracker_segment_index += 1
        (segment_dir / "segment_manifest.json").write_text(
            json.dumps(
                {
                    "segment_id": segment.segment_id,
                    "segment_type": segment.segment_type,
                    "action_id": segment.skill_name,
                    "asset_id": (segment.metadata or {}).get("asset_id"),
                    "tracker_context": tracker_context,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        guard_diagnostic = self._guard_segment_before_track(segment, task_output_dir)
        if guard_diagnostic is None:
            track_kwargs = self._runner_track_kwargs(segment, future_reference_frames)
            track_kwargs["tracker_context"] = tracker_context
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
        try:
            final_state = self._get_robot_state()
        except Exception as state_error:
            # A crashed worker cannot supply an observed final state. Preserve
            # its original failure before aborting; never substitute the input pose.
            diagnostics = getattr(track_result, "diagnostics", None) or {}
            attempts = (diagnostics.get("tracker_report") or {}).get("attempts") or []
            failure = {
                "segment_id": segment.segment_id,
                "segment_type": segment.segment_type,
                "skill_name": segment.skill_name,
                "success": False,
                "num_frames": track_result.num_frames,
                "failed_reason": track_result.failed_reason or "final_state_unavailable",
                "failure_class": (attempts[-1].get("failure_class") if attempts else None) or "runtime",
                "final_state_available": False,
                "final_state_error": f"{type(state_error).__name__}: {state_error}",
                "diagnostics": diagnostics,
            }
            (segment_dir / "result.json").write_text(
                json.dumps(failure, indent=2), encoding="utf-8"
            )
            raise RuntimeError(
                f"{failure['failed_reason']}; final state unavailable: {state_error}"
            ) from state_error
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
            "transition_start_state": {
                key: (segment.metadata or {})[key]
                for key in ("start_state_source", "start_root_pos", "start_root_quat_wxyz",
                            "start_root_lin_vel", "start_root_ang_vel", "start_dof_pos",
                            "start_dof_vel", "first_reference_dof_error_rad")
                if key in (segment.metadata or {})
            },
            "future_preview_control": (segment.metadata or {}).get(
                "future_preview_control"
            ),
            "temporal_contract": (segment.metadata or {}).get("temporal_contract"),
            "entry_diagnostics": entry_diagnostics or None,
            "trajectory_generation": (segment.metadata or {}).get("trajectory_generation"),
            "motion_source": motion_source,
            "entry_matching": (segment.metadata or {}).get("entry_matching"),
            "entry_control": (segment.metadata or {}).get("entry_control"),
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
        tracker_summary = self._write_tracker_summary(results, task_output_dir)
        summary["tracker_routing"] = tracker_summary
        (task_output_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        self._write_metrics_summary(task_id, results, task_output_dir)
        self._write_recovery_events(task_output_dir)
        self._write_runtime_transition_replans(task_output_dir)
        self._write_pruned_segments(task_output_dir)
        self._write_temporal_report(task_output_dir)

    def _write_tracker_summary(self, results: list, task_output_dir: Path) -> dict:
        rows = []
        for result in results:
            report = dict((result.diagnostics or {}).get("tracker_report") or {})
            if not report:
                continue
            rows.append(
                {
                    "segment_id": result.segment_id,
                    "segment_type": result.segment_type,
                    "action_id": result.action_id,
                    "asset_id": result.asset_id,
                    "planned_tracker": report.get("planned_tracker"),
                    "executed_tracker": report.get("executed_tracker")
                    or report.get("selected_tracker_id"),
                    "previous_tracker": report.get("previous_tracker"),
                    "success": bool(result.success),
                    "switch_requested": bool(report.get("switch_requested", False)),
                    "switch_executed": bool(report.get("switch_executed", False)),
                    "switch_completed": bool(report.get("switch_completed", False)),
                    "switch_delay_steps": int(report.get("switch_delay_steps", 0) or 0),
                    "handoff_gate_result": report.get("handoff_gate_result"),
                    "failure_reason": result.failed_reason,
                    "fallback_count": int(report.get("fallback_count", 0) or 0),
                    "execution_protocol": report.get("execution_protocol"),
                }
            )
        actual_path = [row["executed_tracker"] for row in rows if row["executed_tracker"]]
        planned_path = [row["planned_tracker"] for row in rows if row["planned_tracker"]]
        tracker_usage: dict[str, dict] = {}
        pair_usage: dict[str, dict] = {}
        same_boundaries = []
        cross_boundaries = []
        for row in rows:
            tracker_id = row["executed_tracker"]
            if not tracker_id:
                continue
            item = tracker_usage.setdefault(tracker_id, {"segments": 0, "successes": 0})
            item["segments"] += 1
            item["successes"] += int(row["success"])
        for previous, current in zip(rows, rows[1:]):
            source = previous["executed_tracker"]
            target = current["executed_tracker"]
            if not source or not target:
                continue
            success = bool(previous["success"] and current["success"])
            bucket = cross_boundaries if source != target else same_boundaries
            bucket.append(success)
            if source != target:
                key = f"{source}->{target}"
                item = pair_usage.setdefault(key, {"boundaries": 0, "successes": 0})
                item["boundaries"] += 1
                item["successes"] += int(success)
        for item in tracker_usage.values():
            item["success_rate"] = item["successes"] / max(1, item["segments"])
        for item in pair_usage.values():
            item["success_rate"] = item["successes"] / max(1, item["boundaries"])
        summary = {
            "sequence_id": self._current_task_id,
            "routing_mode": (self.config.get("tracker_routing", {}) or {}).get("mode", "single"),
            "execution_protocol": (self.config.get("tracker_routing", {}) or {}).get(
                "execution_protocol", "reset_and_retry"
            ),
            "planned_tracker_path": planned_path,
            "actual_tracker_path": actual_path,
            "planned_switch_count": sum(a != b for a, b in zip(planned_path, planned_path[1:])),
            "actual_switch_count": sum(a != b for a, b in zip(actual_path, actual_path[1:])),
            "sequence_success": all(row["success"] for row in rows),
            "tracker_usage": tracker_usage,
            "same_tracker_boundary_count": len(same_boundaries),
            "same_tracker_boundary_success": sum(same_boundaries),
            "cross_tracker_boundary_count": len(cross_boundaries),
            "cross_tracker_boundary_success": sum(cross_boundaries),
            "tracker_pair_handoff": pair_usage,
            "safety_gate_rejections": sum(
                row["handoff_gate_result"] == "rejected" for row in rows
            ),
            "delayed_switches": sum(row["switch_delay_steps"] > 0 for row in rows),
            "fallback_count": sum(row["fallback_count"] for row in rows),
            "failure_types": {
                reason: sum(row["failure_reason"] == reason for row in rows)
                for reason in sorted(
                    {row["failure_reason"] for row in rows if row["failure_reason"]}
                )
            },
            "segments": rows,
        }
        (task_output_dir / "tracker_routing_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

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
            "future_reference_end_behavior": (
                self._future_reference_end_behavior(segment)
            ),
            "segment_label": segment.segment_id,
        }
        control_mode = (segment.metadata or {}).get("control_mode", "policy")
        if control_mode != "policy":
            kwargs["control_mode"] = control_mode
        action_ramp_steps = int((segment.metadata or {}).get("action_ramp_steps", 0))
        if action_ramp_steps > 0:
            kwargs["action_ramp_steps"] = action_ramp_steps
        pd_target_slew = (segment.metadata or {}).get(
            "pd_target_slew_rate_rad_s"
        )
        if pd_target_slew is not None:
            kwargs["pd_target_slew_rate_rad_s"] = float(pd_target_slew)
        future_preview_horizon_steps = int(
            (segment.metadata or {}).get("future_preview_horizon_steps", 0)
        )
        if future_preview_horizon_steps > 0:
            kwargs["future_preview_horizon_steps"] = future_preview_horizon_steps
        if bool((self.config.get("gmt_tracker_audit", {}) or {}).get("capture_step_trace", False)):
            kwargs["capture_step_trace"] = True
        schedule = (segment.metadata or {}).get("perturbation_schedule")
        if schedule:
            # Both the in-process GMT runner and the external tracker workers
            # apply the schedule at the same control step; unsupported workers
            # raise in ExternalTrackerAdapter rather than silently ignoring it.
            kwargs["perturbation_schedule"] = dict(schedule)
        return kwargs

    def _future_reference_end_behavior(self, segment: ReferenceSegment) -> str:
        """Resolve the GMT future-observation contract for one segment.

        Legacy/prevalidated Skill assets were admitted with loop-phase future
        sampling. Finite RL/diffusion clips use terminal hold so their policy
        observation never exposes a discontinuous synthetic end-to-start jump.
        An asset playability contract or an experiment profile may override the
        automatic source-aware choice explicitly.
        """
        metadata = dict(segment.metadata or {})
        explicit = metadata.get("future_reference_end_behavior")
        configured = self.reference_contract.get(
            "future_reference_end_behavior", "hold"
        )
        behavior = explicit if explicit is not None else configured
        behavior = str(behavior).strip().lower()
        if behavior == "auto":
            source = dict(metadata.get("motion_source") or {})
            source_type = str(source.get("source_type") or "").strip().lower()
            generated_source = source_type in {
                "rl_rollout",
                "diffusion_generated",
                "text_motion_generated",
                "generated_motion",
                "runtime_generated",
            }
            generated_entry = str(segment.transition_type or "") == (
                "generated_entry_c2"
            )
            generated_runtime = bool(metadata.get("trajectory_generation"))
            behavior = (
                "hold"
                if generated_source or generated_entry or generated_runtime
                else "wrap"
            )
        if behavior not in {"hold", "wrap"}:
            raise ValueError(
                "reference_contract.future_reference_end_behavior must be "
                f"'auto', 'hold', or 'wrap', got {behavior!r}"
            )
        return behavior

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
