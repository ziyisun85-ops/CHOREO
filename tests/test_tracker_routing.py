import importlib.util
import json
from dataclasses import replace
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import yaml

if importlib.util.find_spec("torch") is None:
    sys.modules["torch"] = types.ModuleType("torch")

from execution_runtime.canonical import (
    CanonicalAction,
    CanonicalReference,
    CanonicalRobotState,
)
from execution_runtime.metrics import SegmentMetrics
from execution_runtime.orchestrator import HarnessOrchestrator
from source_adapter.skill import load_skill
from execution_runtime.tracker.adapter import load_tracker_spec
from execution_runtime.tracker.external import ExternalTrackerAdapter
from execution_runtime.tracker.gmt_runner import RunnerTrackResult
from execution_runtime.tracker.registry import (
    CompatibilityMatrix,
    TrackerRegistry,
    TrackerRouter,
    reference_fingerprint,
    wilson_lower_bound,
)
from execution_runtime.tracker.worker import (
    _blend_handoff_target,
    _handoff_alpha,
    _handoff_settings,
    _project_joint_target,
)


ROOT = Path(__file__).resolve().parents[1]


def state(*, tilt: float = 0.0) -> CanonicalRobotState:
    return CanonicalRobotState(
        root_pos=np.array([0.0, 0.0, 0.8], np.float32),
        root_quat=np.array(
            [np.cos(tilt / 2.0), np.sin(tilt / 2.0), 0.0, 0.0], np.float32
        ),
        dof_pos=np.zeros(23, np.float32),
        root_lin_vel=np.zeros(3, np.float32),
        root_ang_vel=np.zeros(3, np.float32),
        dof_vel=np.zeros(23, np.float32),
    )


def reference(frames: int = 2) -> CanonicalReference:
    return CanonicalReference(
        fps=30.0,
        root_pos=np.column_stack(
            [np.arange(frames, dtype=np.float32) * 0.02, np.zeros(frames), np.full(frames, 0.8)]
        ).astype(np.float32),
        root_rot=np.array([[0.0, 0.0, 0.0, 1.0]] * frames, np.float32),
        dof_pos=np.zeros((frames, 23), np.float32),
    )


def profiles():
    gmt = load_tracker_spec(str(ROOT / "configs/trackers/gmt_g1.yaml"))
    opentrack = load_tracker_spec(str(ROOT / "configs/trackers/opentrack_g1.yaml"))
    twist = load_tracker_spec(str(ROOT / "configs/trackers/twist2_g1.yaml"))
    return gmt, opentrack, twist


def record(profile, successes: int, trials: int, **metrics):
    return {
        "checkpoint_sha256": profile.checkpoint_sha256,
        "status": "passed" if successes == trials else "failed",
        "runs": trials,
        "completed_runs": successes,
        "admitted_runs": successes,
        "completion_rate": successes / trials,
        "falls": trials - successes,
        "fall_rate": (trials - successes) / trials,
        "tracking_error_mean": metrics.get("tracking", 0.05),
        "foot_slip_mean_mps": metrics.get("slip", 0.02),
        "joint_limit_violation_frame_ratio": metrics.get("joint_limit", 0.0),
    }


def matrix_file(path: Path, skills: dict) -> CompatibilityMatrix:
    path.write_text(
        json.dumps({"schema_version": 1, "skills": skills}), encoding="utf-8"
    )
    return CompatibilityMatrix(path)


def scoring_config(**overrides):
    config = {
        "prior_strength": 0.0,
        "min_validation_trials": 1,
        "utility_weights": {
            "success": 1.0,
            "completion": 0.0,
            "fall": 0.0,
            "tracking": 0.0,
            "slip": 0.0,
            "joint_limit": 0.0,
            "uncertainty": 0.0,
        },
    }
    config.update(overrides)
    return config


def test_wilson_and_small_sample_calibration():
    gmt, opentrack, _ = profiles()
    assert wilson_lower_bound(1, 1) < wilson_lower_bound(18, 20)
    registry = TrackerRegistry([gmt, opentrack])
    scores = registry.score_candidates(
        "locomotion",
        {
            "gmt_g1": record(gmt, 1, 1),
            "opentrack_g1": record(opentrack, 18, 20),
        },
        config=scoring_config(),
    )
    assert scores[0]["tracker_id"] == "opentrack_g1"

    shrunk = registry.score_candidates(
        "locomotion",
        {"gmt_g1": record(gmt, 1, 1)},
        priors={
            "category": {"gmt_g1": record(gmt, 5, 10)},
            "global": {},
        },
        config={"prior_strength": 5.0},
    )[0]
    assert 0.5 < shrunk["completion_score"] < 1.0
    assert shrunk["uncertainty"] > 0.0


def test_external_canonical_action_and_handoff_schedule_contract():
    action = ExternalTrackerAdapter._canonical_action(
        {"canonical_action": np.arange(29, dtype=np.float32).tolist()}
    )
    assert action is not None
    assert action.action_type == "joint_position_target"
    assert action.values.shape == (23,)
    assert _handoff_alpha(0, 3, "linear") == pytest.approx(1.0 / 3.0)
    assert _handoff_alpha(2, 3, "linear") == 1.0
    assert _handoff_alpha(0, 3, "smoothstep") < 1.0 / 3.0
    previous, steps, schedule = _handoff_settings(
        {
            "previous_target": np.zeros(29, np.float32),
            "ramp_steps": 3,
            "ramp_schedule": "smoothstep",
        }
    )
    blended, alpha = _blend_handoff_target(
        np.ones(29, np.float32), previous, 0, steps, schedule
    )
    assert alpha == pytest.approx(_handoff_alpha(0, 3, "smoothstep"))
    assert np.allclose(blended, alpha)
    with pytest.raises(ValueError, match="unsupported"):
        _handoff_alpha(0, 3, "cosine")


def test_native_target_projection_preserves_a_real_joint_limit_interior():
    class Model:
        jnt_range = np.array(
            [[0.0, 0.0], [-1.0, 1.0], [-0.3, 0.3]], dtype=np.float32
        )

    projected, report = _project_joint_target(
        np.array([-2.0, 0.8], dtype=np.float32),
        Model(),
        np.array([1, 2]),
        0.05,
    )
    assert np.allclose(projected, [-0.95, 0.25])
    assert report["enabled"]
    assert report["clipped_joint_count"] == 2
    assert report["max_correction_rad"] == pytest.approx(1.05)


def test_prior_fallback_and_frozen_database(tmp_path):
    gmt, opentrack, _ = profiles()
    registry = TrackerRegistry([gmt, opentrack])
    category = registry.score_candidates(
        "locomotion",
        {},
        priors={
            "category": {"opentrack_g1": record(opentrack, 9, 10)},
            "global": {"gmt_g1": record(gmt, 6, 10)},
        },
    )
    sources = {item["tracker_id"]: item["source"] for item in category}
    assert sources == {"gmt_g1": "global", "opentrack_g1": "category"}

    path = tmp_path / "matrix.json"
    matrix = matrix_file(path, {})
    before = path.read_bytes()
    matrix.freeze()
    with pytest.raises(RuntimeError, match="frozen"):
        matrix.update(
            asset_id="asset",
            action_id="walk",
            fingerprint="fingerprint",
            profile=gmt,
            report={"completed": True},
        )
    assert path.read_bytes() == before


def test_tracker_aware_off_and_final_profile_remain_single_gmt():
    gmt, opentrack, _ = profiles()
    registry = TrackerRegistry([gmt, opentrack])
    registry.keep_only(registry.default_tracker_id)
    assert [profile.name for profile in registry.enabled_trackers()] == ["gmt_g1"]
    final_profile = yaml.safe_load(
        (ROOT / "experiments/transition/config/final_93p8_v1.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert final_profile["tracker"]["tracker_id"] == "gmt_g1"
    assert "tracker_routing" not in final_profile


def test_multitracker_candidates_are_separate_from_integration_and_legacy_fallbacks():
    """Candidate trackers cannot silently enter non-forced integration runs."""
    config = yaml.safe_load(
        (ROOT / "experiments/transition/config/tracker_aware_vchg_v1.yaml").read_text(
            encoding="utf-8"
        )
    )
    tracker = config["tracker"]
    assert tracker["candidate_tracker_ids"] == [
        "gmt_g1",
        "sonic_g1",
        "twist2_g1",
        "opentrack_g1",
        "holomotion_g1",
        "hact_g1",
    ]
    assert tracker["enabled_tracker_ids"] == ["gmt_g1", "sonic_g1"]
    assert set(tracker["enabled_tracker_ids"]).issubset(
        tracker["candidate_tracker_ids"]
    )
    assert config["tracker_routing"]["require_validated_handoff_routes"] is True

    for path in sorted((ROOT / "configs/trackers").glob("*_g1.yaml")):
        assert "fallback" not in yaml.safe_load(path.read_text(encoding="utf-8"))


def test_pairwise_candidates_remain_ineligible_for_integration_routing():
    registry = TrackerRegistry.from_directory(ROOT / "configs/trackers")
    configured = [
        "gmt_g1",
        "sonic_g1",
        "twist2_g1",
        "opentrack_g1",
        "holomotion_g1",
        "hact_g1",
    ]
    registry.keep_enabled(configured)
    assert [profile.name for profile in registry.candidate_trackers()] == [
        "gmt_g1",
        "holomotion_g1",
        "twist2_g1",
        "sonic_g1",
        "hact_g1",
        "opentrack_g1",
    ]
    assert [profile.name for profile in registry.enabled_trackers()] == [
        "gmt_g1",
        "holomotion_g1",
        "twist2_g1",
        "sonic_g1",
        "hact_g1",
        "opentrack_g1",
    ]






class FakeFactory:
    def __init__(self, adapters, *, unavailable=()):
        self.adapters = adapters
        self.unavailable = set(unavailable)

    def create(self, tracker_id):
        return self.adapters[tracker_id]

    def close(self):
        pass

    def release(self, tracker_id):
        pass

    def preflight(self, tracker_id):
        available = tracker_id not in self.unavailable
        return {
            "available": available,
            "missing": [] if available else [f"runtime_python:{tracker_id}"],
            "tracker_id": tracker_id,
        }


class FakeAdapter:
    def __init__(self, tracker_id, initial_state, *, success=True, actions=None):
        self.tracker_id = tracker_id
        self.state = initial_state
        self.success = success
        self.actions = list(actions or [np.zeros(23, np.float32)])
        self.events = []
        self.track_kwargs = []
        self.reset_count = 0
        self.applied_actions = 0

    def initialize(self):
        self.events.append("initialize")
        return {"initialized": True, "contract_verified": False, "actual_dimensions": {}}

    def reset(self, value):
        self.events.append("reset")
        self.reset_count += 1
        self.state = value

    def get_state(self):
        return self.state

    def get_canonical_action(self):
        return CanonicalAction("joint_position_target", self.actions[-1].copy())

    def prewarm(self, value, target, *, future_reference=None, steps=3):
        self.events.append(f"prewarm:{steps}")
        index = min(len(self.actions) - 1, len([e for e in self.events if e.startswith("prewarm")]) - 1)
        return {
            "supported": True,
            "steps": steps,
            "padding": "repeat_earliest_real_state",
            "canonical_action": CanonicalAction(
                "joint_position_target", self.actions[index].copy()
            ),
        }

    def track(self, target, **kwargs):
        self.events.append("track")
        self.applied_actions += 1
        self.track_kwargs.append(kwargs)
        metrics = SegmentMetrics(0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0, 2)
        return RunnerTrackResult(
            success=self.success,
            num_frames=2,
            failed_reason=None if self.success else "fell",
            metrics=metrics,
            diagnostics={"tracker_report": {"fell": not self.success}},
        )


def make_router(tmp_path, *, target_success=True, target_actions=None, state_value=None):
    gmt, opentrack, _ = profiles()
    robot_state = state_value or state()
    source = FakeAdapter("gmt_g1", robot_state)
    target = FakeAdapter(
        "opentrack_g1",
        robot_state,
        success=target_success,
        actions=target_actions,
    )
    router = TrackerRouter(
        TrackerRegistry([gmt, opentrack]),
        FakeFactory({"gmt_g1": source, "opentrack_g1": target}),
        CompatibilityMatrix(tmp_path / "missing.json"),
        routing_config={
            "enabled": True,
            "mode": "sequence_risk_aware",
            "execution_protocol": "one_shot",
            "freeze_validation_db": True,
        },
        handoff_config={
            "enabled": True,
            "prewarm_steps": 3,
            "max_delay_steps": 2,
            "ramp_steps": 3,
            "safety_gate": {"max_action_disagreement": 0.6},
        },
    )
    router.initialize()
    router.reset(robot_state)
    return router, source, target


def tracking_context(**overrides):
    context = {
        "sequence_id": "test",
        "segment_index": 1,
        "segment_type": "skill",
        "asset_id": "asset",
        "action_id": "walk",
        "category": "locomotion",
        "planned_tracker": "opentrack_g1",
        "low_dynamic": True,
        "high_dynamic": False,
    }
    context.update(overrides)
    return context


def test_handoff_prewarm_gate_ramp_and_one_shot(tmp_path):
    router, source, target = make_router(
        tmp_path, target_actions=[np.full(23, 0.1, np.float32)]
    )
    result = router.track(reference(), tracker_context=tracking_context())
    report = result.diagnostics["tracker_report"]
    assert target.events.index("prewarm:3") < target.events.index("track")
    assert target.applied_actions == 1
    assert source.applied_actions == 0
    assert report["planned_tracker"] == "opentrack_g1"
    assert report["executed_tracker"] == "opentrack_g1"
    assert report["switch_executed"]
    assert target.track_kwargs[0]["handoff_ramp_steps"] == 3
    assert len(report["attempts"]) == 1

    failed_router, failed_source, failed_target = make_router(
        tmp_path / "failed", target_success=False
    )
    failed = failed_router.track(reference(), tracker_context=tracking_context())
    assert not failed.success
    assert failed_target.applied_actions == 1
    assert failed_source.applied_actions == 0
    assert len(failed.diagnostics["tracker_report"]["attempts"]) == 1

    init_router, init_source, init_target = make_router(tmp_path / "init-failed")
    init_target.initialize = lambda: (_ for _ in ()).throw(
        RuntimeError("missing dependency")
    )
    init_failed = init_router.track(
        reference(), tracker_context=tracking_context()
    )
    init_report = init_failed.diagnostics["tracker_report"]
    assert not init_failed.success
    assert init_report["executed_tracker"] is None
    assert init_report["handoff_gate_result"] == "rejected"
    assert init_source.applied_actions == init_target.applied_actions == 0


def test_same_tracker_segments_preserve_controller_state(tmp_path):
    router, source, target = make_router(tmp_path)
    resets_before = source.reset_count

    first = router.track(
        reference(),
        tracker_context=tracking_context(planned_tracker="gmt_g1"),
    )
    second = router.track(
        reference(),
        tracker_context=tracking_context(
            planned_tracker="gmt_g1",
            segment_index=2,
        ),
    )

    assert first.success and second.success
    assert source.applied_actions == 2
    assert source.reset_count == resets_before
    assert target.applied_actions == 0




def test_initial_stabilization_resets_controller_once():
    canonical_state = state()
    adapter = FakeAdapter("gmt_g1", canonical_state)
    orchestrator = HarnessOrchestrator.__new__(HarnessOrchestrator)
    orchestrator.config = {
        "initial_stabilization": {
            "reset_controller_after_stabilization": True,
            "reset_controller_after_stabilization_actions": ["crouch_down"],
        }
    }
    orchestrator.tracker_adapter = adapter

    assert orchestrator._reset_controller_after_initial_stabilization(
        canonical_state.to_robot_state(), initial_skill="crouch_down"
    )
    assert adapter.reset_count == 1
    assert adapter.state.root_quat_order == "wxyz"

    orchestrator.config["initial_stabilization"][
        "reset_controller_after_stabilization"
    ] = False
    assert not orchestrator._reset_controller_after_initial_stabilization(
        canonical_state.to_robot_state(), initial_skill="crouch_down"
    )
    assert adapter.reset_count == 1

    orchestrator.config["initial_stabilization"][
        "reset_controller_after_stabilization"
    ] = True
    assert not orchestrator._reset_controller_after_initial_stabilization(
        canonical_state.to_robot_state(), initial_skill="b4_-_stand_to_walk_back_stageii"
    )
    assert adapter.reset_count == 1


def test_handoff_rejection_and_delay(tmp_path):
    tilted_router, tilted_source, tilted_target = make_router(
        tmp_path / "tilted", state_value=state(tilt=0.8)
    )
    tilted = tilted_router.track(reference(), tracker_context=tracking_context())
    tilted_report = tilted.diagnostics["tracker_report"]
    assert not tilted.success
    assert tilted.failed_reason == "handoff_gate_rejected"
    assert tilted_report["executed_tracker"] is None
    assert tilted_report["handoff_gate_result"] == "rejected"
    assert tilted_target.applied_actions == 0
    assert tilted_source.applied_actions == 0

    delayed_router, delayed_source, delayed_target = make_router(
        tmp_path / "delayed",
        target_actions=[
            np.ones(23, np.float32),
            np.full(23, 0.1, np.float32),
        ],
    )
    delayed = delayed_router.track(reference(frames=6), tracker_context=tracking_context())
    delayed_report = delayed.diagnostics["tracker_report"]
    assert delayed_report["switch_executed"]
    assert delayed_report["switch_delay_steps"] == 2
    assert delayed_report["actual_delay_executed"]
    assert delayed_report["actual_delay_control_steps"] == 2
    assert delayed_source.applied_actions == 1
    assert "prewarm:5" in delayed_target.events

    pending_delay_router, pending_delay_source, pending_delay_target = make_router(
        tmp_path / "pending-delay",
        target_actions=[np.ones(23, np.float32)],
    )
    pending_delay = pending_delay_router.track(
        reference(frames=6), tracker_context=tracking_context()
    )
    pending_report = pending_delay.diagnostics["tracker_report"]
    assert not pending_delay.success
    assert pending_delay.failed_reason == "handoff_gate_rejected_after_source_delay"
    assert pending_report["actual_delay_executed"]
    assert pending_delay_source.applied_actions == 1
    assert pending_delay_target.applied_actions == 0

    ramp_router, ramp_source, ramp_target = make_router(
        tmp_path / "ramp-controlled",
        target_actions=[np.ones(23, np.float32)],
    )
    ramp_router.handoff_config.update(
        {"max_ramp_steps": 12, "max_target_delta_per_step": 0.1}
    )
    ramp_controlled = ramp_router.track(
        reference(frames=6), tracker_context=tracking_context()
    )
    ramp_report = ramp_controlled.diagnostics["tracker_report"]
    assert ramp_controlled.success
    assert ramp_report["action_disagreement_controlled"]
    assert ramp_report["ramp_steps"] == 10
    assert ramp_source.applied_actions == 0
    assert ramp_target.applied_actions == 1

    incompatible_router, incompatible_source, incompatible_target = make_router(
        tmp_path / "incompatible"
    )
    incompatible_target.get_canonical_action = lambda: None
    incompatible_target.prewarm = lambda *args, **kwargs: {
        "supported": True,
        "steps": 3,
        "padding": "repeat_earliest_real_state",
        "canonical_action": None,
    }
    incompatible = incompatible_router.track(
        reference(), tracker_context=tracking_context(low_dynamic=False)
    )
    assert not incompatible.success
    assert incompatible.failed_reason == "handoff_gate_rejected"
    assert incompatible.diagnostics["tracker_report"]["executed_tracker"] is None
    assert incompatible_target.applied_actions == 0
    assert incompatible_source.applied_actions == 0


def test_stale_plan_fails_closed_when_planned_tracker_is_unavailable(tmp_path):
    gmt, opentrack, _ = profiles()
    robot_state = state()
    source = FakeAdapter("gmt_g1", robot_state)
    target = FakeAdapter("opentrack_g1", robot_state)
    router = TrackerRouter(
        TrackerRegistry([gmt, opentrack]),
        FakeFactory(
            {"gmt_g1": source, "opentrack_g1": target},
            unavailable={"opentrack_g1"},
        ),
        CompatibilityMatrix(tmp_path / "missing.json"),
        routing_config={
            "enabled": True,
            "execution_protocol": "one_shot",
            "freeze_validation_db": True,
        },
    )
    router.initialize()
    router.reset(robot_state)

    result = router.track(reference(), tracker_context=tracking_context())

    assert not result.success
    assert result.failed_reason == (
        "planned_tracker_unavailable_or_ineligible:opentrack_g1"
    )
    report = result.diagnostics["tracker_report"]
    assert report["executed_tracker"] is None
    assert not report["resource_preflight"]["available"]
    assert source.applied_actions == target.applied_actions == 0


def routing_matrix(tmp_path, registry, utilities):
    skills = {}
    for index, tracker_successes in enumerate(utilities):
        trackers = {
            tracker_id: record(registry.get(tracker_id), successes, 20)
            for tracker_id, successes in tracker_successes.items()
        }
        skills[f"asset{index}"] = {
            "action_id": f"walk{index}",
            "category": "locomotion",
            "skill_fingerprint": f"fp{index}",
            "trackers": trackers,
        }
    return matrix_file(tmp_path / "routing.json", skills)


def test_sequence_planner_switch_cost_limits_and_transition_candidates(tmp_path):
    gmt, opentrack, twist = profiles()
    registry = TrackerRegistry([gmt, opentrack, twist])
    matrix = routing_matrix(
        tmp_path,
        registry,
        [
            {"gmt_g1": 20, "opentrack_g1": 10},
            {"gmt_g1": 18, "opentrack_g1": 19},
            {"gmt_g1": 5, "opentrack_g1": 20},
        ],
    )
    router = TrackerRouter(
        registry,
        FakeFactory({}),
        matrix,
        routing_config={
            "enabled": True,
            "mode": "sequence_risk_aware",
            "freeze_validation_db": True,
            **scoring_config(),
            "min_switch_gain": 0.05,
            "max_switches_per_sequence": 1,
            "handoff_weights": {
                "switch": 0.10,
                "state": 0.0,
                "contact": 0.0,
                "pair_failure": 0.0,
                "high_dynamic": 0.0,
                "uncertainty": 0.0,
            },
        },
    )
    segments = [
        {
            "segment_index": index,
            "segment_type": "skill",
            "action_id": f"walk{index}",
            "asset_id": f"asset{index}",
            "content_fingerprint": f"fp{index}",
            "category": "locomotion",
            "boundary": {},
        }
        for index in range(3)
    ]
    small_gain_plan = router.plan_sequence(segments[:2])
    assert small_gain_plan["planned_tracker_path"] == ["gmt_g1", "gmt_g1"]
    plan = router.plan_sequence(segments)
    assert plan["planned_tracker_path"][2] == "opentrack_g1"
    assert plan["planned_switch_count"] == 1

    transition = dict(segments[1])
    transition.update(
        {
            "segment_type": "transition",
            "asset_id": "",
            "content_fingerprint": "transition-fp",
            "candidate_trackers": ["gmt_g1", "opentrack_g1"],
        }
    )
    transition_plan = router.plan_sequence([segments[0], transition])
    assert set(transition_plan["segments"][1]["candidate_trackers"]) <= {
        "gmt_g1",
        "opentrack_g1",
    }

    unknown = dict(segments[0], category="unknown")
    unknown_plan = router.plan_sequence([unknown])
    assert unknown_plan["planned_tracker_path"] == ["gmt_g1"]


@pytest.mark.requires_skill_payload("sm_f59e6e3de007", "sm_55c30c885de3")
def test_real_validation_db_selects_gmt_then_twist2():
    config = yaml.safe_load(
        (ROOT / "experiments/transition/config/tracker_aware_vchg_v1.yaml").read_text(
            encoding="utf-8"
        )
    )
    profile_names = ("gmt_g1", "opentrack_g1", "twist2_g1", "sonic_g1")
    registry = TrackerRegistry(
        [
            load_tracker_spec(str(ROOT / "configs/trackers" / f"{name}.yaml"))
            for name in profile_names
        ]
    )
    router = TrackerRouter(
        registry,
        FakeFactory({}),
        CompatibilityMatrix(ROOT / "assets/trackers/compatibility_matrix.json"),
        routing_config=config["tracker_routing"],
        handoff_config=config["handoff"],
    )
    segments = []
    previous_reference = None
    for index, asset_id in enumerate(("sm_f59e6e3de007", "sm_55c30c885de3")):
        motion = load_skill(str(ROOT / "assets/actions/skills"), asset_id)
        current_reference = CanonicalReference(
            motion.fps,
            motion.root_pos,
            motion.root_rot,
            motion.dof_pos,
            feature_channels=motion.features,
        )
        boundary = (
            HarnessOrchestrator._routing_boundary(
                previous_reference, current_reference, "locomotion"
            )
            if previous_reference is not None
            else {}
        )
        segments.append(
            {
                "segment_index": index,
                "segment_type": "skill",
                "action_id": motion.action_id,
                "asset_id": asset_id,
                "content_fingerprint": reference_fingerprint(current_reference),
                "category": "locomotion",
                "boundary": boundary,
            }
        )
        previous_reference = current_reference
    plan = router.plan_sequence(segments)
    assert plan["planned_tracker_path"] == ["gmt_g1", "twist2_g1"]
    assert plan["planned_switch_count"] == 1
