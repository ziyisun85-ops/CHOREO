import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from execution_runtime.canonical import CanonicalReference, CanonicalRobotState
from execution_runtime.metrics import SegmentMetrics
from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.robot_state import ReferenceSegment
from execution_runtime.tracker.adapter import load_tracker_spec
from execution_runtime.tracker.gmt_runner import RunnerTrackResult
from execution_runtime.tracker.registry import (
    CompatibilityMatrix,
    TrackerFactory,
    TrackerRegistry,
    TrackerRouter,
    configure_tracker_selection,
    tracker_catalog,
)


ROOT = Path(__file__).resolve().parents[1]


def profile(name):
    return load_tracker_spec(str(ROOT / "configs/trackers" / f"{name}.yaml"))


def config():
    return yaml.safe_load((ROOT / "configs/harness.yaml").read_text())


class Adapter:
    def __init__(self, *, success=True):
        self.success = success
        self.initialized = 0
        self.tracked = 0
        self.state = CanonicalRobotState(
            np.array([0, 0, .8], np.float32), np.array([1, 0, 0, 0], np.float32),
            np.zeros(23, np.float32), np.zeros(3, np.float32),
            np.zeros(3, np.float32), np.zeros(23, np.float32),
        )

    def initialize(self):
        self.initialized += 1
        return {"contract_verified": False}

    def get_state(self):
        return self.state

    def track(self, reference, **kwargs):
        self.tracked += 1
        return RunnerTrackResult(
            success=self.success, num_frames=2,
            failed_reason=None if self.success else "physical_test_failure",
            metrics=SegmentMetrics(.05, 0, 0, 0, 0, 0, .5, 0, 2),
        )


class Factory:
    def __init__(self, adapters, unavailable=()):
        self.adapters = adapters
        self.created = []
        self.checked = []
        self.unavailable = set(unavailable)

    def create(self, name):
        self.created.append(name)
        return self.adapters[name]

    def preflight(self, name):
        self.checked.append(name)
        return {"available": name not in self.unavailable, "missing": ["missing"]}

    def close(self):
        pass


def test_registry_supports_external_only_and_updates_filtered_default():
    sonic = profile("sonic_g1")
    assert TrackerRegistry([sonic]).default_tracker_id == "sonic_g1"
    registry = TrackerRegistry([profile("gmt_g1"), sonic])
    registry.keep_enabled(["sonic_g1"])
    assert registry.default_tracker_id == "sonic_g1"
    registry.keep_only("sonic_g1")
    assert registry.default_tracker_id == "sonic_g1"


def test_mainline_requires_29_joint_reference_and_control():
    original = config()
    registry = TrackerRegistry.from_config(original, repo_root=ROOT)
    assert registry.default_tracker_id == "twist2_g1"
    assert all(p.reference_joint_dimension == p.controlled_joint_dimension == 29
               for p in registry.enabled_trackers())
    assert "gmt_g1" not in registry.profiles
    assert profile("hact_g1").policy_output_dimension == 21
    with pytest.raises(ValueError, match="gmt_g1 must reference and control 29 joints"):
        configure_tracker_selection(original, "gmt_g1")
    catalog = tracker_catalog(original, repo_root=ROOT)
    gmt = next(row for row in catalog["trackers"] if row["tracker_id"] == "gmt_g1")
    assert not gmt["configured"] and not gmt["selectable"]
    # Legacy utility router (``--tracker risk_aware``): no asset evidence -> no candidate.
    legacy = configure_tracker_selection(original, "risk_aware")
    assert registry.score_candidates(
        "locomotion", {}, config=legacy["tracker_routing"]
    ) == []
    # Paper Eq. (2) default: an asset without eligible evidence rejects the instruction.
    from execution_runtime.tracker.evidence_assignment import AssignmentEvidence, assign_instruction
    empty = AssignmentEvidence({}, ["sonic_g1", "twist2_g1"])
    decision = assign_instruction(["unknown_asset"], empty)
    assert decision["tracker"] is None and decision["reject_reason"]


@pytest.mark.parametrize("name", ["sonic_g1", "twist2_g1", "opentrack_g1", "mimiclite_g1", "hact_g1", "holomotion_g1", "protomotions_gtp_g1", "humanoid_gpt_g1"])
def test_selection_is_persistent_single_controller_and_does_not_mutate_input(name):
    original = config()
    before = copy.deepcopy(original)
    selected = configure_tracker_selection(original, name)
    assert original == before
    assert selected["trackers"]["default_tracker_id"] == name
    assert selected["trackers"]["enabled_tracker_ids"] == [name]
    assert selected["tracker_routing"]["mode"] == "single"
    assert selected["tracker_routing"]["execution_protocol"] == "one_shot"
    assert selected["tracker_routing"]["freeze_validation_db"]
    registry = TrackerRegistry.from_config(selected, repo_root=ROOT)
    assert list(registry.profiles) == [name]


@pytest.mark.parametrize("name", ["from_w1_g1", "nonexistent"])
def test_unadmitted_or_unknown_tracker_is_rejected(name):
    with pytest.raises((ValueError, KeyError)):
        configure_tracker_selection(config(), name)


@pytest.mark.parametrize("name", ["sonic_g1", "twist2_g1", "opentrack_g1", "mimiclite_g1"])
def test_single_tracker_covers_unclassified_segments_without_retry(tmp_path, name):
    selected = Adapter(success=False)
    unused_gmt = Adapter()
    factory = Factory({name: selected, "gmt_g1": unused_gmt})
    router = TrackerRouter(
        TrackerRegistry([profile("gmt_g1"), profile(name)]), factory,
        CompatibilityMatrix(tmp_path / "unwritten.json"),
        routing_config={"mode": "single", "single_tracker_id": name},
    )
    router.initialize()
    reference = CanonicalReference(
        fps=30, root_pos=np.array([[0, 0, .8], [0, 0, .8]], np.float32),
        root_rot=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], np.float32),
        dof_pos=np.zeros((2, 23), np.float32),
    )
    result = router.track(reference, tracker_context={"category": "unknown"})
    assert not result.success
    assert selected.tracked == 1
    assert unused_gmt.initialized == unused_gmt.tracked == 0
    assert set(factory.created) == {name}
    assert set(factory.checked) == {name}
    assert [a["tracker_id"] for a in result.diagnostics["tracker_report"]["attempts"]] == [name]
    assert not (tmp_path / "unwritten.json").exists()


def test_orchestrator_can_start_external_without_gmt_runner(monkeypatch):
    selected = Adapter()
    factory = Factory({"sonic_g1": selected})
    monkeypatch.setattr("execution_runtime.orchestrator.TrackerFactory", lambda *a, **k: factory)
    runtime = HarnessOrchestrator(
        runner=None, skill_registry=None, transition_registry=None, motion_adapter=None,
        config=configure_tracker_selection(config(), "sonic_g1"),
    )
    runtime._initialize_tracker()
    assert runtime._get_robot_state() is not None
    assert runtime.tracker_adapter.active_tracker_id == "sonic_g1"
    assert factory.created == ["sonic_g1", "sonic_g1"]
    assert selected.initialized == 1


def test_missing_selected_resources_fail_before_any_adapter_is_created(tmp_path):
    factory = Factory({}, unavailable=["sonic_g1"])
    router = TrackerRouter(
        TrackerRegistry([profile("sonic_g1")]), factory,
        CompatibilityMatrix(tmp_path / "matrix.json"),
        routing_config={"mode": "single"},
    )
    with pytest.raises(RuntimeError, match="resource preflight failed"):
        router.initialize()
    assert factory.created == []


def test_preflight_checks_hash_and_reports_missing_gmt_resources(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "execution_runtime.tracker.registry.subprocess.run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, "[]\n", ""),
    )
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"frozen checkpoint")
    model = tmp_path / "robot.xml"
    model.write_text("model")
    sonic = replace(
        profile("sonic_g1"), checkpoint=str(checkpoint),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        secondary_checkpoint="", secondary_checkpoint_sha256="",
        runtime_python=sys.executable, robot_model=str(model),
        upstream_root=str(tmp_path), upstream_revision="",
    )
    assert TrackerFactory(TrackerRegistry([sonic]), repo_root=ROOT).preflight("sonic_g1")["available"]
    checkpoint.write_bytes(b"tampered")
    report = TrackerFactory(TrackerRegistry([sonic]), repo_root=ROOT).preflight("sonic_g1")
    assert not report["available"]
    assert "checkpoint_sha256:mismatch" in report["missing"]
    gmt = replace(profile("gmt_g1"), checkpoint=str(tmp_path / "absent"), robot_model=str(model))
    report = TrackerFactory(TrackerRegistry([gmt]), repo_root=ROOT).preflight("gmt_g1")
    assert not report["available"]
    assert any(item.startswith("checkpoint:") for item in report["missing"])


def test_catalog_lists_candidates_without_creating_policies(monkeypatch):
    monkeypatch.setattr(TrackerFactory, "create", lambda *a: pytest.fail("policy initialization forbidden"))
    monkeypatch.setattr(TrackerFactory, "preflight", lambda self, name: {"available": True, "missing": []})
    report = tracker_catalog(config(), repo_root=ROOT, check_resources=True)
    rows = {row["tracker_id"]: row for row in report["trackers"]}
    assert all(rows[name]["selectable"] and rows[name]["configured"] for name in ["sonic_g1", "twist2_g1", "opentrack_g1", "mimiclite_g1", "hact_g1", "holomotion_g1", "protomotions_gtp_g1", "humanoid_gpt_g1"])
    assert not rows["gmt_g1"]["configured"] and not rows["gmt_g1"]["selectable"]
    assert not rows["from_w1_g1"]["selectable"]


def test_automatic_evidence_overlay_requires_matching_asset_fingerprint(tmp_path):
    overlay = tmp_path / "overlay.json"
    overlay.write_text(json.dumps({
        "schema_version": 1,
        "skills": {"asset_a": {"skill_fingerprint": "current", "trackers": {
            "hact_g1": {"checkpoint_sha256": profile("hact_g1").checkpoint_sha256,
                        "single_action_evidence_accepted": True,
                        "status": "passed", "runs": 5, "completed_runs": 5,
                        "admitted_runs": 5, "completion_rate": 1.0, "fall_rate": 0.0,
                        "tracking_error_mean": 0.1, "foot_slip_mean_mps": 0.1,
                        "joint_limit_violation_frame_ratio": 0.0},
        }}},
    }))
    registry = TrackerRegistry([profile("gmt_g1"), profile("hact_g1")])
    router = TrackerRouter(
        registry, Factory({}), CompatibilityMatrix(tmp_path / "base.json"),
        routing_config={"autonomous": True, "mode": "sequence_risk_aware",
                        "execution_protocol": "one_shot", "evidence_overlays": [str(overlay)]},
        handoff_config={"enabled": True},
    )
    admitted = router._candidate_scores(asset_id="asset_a", fingerprint="current", category="unknown")
    stale = router._candidate_scores(asset_id="asset_a", fingerprint="changed", category="unknown")
    assert "hact_g1" in {score["tracker_id"] for score in admitted}
    assert "hact_g1" not in {score["tracker_id"] for score in stale}
    assert admitted[0]["tracker_id"] == "hact_g1"
    assert not router._autonomous_edge_allowed("gmt_g1", "hact_g1", {}, {})


def test_single_selection_cannot_be_overridden_by_pairwise_context(tmp_path):
    factory = Factory({"sonic_g1": Adapter(), "gmt_g1": Adapter()})
    router = TrackerRouter(
        TrackerRegistry([profile("gmt_g1"), profile("sonic_g1")]), factory,
        CompatibilityMatrix(tmp_path / "matrix.json"),
        routing_config={"mode": "single", "single_tracker_id": "sonic_g1"},
    )
    reference = CanonicalReference(
        fps=30, root_pos=np.array([[0, 0, .8], [0, 0, .8]], np.float32),
        root_rot=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], np.float32),
        dof_pos=np.zeros((2, 23), np.float32),
    )
    result = router.track(reference, tracker_context={
        "planned_tracker": "gmt_g1", "forced_pairwise": True,
    })
    assert not result.success
    assert "ineligible" in result.failed_reason
    assert factory.created == []


def test_runtime_preserves_worker_failure_when_no_final_state_is_available(tmp_path, monkeypatch):
    runtime = HarnessOrchestrator.__new__(HarnessOrchestrator)
    runtime._tracker_segment_index = 0
    monkeypatch.setattr(runtime, "_tracker_context", lambda segment: {})
    monkeypatch.setattr(runtime, "_guard_segment_before_track", lambda *args: None)
    monkeypatch.setattr(runtime, "_runner_track_kwargs", lambda *args: {})
    monkeypatch.setattr(runtime, "_track_segment", lambda *args: RunnerTrackResult(
        success=False, num_frames=0, failed_reason="original_worker_failure",
        diagnostics={"tracker_report": {"attempts": [{"failure_reason": "original_worker_failure"}]}},
    ))

    def unavailable():
        raise RuntimeError("worker state lost")

    monkeypatch.setattr(runtime, "_get_robot_state", unavailable)
    reference = CanonicalReference(
        fps=30, root_pos=np.array([[0, 0, .8], [0, 0, .8]], np.float32),
        root_rot=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], np.float32),
        dof_pos=np.zeros((2, 23), np.float32),
    )
    segment = ReferenceSegment(
        segment_id="failed", segment_type="skill", skill_name="hold_arms_out",
        reference_frames=reference.to_reference_frames(),
    )
    with pytest.raises(RuntimeError, match="original_worker_failure.*final state unavailable"):
        runtime._execute_segment(segment, tmp_path)
    saved = json.loads(next(tmp_path.rglob("result.json")).read_text())
    assert saved["failed_reason"] == "original_worker_failure"
    assert saved["final_state_available"] is False
    assert saved["diagnostics"]["tracker_report"]["attempts"]
    assert not list(tmp_path.rglob("robot_state_final.npz"))
