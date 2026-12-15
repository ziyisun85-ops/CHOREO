"""Paper Sec. 3.2 / Eq. (2): evidence-guided, instruction-level tracker assignment."""

import json

import pytest

from execution_runtime.tracker.evidence_assignment import (
    EVIDENCE_SCHEMA,
    AssignmentEvidence,
    AssignmentEvidenceError,
    assign_instruction,
)
from execution_runtime.tracker.registry import (
    AssignmentRejectedError,
    TrackerRegistry,
    TrackerRouter,
)
from test_tracker_routing import FakeAdapter, FakeFactory, matrix_file, profiles, state


def rec(successes, mpjpe=0.05, velocity=0.3, runs=3):
    return {"runs": runs, "successes": successes, "mpjpe_m": mpjpe, "velocity_error_mps": velocity}


def evidence(assets, trackers=("a", "b", "c")):
    return AssignmentEvidence(assets, trackers)


def test_eligibility_is_at_least_one_success_and_intersects_over_assets():
    ev = evidence({
        "x": {"a": rec(3), "b": rec(1), "c": rec(0)},
        "y": {"a": rec(0), "b": rec(2), "c": rec(3)},
    })
    assert ev.eligible_trackers("x") == ["a", "b"]
    out = assign_instruction(["x", "y"], ev)
    assert out["pool"] == ["b"] and out["tracker"] == "b"
    assert out["deciding_criterion"] == "single_eligible"


def test_pooled_success_is_exact_and_dominates_mpjpe():
    # a: (3+1)/(3+3)=2/3, b: (2+2)/(3+3)=2/3 -> tie on success, then MPJPE.
    ev = evidence({
        "x": {"a": rec(3, mpjpe=0.09), "b": rec(2, mpjpe=0.02), "c": rec(3, mpjpe=0.01)},
        "y": {"a": rec(1, mpjpe=0.01), "b": rec(2, mpjpe=0.02), "c": rec(2, mpjpe=0.01)},
    })
    out = assign_instruction(["x", "y"], ev)
    # c pools 5/6 and wins on success despite nothing else.
    assert out["tracker"] == "c" and out["deciding_criterion"] == "pooled_success"
    out = assign_instruction(["x", "y"], ev, trackers=["a", "b"])
    assert out["scores"]["a"]["pooled_success"] == out["scores"]["b"]["pooled_success"]
    assert out["tracker"] == "b" and out["deciding_criterion"] == "mpjpe"


def test_pooled_not_averaged_rates():
    # Different run counts: pooled 4/7 vs mean-of-rates (1/1+3/6)/2=0.75.
    ev = evidence({
        "x": {"a": rec(1, runs=1), "b": rec(3)},
        "y": {"a": rec(3, runs=6), "b": rec(2)},
    }, trackers=("a", "b"))
    out = assign_instruction(["x", "y"], ev)
    assert out["scores"]["a"]["successes"] == 4 and out["scores"]["a"]["runs"] == 7
    assert out["tracker"] == "b"  # 5/6 > 4/7


def test_velocity_then_tracker_id_break_remaining_ties():
    ev = evidence({"x": {"a": rec(3, velocity=0.4), "b": rec(3, velocity=0.2), "c": rec(3, velocity=0.2)}})
    out = assign_instruction(["x"], ev)
    assert out["tracker"] == "b" and out["deciding_criterion"] == "tracker_id"
    out = assign_instruction(["x"], ev, trackers=["a", "b"])
    assert out["tracker"] == "b" and out["deciding_criterion"] == "velocity_error"


def test_empty_pool_rejects_instruction():
    ev = evidence({"x": {"a": rec(3)}, "y": {"b": rec(3)}})
    out = assign_instruction(["x", "y"], ev)
    assert out["tracker"] is None and out["pool"] == []
    assert out["reject_reason"] == "no_tracker_eligible_for_all_assets"


def test_invalid_counts_are_refused():
    with pytest.raises(AssignmentEvidenceError):
        evidence({"x": {"a": rec(4)}})


def _router(tmp_path, assets):
    gmt, opentrack, _ = profiles()
    registry = TrackerRegistry([gmt, opentrack])
    factory = FakeFactory({gmt.name: FakeAdapter(gmt.name, state()),
                           opentrack.name: FakeAdapter(opentrack.name, state())})
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps({
        "schema": EVIDENCE_SCHEMA, "schema_version": 1,
        "trackers": [gmt.name, opentrack.name], "assets": assets,
    }), encoding="utf-8")
    router = TrackerRouter(
        registry, factory, matrix_file(tmp_path / "matrix.json", {}),
        routing_config={"enabled": True, "autonomous": False, "mode": "evidence_lexicographic",
                        "assignment_evidence": str(path), "execution_protocol": "one_shot",
                        "max_switches_per_sequence": 3},
        handoff_config={"enabled": False},
    )
    return router, path


def test_router_plans_one_tracker_without_switches(tmp_path):
    router, path = _router(tmp_path, {
        "x": {"gmt_g1": rec(3, mpjpe=0.08), "opentrack_g1": rec(3, mpjpe=0.03)},
        "y": {"gmt_g1": rec(3, mpjpe=0.01), "opentrack_g1": rec(3, mpjpe=0.04)},
    })
    assert router.routing_config["max_switches_per_sequence"] == 0
    plan = router.plan_sequence([
        {"action_id": "walk", "asset_id": "x", "category": "locomotion"},
        {"action_id": "kick", "asset_id": "y", "category": "manipulation"},
    ])
    # Per-asset best would switch (opentrack -> gmt); Eq. (2) keeps one tracker.
    assert plan["mode"] == "evidence_lexicographic"
    assert plan["planned_tracker_path"] == ["opentrack_g1", "opentrack_g1"]
    assert plan["planned_switch_count"] == 0
    assert plan["assignment"]["deciding_criterion"] == "mpjpe"
    assert plan["assignment"]["evidence"]["path"] == str(path)
    assert all(s["candidate_trackers"] == ["opentrack_g1"] for s in plan["segments"])


def test_router_rejects_instruction_without_common_tracker(tmp_path):
    router, _ = _router(tmp_path, {
        "x": {"gmt_g1": rec(3), "opentrack_g1": rec(0)},
        "y": {"gmt_g1": rec(0), "opentrack_g1": rec(3)},
    })
    with pytest.raises(AssignmentRejectedError) as info:
        router.plan_sequence([{"asset_id": "x"}, {"asset_id": "y"}])
    assert info.value.decision["pool"] == []


def test_evidence_mode_refuses_autonomous_switching(tmp_path):
    with pytest.raises(ValueError):
        router, _ = _router(tmp_path, {"x": {"gmt_g1": rec(3)}})
        router.configure(routing_config={**router.routing_config, "autonomous": True},
                         handoff_config={"enabled": True})
