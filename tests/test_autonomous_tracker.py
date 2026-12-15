"""Software routing checks with synthetic evidence and fake controllers only."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.tracker.adapter import load_tracker_spec
from execution_runtime.tracker.registry import (
    TrackerRegistry,
    TrackerRouter,
    configure_tracker_selection,
    reference_fingerprint,
)
from test_tracker_routing import (
    ROOT,
    FakeAdapter,
    FakeFactory,
    matrix_file,
    profiles,
    record,
    reference,
    scoring_config,
    state,
)


def autonomous_router(tmp_path, trials=((20, 1), (1, 20)), *, target_success=True):
    source_profile, target_profile, _ = profiles()
    registry = TrackerRegistry([source_profile, target_profile])
    source = FakeAdapter(source_profile.name, state())
    target = FakeAdapter(target_profile.name, state(), success=target_success)
    factory = FakeFactory({source_profile.name: source, target_profile.name: target})
    library_root = tmp_path / "skills"
    segments, skills = [], {}
    for index, (source_trials, target_trials) in enumerate(trials):
        asset_id = f"asset{index}"
        fingerprint = f"fingerprint{index}"
        (library_root / asset_id).mkdir(parents=True)
        (library_root / asset_id / "metadata.yaml").write_text("{}", encoding="utf-8")
        segments.append({
            "action_id": f"walk{index}", "asset_id": asset_id,
            "content_fingerprint": fingerprint, "category": "locomotion",
        })
        skills[asset_id] = {
            "action_id": f"walk{index}", "category": "locomotion",
            "skill_fingerprint": fingerprint,
            "trackers": {
                source_profile.name: record(source_profile, source_trials, source_trials),
                target_profile.name: record(target_profile, target_trials, target_trials),
            },
        }
    matrix = matrix_file(tmp_path / "matrix.json", skills)
    router = TrackerRouter(
        registry, factory, matrix,
        routing_config={
            "enabled": True, "autonomous": True, "mode": "sequence_risk_aware",
            "execution_protocol": "one_shot", "freeze_validation_db": True,
            "active_skill_library_root": str(library_root),
            **scoring_config(),
        },
        handoff_config={"enabled": True, "max_delay_steps": 0},
    )
    return router, segments, source, target


def admit_edge(tmp_path, router, segments, *, changes=None):
    source = router.registry.get("gmt_g1")
    target = router.registry.get("opentrack_g1")
    evidence = {
        "source_asset_id": segments[0]["asset_id"],
        "target_asset_id": segments[1]["asset_id"],
        "source_tracker_id": source.name, "target_tracker_id": target.name,
        "source_asset_fingerprint": segments[0]["content_fingerprint"],
        "target_asset_fingerprint": segments[1]["content_fingerprint"],
        "source_checkpoint_sha256": source.checkpoint_sha256,
        "target_checkpoint_sha256": target.checkpoint_sha256,
        "source_secondary_checkpoint_sha256": source.secondary_checkpoint_sha256,
        "target_secondary_checkpoint_sha256": target.secondary_checkpoint_sha256,
        "source_profile_sha256": hashlib.sha256(Path(source.profile_path).read_bytes()).hexdigest(),
        "target_profile_sha256": hashlib.sha256(Path(target.profile_path).read_bytes()).hexdigest(),
        "quality_admitted": True, "switch_completed": True,
    }
    evidence.update(changes or {})
    path = tmp_path / "synthetic_edge.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    route = {
        key: value for key, value in evidence.items()
        if key in {"source_asset_id", "target_asset_id", "source_tracker_id", "target_tracker_id"}
    }
    route.update(
        pairwise_validation=str(path),
        pairwise_validation_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    router.routing_config["validated_handoff_routes"] = [route]
    return path


def runtime_context(segments, *, planned="opentrack_g1"):
    return {
        "category": "locomotion", "segment_type": "skill",
        "action_id": segments[1]["action_id"], "asset_id": segments[1]["asset_id"],
        "asset_reference_fingerprint": segments[1]["content_fingerprint"],
        "planned_tracker": planned, "low_dynamic": True,
        "source_asset_id": segments[0]["asset_id"],
        "source_asset_fingerprint": segments[0]["content_fingerprint"],
        "target_asset_id": segments[1]["asset_id"],
        "target_asset_fingerprint": segments[1]["content_fingerprint"],
    }


def test_autonomous_default_and_explicit_override_preserve_input():
    original = yaml.safe_load((ROOT / "configs/harness.yaml").read_text())
    before = copy.deepcopy(original)
    automatic = configure_tracker_selection(original, "auto")
    routing = automatic["tracker_routing"]
    # Paper default: Eq. (2) evidence assignment, one tracker per instruction.
    assert not routing["autonomous"] and routing["mode"] == "evidence_lexicographic"
    assert routing["assignment_evidence"]
    assert routing["max_switches_per_sequence"] == 0
    assert routing["execution_protocol"] == "one_shot" and routing["freeze_validation_db"]
    assert "single_tracker_id" not in routing and "forced_tracker_path" not in routing
    legacy = configure_tracker_selection(original, "risk_aware")
    assert legacy["tracker_routing"]["autonomous"]
    assert legacy["tracker_routing"]["mode"] == "sequence_risk_aware"
    assert legacy["handoff"]["enabled"]
    single = configure_tracker_selection(automatic, "sonic_g1")
    assert single["trackers"]["enabled_tracker_ids"] == ["sonic_g1"]
    assert single["tracker_routing"]["mode"] == "single"
    assert not single["tracker_routing"]["autonomous"]
    assert original == before


def test_autonomous_can_select_nondefault_common_controller(tmp_path):
    router, segments, _, _ = autonomous_router(tmp_path, trials=((1, 20), (1, 20)))
    plan = router.plan_sequence(segments)
    assert plan["planned_tracker_path"] == ["opentrack_g1", "opentrack_g1"]
    assert plan["planned_switch_count"] == 0


def test_missing_edge_keeps_common_controller(tmp_path):
    router, segments, _, _ = autonomous_router(tmp_path)
    plan = router.plan_sequence(segments)
    assert len(set(plan["planned_tracker_path"])) == 1
    assert plan["planned_switch_count"] == 0


def test_admitted_directed_edge_permits_best_switch(tmp_path):
    router, segments, _, _ = autonomous_router(tmp_path)
    admit_edge(tmp_path, router, segments)
    plan = router.plan_sequence(segments)
    assert plan["planned_tracker_path"] == ["gmt_g1", "opentrack_g1"]
    assert plan["planned_switch_count"] == 1
    assert not router._autonomous_edge_allowed("opentrack_g1", "gmt_g1", segments[1], segments[0])


@pytest.mark.parametrize("changes", [
    {"source_asset_fingerprint": "changed-source"},
    {"target_asset_fingerprint": "changed-target"},
    {"source_checkpoint_sha256": "old-source-policy"},
    {"target_checkpoint_sha256": "old-target-policy"},
    {"target_secondary_checkpoint_sha256": "old-encoder"},
    {"source_profile_sha256": "changed-source-profile"},
    {"target_profile_sha256": "changed-target-profile"},
    {"quality_admitted": False},
    {"switch_completed": False},
])
def test_stale_or_unqualified_edge_cannot_open_switch(tmp_path, changes):
    router, segments, _, _ = autonomous_router(tmp_path)
    admit_edge(tmp_path, router, segments, changes=changes)
    assert router.plan_sequence(segments)["planned_switch_count"] == 0


def test_tampered_edge_report_cannot_open_switch(tmp_path):
    router, segments, _, _ = autonomous_router(tmp_path)
    path = admit_edge(tmp_path, router, segments)
    path.write_text(path.read_text() + " ", encoding="utf-8")
    assert router.plan_sequence(segments)["planned_switch_count"] == 0


def test_admitted_edge_is_permission_and_does_not_force_poor_route(tmp_path):
    router, segments, _, _ = autonomous_router(tmp_path, trials=((20, 1), (20, 1)))
    admit_edge(tmp_path, router, segments)
    assert router.plan_sequence(segments)["planned_tracker_path"] == ["gmt_g1", "gmt_g1"]


def test_disjoint_candidates_without_edge_fail_before_execution(tmp_path):
    router, segments, source, target = autonomous_router(tmp_path)
    segments[0]["candidate_trackers"] = ["gmt_g1"]
    segments[1]["candidate_trackers"] = ["opentrack_g1"]
    with pytest.raises(RuntimeError, match="no feasible tracker path"):
        router.plan_sequence(segments)
    assert source.applied_actions == target.applied_actions == 0


def test_prior_filter_excludes_stale_checkpoint_and_archived_assets(tmp_path):
    source, target, _ = profiles()
    valid = record(source, 5, 5)
    valid["checkpoint_sha256"] = valid["checkpoint_sha256"].upper()
    stale = record(target, 100, 100)
    stale["checkpoint_sha256"] = "old-checkpoint"
    matrix = matrix_file(tmp_path / "priors.json", {
        "active": {"action_id": "walk", "trackers": {source.name: valid, target.name: stale}},
        "archived": {"action_id": "walk", "trackers": {target.name: record(target, 100, 100)}},
    })
    hashes = {p.name: p.checkpoint_sha256 for p in (source, target)}
    filtered = matrix.priors("locomotion", checkpoint_sha256s=hashes, active_asset_ids={"active"})
    assert filtered["global"][source.name]["runs"] == 5
    assert target.name not in filtered["category"] and target.name not in filtered["global"]
    unfiltered = matrix.priors("locomotion")
    assert unfiltered["global"][target.name]["runs"] == 200


def test_failed_exact_asset_is_excluded_despite_good_global_prior(tmp_path):
    source, target, _ = profiles()
    registry = TrackerRegistry([source, target])
    scores = registry.score_candidates(
        "locomotion",
        {source.name: record(source, 0, 20), target.name: record(target, 1, 1)},
        priors={"category": {source.name: record(source, 100, 100)}, "global": {}},
        config={"autonomous": True, **scoring_config()},
    )
    assert [row["tracker_id"] for row in scores] == [target.name]


def test_twist_checkpoint_hash_case_keeps_exact_evidence():
    twist = load_tracker_spec(str(ROOT / "configs/trackers/twist2_g1.yaml"))
    evidence = record(twist, 5, 5)
    evidence["checkpoint_sha256"] = evidence["checkpoint_sha256"].upper()
    scores = TrackerRegistry([twist]).score_candidates(
        "locomotion", {twist.name: evidence}, config={"autonomous": True, **scoring_config()},
    )
    assert scores[0]["source"] == "asset" and not scores[0]["stale_record"]
    assert scores[0]["trial_count"] == 5


def test_runtime_refuses_unadmitted_switch_without_tracking(tmp_path):
    router, segments, source, target = autonomous_router(tmp_path)
    router.initialize()
    result = router.track(reference(), tracker_context=runtime_context(segments))
    assert not result.success and result.failed_reason == "autonomous_handoff_not_admitted"
    assert source.applied_actions == target.applied_actions == 0
    assert "initialize" not in target.events


def test_unplanned_reference_cannot_implicitly_change_autonomous_controller(tmp_path):
    router, segments, source, target = autonomous_router(tmp_path)
    router.initialize()
    context = runtime_context(segments)
    context.pop("planned_tracker")
    result = router.track(reference(), tracker_context=context)
    assert result.success
    assert result.diagnostics["tracker_report"]["executed_tracker"] == "gmt_g1"
    assert source.applied_actions == 1 and target.applied_actions == 0
    assert "initialize" not in target.events


def test_admitted_edge_still_rejects_unsafe_live_boundary(tmp_path):
    router, segments, source, target = autonomous_router(tmp_path)
    admit_edge(tmp_path, router, segments)
    source.state = state(tilt=1.0)
    router.initialize()
    result = router.track(reference(), tracker_context=runtime_context(segments))
    assert not result.success and result.failed_reason == "handoff_gate_rejected"
    assert result.diagnostics["tracker_report"]["handoff_gate_result"] == "rejected"
    assert source.applied_actions == target.applied_actions == 0


def test_autonomous_failure_does_not_retry_or_mutate_evidence(tmp_path):
    router, segments, source, target = autonomous_router(tmp_path, target_success=False)
    before = router.matrix.path.read_bytes()
    router.active_tracker_id = "opentrack_g1"
    router.initialize()
    result = router.track(reference(), tracker_context=runtime_context(segments))
    assert not result.success and result.failed_reason == "fell"
    assert target.applied_actions == 1 and source.applied_actions == 0
    assert "initialize" not in source.events
    attempts = result.diagnostics["tracker_report"]["attempts"]
    assert [attempt["tracker_id"] for attempt in attempts] == ["opentrack_g1"]
    assert router.matrix.path.read_bytes() == before


def test_orchestrator_selects_first_tracker_before_initialization(tmp_path):
    router, segments, source, target = autonomous_router(tmp_path, trials=((1, 20),))
    clip = reference()
    fingerprint = reference_fingerprint(clip)
    matrix_data = json.loads(router.matrix.path.read_text())
    matrix_data["skills"]["asset0"]["skill_fingerprint"] = fingerprint
    router.matrix.path.write_text(json.dumps(matrix_data), encoding="utf-8")
    router.matrix.freeze()
    runtime = HarnessOrchestrator.__new__(HarnessOrchestrator)
    runtime.tracker_adapter = router
    runtime.config = {"tracker_routing": {
        "autonomous": True, "require_validated_handoff_routes": True,
    }}
    runtime.fixed_assets = {}
    runtime._contextual_fixed_asset = lambda *args, **kwargs: None
    runtime.skill_registry = SimpleNamespace(get=lambda action: SimpleNamespace(library_entry="asset0"))
    motion = SimpleNamespace(
        fps=clip.fps, root_pos=clip.root_pos, root_rot=clip.root_rot,
        dof_pos=clip.dof_pos, features={},
        role=SimpleNamespace(skill_type="locomotion", recovery_tag=None),
        tracking=SimpleNamespace(recommended_tracker=None),
    )
    runtime.skill_adapter = SimpleNamespace(library_root="unused", load_entry=lambda *a, **k: motion)
    runtime._tracker_context = lambda segment: {"category": "locomotion"}
    runtime._prepare_tracker_sequence_plan(
        SimpleNamespace(sequence=[SimpleNamespace(skill="walk0", status="ready")]), tmp_path,
    )
    assert runtime.tracker_sequence_plan["planned_tracker_path"] == ["opentrack_g1"]
    assert router.active_tracker_id == "opentrack_g1"
    assert source.events == target.events == []
    runtime._initialize_tracker()
    assert source.events == [] and target.events == ["initialize"]


def refresh_runtime(router, detail, asset_id):
    runtime = HarnessOrchestrator.__new__(HarnessOrchestrator)
    runtime.tracker_adapter = router
    runtime.config = {"tracker_routing": {"autonomous": True}}
    runtime.skill_adapter = SimpleNamespace(entry_for_skill=lambda action: asset_id)
    runtime._pending_tracker_plan_detail = detail
    runtime._pending_target_tracker = detail["planned_tracker"]
    runtime._active_tracker_plan_index = 1
    runtime._planned_skill_trackers = ["opentrack_g1", detail["planned_tracker"]]
    runtime._planned_skill_details = [None, detail]
    runtime.runtime_events = []
    runtime._record_runtime_event = lambda directory, event: runtime.runtime_events.append(event)
    return runtime


@pytest.mark.parametrize("change", ["asset_id", "fingerprint"])
def test_changed_actual_source_replans_under_live_controller(tmp_path, change):
    router, segments, source, target = autonomous_router(tmp_path, trials=((1, 20), (1, 20)))
    clip = reference()
    fingerprint = reference_fingerprint(clip)
    data = json.loads(router.matrix.path.read_text())
    data["skills"]["asset1"]["skill_fingerprint"] = fingerprint
    router.matrix.path.write_text(json.dumps(data), encoding="utf-8")
    router.matrix.freeze()
    segments[1]["content_fingerprint"] = fingerprint
    detail = router.plan_sequence(segments)["segments"][1]
    assert detail["category"] == "locomotion"
    detail["planned_tracker"] = "gmt_g1"
    detail["validated_handoff_route"] = {"old": "edge"}
    selected_asset = "asset0" if change == "asset_id" else "asset1"
    if change == "fingerprint":
        clip.root_pos[0, 0] += 0.5
    router.active_tracker_id = "opentrack_g1"
    runtime = refresh_runtime(router, detail, selected_asset)
    before = router.matrix.path.read_bytes()

    runtime._refresh_autonomous_asset_route("walk1", clip, tmp_path)

    revised = runtime._pending_tracker_plan_detail
    assert revised["asset_id"] == selected_asset
    assert revised["content_fingerprint"] == reference_fingerprint(clip)
    assert revised["planned_tracker"] == "opentrack_g1"
    assert revised["candidate_trackers"] == ["opentrack_g1"]
    assert "validated_handoff_route" not in revised
    assert revised["asset_changed_since_initial_plan"] == {
        "previous_asset_id": "asset1", "previous_fingerprint": fingerprint,
    }
    assert runtime._pending_target_tracker == "opentrack_g1"
    assert runtime._planned_skill_trackers[1] == "opentrack_g1"
    assert runtime._planned_skill_details[1] is revised
    assert runtime.runtime_events == [{
        "event_type": "autonomous_asset_route_replanned", "action_id": "walk1",
        "asset_id": selected_asset, "planned_tracker": "opentrack_g1",
        "previous_asset_id": "asset1",
    }]
    assert source.events == target.events == []
    assert router.matrix.path.read_bytes() == before


def test_unchanged_actual_source_preserves_plan_without_rescoring(tmp_path, monkeypatch):
    router, segments, _, _ = autonomous_router(tmp_path)
    clip = reference()
    segments[1]["content_fingerprint"] = reference_fingerprint(clip)
    detail = router.plan_sequence(segments)["segments"][1]
    runtime = refresh_runtime(router, detail, "asset1")

    def unexpected_replan(*args, **kwargs):
        pytest.fail("unchanged source must retain its existing route")

    monkeypatch.setattr(router, "plan_sequence", unexpected_replan)
    runtime._refresh_autonomous_asset_route("walk1", clip, tmp_path)
    assert runtime._pending_tracker_plan_detail is detail
    assert runtime._planned_skill_details[1] is detail
    assert runtime._pending_target_tracker == detail["planned_tracker"]
    assert runtime.runtime_events == []


@pytest.mark.parametrize("outcome", ["success", "fall", "initialization_error"])
def test_source_asset_and_executed_reference_fingerprints_are_separate(tmp_path, monkeypatch, outcome):
    router, segments, _, target = autonomous_router(tmp_path, target_success=outcome != "fall")
    full_reference = reference(5)
    full_fingerprint = reference_fingerprint(full_reference)
    executed_reference = full_reference.slice(1, 4)
    executed_reference.root_pos[:, 0] += 3.0
    executed_fingerprint = reference_fingerprint(executed_reference)
    assert full_fingerprint != executed_fingerprint
    segments[1]["content_fingerprint"] = full_fingerprint
    data = json.loads(router.matrix.path.read_text())
    data["skills"]["asset1"]["skill_fingerprint"] = full_fingerprint
    router.matrix.path.write_text(json.dumps(data), encoding="utf-8")
    router.matrix.freeze()
    router.active_tracker_id = "opentrack_g1"
    seen_fingerprints = []
    original_records = router.matrix.records

    def records(asset_id, fingerprint):
        seen_fingerprints.append((asset_id, fingerprint))
        return original_records(asset_id, fingerprint)

    monkeypatch.setattr(router.matrix, "records", records)
    if outcome == "initialization_error":
        def initialization_error():
            raise RuntimeError("synthetic initialization failure")
        monkeypatch.setattr(target, "initialize", initialization_error)

    result = router.track(executed_reference, tracker_context=runtime_context(segments))

    assert result.success is (outcome == "success")
    assert seen_fingerprints == [("asset1", full_fingerprint)]
    report = result.diagnostics["tracker_report"]
    assert report["asset_reference_fingerprint"] == full_fingerprint
    assert report["executed_reference_fingerprint"] == executed_fingerprint
    assert report["content_fingerprint"] == full_fingerprint
    assert target.applied_actions == (0 if outcome == "initialization_error" else 1)
