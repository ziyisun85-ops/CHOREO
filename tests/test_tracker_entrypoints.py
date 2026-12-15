import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

from demo import demo
from execution_runtime import plan_compiler
from execution_runtime.tracker import registry as tracker_registry
from scripts import plan_choreo_task, run_harness_sequence


ROOT = Path(__file__).resolve().parents[1]


def unexpected(*args, **kwargs):
    raise AssertionError("catalog inspection must not plan, initialize, or execute")


@pytest.mark.parametrize("entry", [run_harness_sequence, plan_choreo_task])
@pytest.mark.parametrize("tracker", [None, "auto"])
def test_catalog_cli_exits_before_task_or_llm_actions(monkeypatch, capsys, entry, tracker):
    args = [entry.__name__, "--list-trackers"]
    if tracker:
        args.extend(["--tracker", tracker])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(entry, "parse_task_sequence", unexpected)
    if entry is plan_choreo_task:
        monkeypatch.setattr(entry, "_run_structured_planner", unexpected)
    else:
        monkeypatch.setattr(entry, "GMTTrackingRunner", unexpected)
    entry.main()
    payload = json.loads(capsys.readouterr().out)
    profiles = {row["tracker_id"]: row for row in payload["trackers"]}
    assert {"sonic_g1", "twist2_g1", "opentrack_g1", "mimiclite_g1"} <= profiles.keys()
    assert profiles["hact_g1"]["status"] == "supported"
    assert profiles["hact_g1"]["selectable"]
    assert profiles["holomotion_g1"]["selectable"]
    assert profiles["protomotions_gtp_g1"]["configured"]
    assert profiles["humanoid_gpt_g1"]["configured"]
    if tracker == "auto":
        # paper Eq. (2): per-instruction evidence assignment is the default automatic mode
        assert payload["selection_mode"] == "evidence_lexicographic"
        assert not any(row["selected"] for row in profiles.values())


@pytest.mark.parametrize("entry", [run_harness_sequence, plan_choreo_task])
def test_resource_check_failure_returns_nonzero_without_execution(monkeypatch, capsys, entry):
    monkeypatch.setattr(sys, "argv", [entry.__name__, "--tracker", "sonic_g1", "--check-trackers"])
    monkeypatch.setattr(entry, "parse_task_sequence", unexpected)
    monkeypatch.setattr(entry, "tracker_catalog", lambda *args, **kwargs: {
        "resources_ready": False,
        "trackers": [{
            "tracker_id": "sonic_g1",
            "configured": True,
            "resource_preflight": {"available": False, "missing": ["checkpoint"]},
        }]
    })
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out)["trackers"][0]["resource_preflight"]["missing"]


@pytest.mark.parametrize("entry", [run_harness_sequence, plan_choreo_task])
def test_automatic_resource_check_accepts_available_subset_without_execution(monkeypatch, capsys, entry):
    monkeypatch.setattr(sys, "argv", [entry.__name__, "--tracker", "auto", "--check-trackers"])
    monkeypatch.setattr(entry, "parse_task_sequence", unexpected)
    if entry is plan_choreo_task:
        monkeypatch.setattr(entry, "_run_structured_planner", unexpected)
    else:
        monkeypatch.setattr(entry, "GMTTrackingRunner", unexpected)
    monkeypatch.setattr(entry, "tracker_catalog", lambda *args, **kwargs: {
        "selection_mode": "automatic", "resources_ready": True,
        "trackers": [
            {"tracker_id": "gmt_g1", "configured": True, "selectable": False,
             "resource_preflight": {"available": False, "missing": ["checkpoint"]}},
            {"tracker_id": "sonic_g1", "configured": True, "selectable": True,
             "resource_preflight": {"available": True, "missing": []}},
        ],
    })
    entry.main()
    assert json.loads(capsys.readouterr().out)["resources_ready"]


@pytest.mark.parametrize("entry", [run_harness_sequence, plan_choreo_task])
@pytest.mark.parametrize("tracker_id", ["from_w1_g1", "gmt_g1"])
def test_unsupported_selection_fails_before_task_or_llm_actions(monkeypatch, entry, tracker_id):
    monkeypatch.setattr(sys, "argv", [entry.__name__, "--tracker", tracker_id])
    monkeypatch.setattr(entry, "parse_task_sequence", unexpected)
    if entry is plan_choreo_task:
        monkeypatch.setattr(entry, "_run_structured_planner", unexpected)
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("tracker_id", ["sonic_g1", "twist2_g1", "opentrack_g1", "mimiclite_g1", "hact_g1", "holomotion_g1", "protomotions_gtp_g1", "humanoid_gpt_g1"])
def test_task_bundle_persists_tracker_in_the_replay_configuration(tmp_path, monkeypatch, tracker_id):
    base_config = tmp_path / "base.yaml"
    base = yaml.safe_load((ROOT / "configs/harness.yaml").read_text(encoding="utf-8"))
    base["runtime"]["stop_on_failure"] = False
    base_config.write_text(yaml.safe_dump(base), encoding="utf-8")
    before = base_config.read_bytes()
    plan = plan_compiler.StructuredTaskPlan("test", "test", "test", [], {}, [])
    monkeypatch.setattr(plan_compiler, "_compile_sequence_and_transitions", lambda *args: ([], [], {}, []))
    bundle = plan_compiler.write_task_plan_bundle(
        plan,
        output_dir=tmp_path / "bundle",
        repo_root=ROOT,
        base_config=base_config,
        tracker_id=tracker_id,
    )
    saved = yaml.safe_load(bundle.harness_yaml.read_text(encoding="utf-8"))
    assert saved["trackers"]["default_tracker_id"] == tracker_id
    assert saved["tracker_routing"]["single_tracker_id"] == tracker_id
    assert saved["tracker_routing"]["mode"] == "single"
    assert saved["tracker_routing"]["execution_protocol"] == "one_shot"
    assert saved["runtime"]["stop_on_failure"] is False
    assert base_config.read_bytes() == before
    command_config = Path(bundle.command[bundle.command.index("--config") + 1])
    assert command_config == bundle.harness_yaml


def test_task_bundle_persists_autonomous_routing_without_mutating_base(tmp_path, monkeypatch):
    base_config = tmp_path / "base.yaml"
    base = yaml.safe_load((ROOT / "configs/harness.yaml").read_text(encoding="utf-8"))
    base["tracker_routing"] = {"mode": "single", "single_tracker_id": "sonic_g1"}
    base_config.write_text(yaml.safe_dump(base), encoding="utf-8")
    before = base_config.read_bytes()
    plan = plan_compiler.StructuredTaskPlan("test", "test", "test", [], {}, [])
    monkeypatch.setattr(plan_compiler, "_compile_sequence_and_transitions", lambda *args: ([], [], {}, []))
    bundle = plan_compiler.write_task_plan_bundle(
        plan, output_dir=tmp_path / "bundle", repo_root=ROOT,
        base_config=base_config, tracker_id="auto",
    )
    saved = yaml.safe_load(bundle.harness_yaml.read_text(encoding="utf-8"))
    assert saved["tracker_routing"]["enabled"]
    assert not saved["tracker_routing"]["autonomous"]
    assert saved["tracker_routing"]["mode"] == "evidence_lexicographic"
    assert saved["tracker_routing"]["max_switches_per_sequence"] == 0
    assert saved["tracker_routing"]["execution_protocol"] == "one_shot"
    assert saved["tracker_routing"]["freeze_validation_db"]
    assert "single_tracker_id" not in saved["tracker_routing"]
    assert base_config.read_bytes() == before


@pytest.mark.parametrize("tracker", ["sonic_g1", "mimiclite_g1", "auto"])
def test_planner_accepts_tracker_and_base_config_before_live_planning(tmp_path, monkeypatch, tracker):
    config = tmp_path / "custom.yaml"
    config.write_bytes((ROOT / "configs/harness.yaml").read_bytes())
    captured = []
    monkeypatch.setattr(plan_choreo_task, "_run_structured_planner", captured.append)
    monkeypatch.setattr(sys, "argv", [
        "plan_choreo_task", "--config", str(config), "--tracker", tracker,
        "--text", "stand", "--llm-live", "--dry-run",
    ])
    plan_choreo_task.main()
    assert captured[0].config == str(config)
    assert captured[0].tracker == tracker


def test_candidate_bundle_fails_before_compilation_or_output_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(plan_compiler, "_compile_sequence_and_transitions", unexpected)
    output_dir = tmp_path / "bundle"
    plan = plan_compiler.StructuredTaskPlan("test", "test", "test", [], {}, [])
    with pytest.raises(ValueError):
        plan_compiler.write_task_plan_bundle(
            plan, output_dir=output_dir, repo_root=ROOT, tracker_id="from_w1_g1"
        )
    assert not output_dir.exists()


@pytest.mark.parametrize("tracker", ["sonic_g1", "mimiclite_g1", "auto"])
def test_external_cli_does_not_construct_gmt_or_require_its_config(monkeypatch, tracker):
    base = yaml.safe_load((ROOT / "configs/harness.yaml").read_text(encoding="utf-8"))
    del base["gmt"]
    monkeypatch.setattr(run_harness_sequence, "load_harness_config", lambda path: base)
    monkeypatch.setattr(sys, "argv", ["run_harness_sequence", "--tracker", tracker])
    monkeypatch.setattr(run_harness_sequence, "GMTTrackingRunner", unexpected)
    monkeypatch.setattr(run_harness_sequence, "parse_task_sequence", lambda path: object())
    monkeypatch.setattr(run_harness_sequence.SkillRegistry, "from_yaml", lambda path: SimpleNamespace(validate=lambda plan: None))
    monkeypatch.setattr(run_harness_sequence.TransitionRegistry, "from_yaml", lambda path: object())
    monkeypatch.setattr(run_harness_sequence, "SkillResolver", lambda **kwargs: SimpleNamespace(ensure_available=lambda **kwargs: None))
    instances = []

    class Orchestrator:
        def __init__(self, **kwargs):
            assert kwargs["runner"] is None
            self.closed = False
            instances.append(self)

        def execute(self, plan):
            return [SimpleNamespace(segment_id="test", success=True, failed_reason=None)]

        def close(self):
            self.closed = True

    monkeypatch.setattr(run_harness_sequence, "HarnessOrchestrator", Orchestrator)
    run_harness_sequence.main()
    assert instances[0].closed


@pytest.mark.parametrize("tracker", ["sonic_g1", "mimiclite_g1", "auto"])
def test_demo_config_merges_tracker_overlay_and_cli_selection(tmp_path, tracker):
    config = tmp_path / "demo.yaml"
    config.write_text(yaml.safe_dump({
        "harness_config": str(ROOT / "configs/harness.yaml"),
        "trackers": {"default_tracker_id": "twist2_g1"},
        "tracker_routing": {"freeze_validation_db": True},
        "handoff": {"prewarm_steps": 7},
    }), encoding="utf-8")
    args = demo._parser().parse_args(["--config", str(config), "--tracker", tracker])
    _, harness = demo._config(args)
    if tracker == "auto":
        assert harness["tracker_routing"]["mode"] == "evidence_lexicographic"
        assert not harness["tracker_routing"]["autonomous"]
    else:
        assert harness["trackers"]["default_tracker_id"] == tracker
        assert harness["tracker_routing"]["mode"] == "single"
    assert harness["tracker_routing"]["freeze_validation_db"] is True
    assert harness["handoff"]["prewarm_steps"] == 7


@pytest.mark.parametrize("tracker", [None, "auto"])
def test_demo_catalog_does_not_load_task_inputs(monkeypatch, capsys, tracker):
    monkeypatch.setattr(demo, "_defaults", unexpected)
    monkeypatch.setattr(demo, "_language_plan", unexpected)
    monkeypatch.setattr(demo, "_preflight", unexpected)
    args = ["--list-trackers"] + (["--tracker", tracker] if tracker else [])
    assert demo.run(demo._parser().parse_args(args)) == 0
    assert any(row["tracker_id"] == "sonic_g1" for row in json.loads(capsys.readouterr().out)["trackers"])


@pytest.mark.parametrize("ready", [False, True])
def test_demo_automatic_check_returns_catalog_readiness_without_task_actions(monkeypatch, capsys, ready):
    monkeypatch.setattr(demo, "_defaults", unexpected)
    monkeypatch.setattr(demo, "_preflight", unexpected)
    monkeypatch.setattr(tracker_registry, "tracker_catalog", lambda *args, **kwargs: {
        "selection_mode": "automatic", "resources_ready": ready, "trackers": [],
    })
    args = demo._parser().parse_args(["--tracker", "auto", "--check-trackers"])
    assert demo.run(args) == int(not ready)
    assert json.loads(capsys.readouterr().out)["resources_ready"] == ready


@pytest.mark.parametrize("automatic", [False, True])
def test_demo_external_preflight_uses_available_resources_without_gmt(tmp_path, monkeypatch, automatic):
    model_path = tmp_path / "sonic.xml"
    model_path.write_text("not loaded by this software test", encoding="utf-8")
    profile = SimpleNamespace(
        name="sonic_g1", adapter_type="sonic", robot_model=str(model_path),
        checkpoint="sonic.onnx", checkpoint_sha256="fixed", enabled=True, status="supported",
    )
    unavailable = SimpleNamespace(name="gmt_g1", adapter_type="gmt", enabled=True, status="supported")
    candidate = SimpleNamespace(name="hact_g1", adapter_type="hact", enabled=True, status="candidate")
    registry = SimpleNamespace(
        default_tracker_id="gmt_g1" if automatic else "sonic_g1",
        get=lambda name: unavailable if name == "gmt_g1" else profile,
        enabled_trackers=lambda: [unavailable, candidate, profile],
    )
    monkeypatch.setattr(tracker_registry.TrackerRegistry, "from_config", lambda *args, **kwargs: registry)
    checked = []

    def preflight(self, tracker_id):
        checked.append(tracker_id)
        if tracker_id == "gmt_g1":
            return {"available": False, "missing": ["checkpoint"]}
        return {"available": True, "missing": []}

    monkeypatch.setattr(tracker_registry.TrackerFactory, "preflight", preflight)
    loaded = []

    def load_model(path):
        loaded.append(path)
        return SimpleNamespace(nq=50, nv=49, nu=43)

    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(
        __version__="test", MjModel=SimpleNamespace(from_xml_path=load_model)
    ))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="test"))
    harness = {
        "skill": {"library_root": str(tmp_path)},
        "tracker_routing": {
            "mode": "sequence_risk_aware" if automatic else "single",
            "enabled": True, "autonomous": automatic,
        },
    }
    _, resolved, environment = demo._preflight(
        harness, tmp_path / "unused-skills.yaml", None, SimpleNamespace(sequence=[]), record=False
    )
    assert checked == (["gmt_g1", "sonic_g1"] if automatic else ["sonic_g1"])
    assert loaded == [str(model_path)]
    assert resolved == []
    assert environment["trackers"][0]["tracker_id"] == "sonic_g1"
    assert environment["preflight_model_tracker_id"] == "sonic_g1"
