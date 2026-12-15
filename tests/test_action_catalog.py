"""One mainline catalog reaches planning, registration, inventory and Runtime."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import yaml

from task_plan.agent import TaskPlanAgent
from task_plan.planner import RealLLMPlanner
from task_plan.planner_interface import LLMSkillStep, LLMTaskPlan, PlannerError
from task_plan.skill_registry import SkillRegistry
from task_plan.skill_retriever import SkillRetriever
from execution_runtime.skill_resolver import SkillResolver
from source_adapter.validation_gate.approval_record import ApprovalRecord
from source_adapter.validation_gate.registry_writer import ApprovedSkillRegistrar


ROOT = Path(__file__).resolve().parents[1]


def source(asset, single="passed", stand="passed"):
    return {"source_type": "skill", "asset_id": asset, "priority": 100,
            "validation": {"single_skill": {"status": single},
                           "stand_transition": {"status": stand}}}


def write_registry(tmp_path, skills, version=3):
    path = tmp_path / "skills.yaml"
    path.write_text(yaml.safe_dump({"version": version, "skills": skills}))
    return path


def task(asset, **kwargs):
    return {"role": {"purpose": "task"}, "sources": [source(asset)], **kwargs}


def test_validation_and_purpose_define_one_catalog(tmp_path):
    skills = {
        "ready": task("a"),
        "pending": task("b", sources=[source("b", stand="warning")]),
        "split_evidence": task("c", sources=[source("c", stand="pending"), source("d", single="failed")]),
        "helper": task("e", role={"purpose": "internal"}),
        "empty": task("f", sources=[]),
    }
    path = write_registry(tmp_path, skills)
    registry = SkillRegistry.from_yaml(path)
    assert set(registry.mainline_actions()) == {"ready"}
    assert registry.planner_actions() == registry.mainline_actions()
    assert set(SkillRetriever(path).entries) == {"ready"}
    catalog = registry.catalog()
    assert (catalog["mainline_action_count"], catalog["internal_action_count"], catalog["pending_action_count"]) == (1, 1, 3)
    assert len(catalog["actions"]) == catalog["mainline_action_count"]
    assert "stand_transition" in catalog["pending_actions"]["pending"]["reason"]
    skills["pending"]["sources"][0]["validation"]["stand_transition"]["status"] = "passed"
    assert "pending" in SkillRegistry.from_yaml(write_registry(tmp_path, skills)).mainline_actions()


def test_version_three_rejects_independent_visibility_and_invalid_defaults(tmp_path):
    path = write_registry(tmp_path, {"a": task("a", role={"planner_visible": False})})
    with pytest.raises(ValueError, match="planner_visible"):
        SkillRegistry.from_yaml(path)
    path = write_registry(tmp_path, {"a": task("a", execution={"default_asset_id": "absent"})})
    with pytest.raises(ValueError, match="registered source"):
        SkillRegistry.from_yaml(path)


def test_legacy_snapshot_retains_visibility(tmp_path):
    path = write_registry(tmp_path, {
        "hidden": task("a", role={"planner_visible": False}),
        "visible": task("b", role={"planner_visible": True}),
    }, version=2)
    assert set(SkillRegistry.from_yaml(path).mainline_actions()) == {"visible"}


def test_llm_prompt_and_agent_use_complete_same_registry(tmp_path):
    skills = {f"action_{i}": task(f"asset_{i}") for i in range(145)}
    skills["helper"] = task("helper", role={"purpose": "internal"})
    registry = SkillRegistry.from_yaml(write_registry(tmp_path, skills))
    planner = RealLLMPlanner(api_key="unused", repo_root=tmp_path)
    agent = TaskPlanAgent(planner, registry, generate_missing=False)
    lines = planner._skill_catalog_text().splitlines()
    assert len(lines) == 145
    assert "- action_144" in lines and "- helper" not in lines
    planner.plan_structured = lambda text: LLMTaskPlan(
        task_text=text, planner_type="real_llm",
        skills=[LLMSkillStep(intent="last action", canonical_skill="action_144", params={}, constraints={}, fallback={})],
    )
    assert agent.plan("last action").sequence[0].status == "ready"
    smaller = SkillRegistry({"action_144": registry.get("action_144")})
    planner.set_skill_registry(smaller)
    assert planner._skill_catalog_text() == "- action_144"


def test_missing_catalog_is_reported_instead_of_inventing_walk(tmp_path):
    planner = RealLLMPlanner(api_key="unused", repo_root=tmp_path)
    with pytest.raises(PlannerError, match="action_catalog_unavailable"):
        planner._skill_catalog_text()


def test_registration_uses_checks_and_updates_existing_source(tmp_path):
    path = write_registry(tmp_path, {})
    registrar = ApprovedSkillRegistrar(tmp_path / "assets", path, path)
    record = ApprovalRecord("new", str(tmp_path), {"single_skill_rollout": "pass", "stand_skill_stand": "warning"}, True, details={"asset_id": "asset"})
    registrar._append_skill(path, record, stand_visible=True)
    assert not SkillRegistry.from_yaml(path).get("new").planner_eligible
    record.checks["stand_skill_stand"] = "pass"
    registrar._append_skill(path, record, stand_visible=False)
    registered = SkillRegistry.from_yaml(path).get("new")
    assert registered.planner_eligible and len(registered.sources) == 1
    registrar.mark_invalid("asset", "test revocation")
    assert not SkillRegistry.from_yaml(path).get("new").planner_eligible


def test_generated_pending_action_cannot_bypass_catalog(tmp_path):
    path = write_registry(tmp_path, {"new": task("asset", sources=[source("asset", stand="pending")])})
    planner = SimpleNamespace(plan_structured=lambda text: LLMTaskPlan(
        task_text=text, planner_type="real_llm",
        skills=[LLMSkillStep(intent="new", canonical_skill="new", params={}, constraints={}, fallback={})],
    ))
    agent = TaskPlanAgent(planner, SkillRegistry.from_yaml(path), skills_config=path,
                          missing_skill_generator=lambda *a, **kw: SimpleNamespace(status="inserted", library_entry="asset"))
    result = agent.plan("new").sequence[0]
    assert result.status == "failed_generation"
    assert "pending catalog validation" in result.failure_reason
    assert not agent.skill_registry.get("new").planner_eligible


def test_generator_registration_carries_actual_stand_evidence(tmp_path, monkeypatch):
    import source_adapter.skill
    from source_adapter.generation.dynamic_generator import DynamicSkillGenerator

    path = write_registry(tmp_path, {})
    writer = ApprovedSkillRegistrar(tmp_path / "assets", path, path)

    def register(record, **kwargs):
        writer._append_skill(path, record, stand_visible=True)
        record.planner_config_updated = SkillRegistry.from_yaml(path).get(record.skill_id).planner_eligible

    generator = object.__new__(DynamicSkillGenerator)
    generator.registrar = SimpleNamespace(register=register, approved_root=tmp_path / "assets")
    generator.planner_visible = True
    monkeypatch.setattr(source_adapter.skill, "load_skill", lambda *a: SimpleNamespace(asset_id="a", action_id="new", name="new"))
    request = SimpleNamespace(canonical_skill="new")
    audit = {"passed": True, "admitted": True}
    assert not generator._register(str(tmp_path), "a", request, audit)[2]["planner_eligible"]
    assert generator._register(str(tmp_path), "a", request, {**audit, "stand_transition_ok": True})[2]["planner_eligible"]


def test_runtime_uses_action_default_and_keeps_explicit_override(tmp_path, monkeypatch):
    from execution_runtime import skill_resolver

    path = write_registry(tmp_path, {"move": task("a", sources=[source("a"), source("z")], execution={"default_asset_id": "z"})})
    registry = SkillRegistry.from_yaml(path)
    for asset in ("a", "z"):
        (tmp_path / asset).mkdir()
        (tmp_path / asset / "metadata.yaml").write_text("quality: {}\n")
    monkeypatch.setattr(skill_resolver, "load_skill", lambda root, asset: SimpleNamespace(asset_id=asset, action_id="move"))
    resolver = SkillResolver(tmp_path)
    assert registry.get("move").asset_id == "z"
    assert registry.get("move").source_candidates()[0]["asset_id"] == "z"
    assert resolver.resolve_skill(registry, "move").asset_id == "z"
    assert resolver.resolve_skill(registry, "move", strategy="fixed", fixed_asset_id="a").asset_id == "a"
    assert resolver.resolve_skill(registry, "move", strategy="fixed", fixed_asset_id="missing").status == "missing"


def test_current_catalog_and_historical_asset_choices_are_consistent():
    registry = SkillRegistry.from_yaml(ROOT / "configs/skills.yaml")
    mainline = registry.mainline_actions()
    assert set(mainline) == set(SkillRetriever(ROOT / "configs/skills.yaml").entries)
    catalog = registry.catalog()
    assert catalog["mainline_action_count"] == len(mainline)
    assert {name for name, row in catalog["actions"].items() if row["status"] == "mainline"} == set(mainline)
    pins = json.loads((ROOT / "configs/production_assets.json").read_text())
    # The historical fixture stays archived; the current action uses the real wave.
    assert pins["diffusion_wave_right_hand"] == "sm_ed99b7c46f84"
    pins["diffusion_wave_right_hand"] = "sm_ed99b7c46f84"
    assert registry.get("diffusion_wave_right_hand").alias_of == "wave_right_hand"
    assert all(registry.get(name).default_asset_id == asset for name, asset in pins.items())
    assert "manifest_path" not in yaml.safe_load((ROOT / "configs/harness.yaml").read_text())["asset_selection"]
    assert "stable_stand_bridge" not in mainline
    assert "falcon_g1_backward" in mainline
    assert "nanog1_walk_forward_vx05" not in mainline
