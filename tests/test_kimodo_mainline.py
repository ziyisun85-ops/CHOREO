"""Kimodo mainline wiring checks; no checkpoint or generated motion required."""

from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from source_adapter.diffusion.diffusion_motion import DiffusionMotionAdapter, DiffusionSourceConfig
from source_adapter.generation import GenerationRequest, GeneratorRegistry
from source_adapter.generation.candidate_generator import CandidateGenerator
from source_adapter.generation.missing_skill import GenerationConstraints, TaskContext
from source_adapter.generation.source_selector import MotionSource, RuleBasedSourceSelector
from scripts.diffusion.generate_kimodo_motion import MODEL_HASHES, MODEL_REVISION, UPSTREAM_REVISION


ROOT = Path(__file__).resolve().parents[1]


def test_kimodo_source_and_joint_order():
    config = DiffusionSourceConfig.from_yaml("configs/sources/diffusion_kimodo_g1.yaml")
    assert config.raw_output_format == "robot_qpos_npz"
    assert config.joint_order == "gmt_g1_23"
    assert config.generate_entrypoint[0].endswith("/venv/bin/python")
    assert config.raw["generation"]["clear_pythonpath"] is True
    assert config.repo_dir == str(ROOT / "external/motion_sources/diffusion_models/kimodo/repo")
    assert config.raw["model"]["source_revision"] == UPSTREAM_REVISION
    assert config.raw["model"]["checkpoint_revision"] == MODEL_REVISION
    assert config.raw["model"]["checkpoint_sha256"] == MODEL_HASHES["model.safetensors"]

    upstream_xml = Path(config.repo_dir) / "kimodo/assets/skeletons/g1skel34/xml/g1.xml"
    if upstream_xml.exists():
        names = [joint.get("name") for joint in ET.parse(upstream_xml).getroot().find("worldbody").findall(".//joint")]
        from source_adapter.qpos.lafan1_csv_clip import LAFAN1_G1_JOINT_ORDER_29

        assert names == LAFAN1_G1_JOINT_ORDER_29


def test_kimodo_profile_keeps_its_config_and_blocks_without_checkpoint(tmp_path):
    profiles = GeneratorRegistry.from_yaml(repo_root=ROOT, require_verified=False)
    request = GenerationRequest(
        intent="wave both arms",
        canonical_skill="generated_wave_both_arms",
        params={},
        task_context=TaskContext(),
        constraints=GenerationConstraints(),
        action_category="expressive_dance",
        motion_semantics="wave",
        semantic_category="expressive_dance",
        requested_duration_s=3,
        seed=7,
    )
    selector = RuleBasedSourceSelector(generator_registry=profiles)
    decision = selector.select(request)
    assert decision.source_type == MotionSource.DIFFUSION_FULL_BODY
    assert decision.metadata["generator_id"] == "kimodo_g1_seed"
    assert decision.metadata["source_config"] == "configs/sources/diffusion_kimodo_g1.yaml"

    adapter = DiffusionMotionAdapter(DiffusionSourceConfig.from_yaml(decision.metadata["source_config"]))
    raw_dir = tmp_path / "raw"
    dry = adapter.generate(execute=False, overrides={"prompt": request.intent, "seed": 7, "duration": 3, "output_dir": str(raw_dir)})
    assert dry["status"] == "dry_run"
    assert "--text" in dry["entrypoint"] and request.intent in dry["entrypoint"]
    if not Path(adapter.config.checkpoint_path).exists():
        blocked = adapter.generate(execute=True, overrides={"prompt": request.intent, "seed": 7, "duration": 3, "output_dir": str(raw_dir)})
        assert blocked["status"] == "blocked"
        assert not raw_dir.exists()

    event_request = GenerationRequest(
        intent="wave both arms once",
        canonical_skill="generated_wave_event",
        params={},
        task_context=TaskContext(),
        constraints=GenerationConstraints(),
        action_category="expressive_dance",
        motion_semantics="wave",
        semantic_category="expressive_dance",
        complete_event=True,
        seed=8,
    )
    event_decision = selector.select(event_request)
    result = CandidateGenerator(candidate_root=tmp_path / "candidates", reuse_verified_motion=False).generate(
        event_request, event_decision, execute=False
    )
    assert result.status == "dry_run"
    assert result.metadata["generation_status"]["entrypoint"][5] == "5.0"


def test_kimodo_runner_rejects_invalid_duration_before_loading(tmp_path):
    output = tmp_path / "motion.npz"
    command = [sys.executable, str(ROOT / "scripts/diffusion/generate_kimodo_motion.py"), "--text", "wave", "--duration", "-1", "--seed", "7", "--out", str(output)]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode != 0
    assert "--duration must be positive and finite" in completed.stderr
    assert not output.exists()
