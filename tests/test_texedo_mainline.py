"""TEXEDO's request route uses a text-motion profile and G1 qpos adapter."""
from pathlib import Path

from source_adapter.diffusion.diffusion_motion import DiffusionMotionAdapter, DiffusionSourceConfig
from source_adapter.generation import GenerationRequest, GeneratorRegistry
from source_adapter.generation.candidate_generator import CandidateGenerator
from source_adapter.generation.missing_skill import GenerationConstraints, TaskContext
from source_adapter.generation.source_selector import MotionSource, RuleBasedSourceSelector


ROOT = Path(__file__).resolve().parents[1]


def test_texedo_text_motion_candidate_route(tmp_path):
    request = GenerationRequest(
        intent="a person waves with the right hand",
        canonical_skill="wave_right_hand",
        params={},
        task_context=TaskContext(),
        constraints=GenerationConstraints(),
        action_category="upper_body_gesture",
        motion_semantics="wave_right_hand",
        semantic_category="upper_body_gesture",
        input_conditions={},
        complete_event=True,
        seed=42,
    )
    registry = GeneratorRegistry.from_yaml(repo_root=ROOT, require_verified=False)
    decision = RuleBasedSourceSelector(generator_registry=registry).select(request)
    assert decision.source_type == MotionSource.TEXT_MOTION
    assert decision.metadata["generator_kind"] == "text_motion"

    config = DiffusionSourceConfig.from_yaml(decision.metadata["source_config"])
    assert config.raw["source_type"] == "text_motion_generated"
    assert config.raw_output_format == "robot_qpos_npz"
    assert config.raw["generation"]["architecture"] == "autoregressive_motion_tokens"
    dry = DiffusionMotionAdapter(config).generate(
        overrides={"prompt": request.intent, "seed": request.seed, "output_dir": str(tmp_path / "raw")}
    )
    assert dry["status"] == "dry_run"
    assert request.intent in dry["entrypoint"]
    assert "scripts/generation/generate_texedo_motion.py" in dry["entrypoint"]
    candidate = CandidateGenerator(candidate_root=tmp_path / "candidates", reuse_verified_motion=False).generate(
        request, decision, execute=False
    )
    assert candidate.status == "dry_run"
