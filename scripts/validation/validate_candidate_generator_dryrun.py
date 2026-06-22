"""Validate candidate generator dry-run/backpressure behavior."""
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from middle_architecture.motion_generation.candidate_generator import CandidateGenerator
from middle_architecture.motion_generation.missing_skill import (
    GenerationConstraints,
    MissingSkillRequest,
    TaskContext,
)
from middle_architecture.motion_generation.source_selector import MotionSource, SourceDecision


def _decision(source):
    return SourceDecision(
        source_type=source,
        confidence=0.5,
        risk_level="medium",
        reason="validation fixture",
        required_pipeline=["dry_run"],
        fallback_source=MotionSource.MANUAL_RETARGET,
    )


def _request():
    return MissingSkillRequest(
        intent="wave right hand",
        canonical_skill="wave_right_hand",
        params={},
        task_context=TaskContext(),
        constraints=GenerationConstraints(),
        library_matches=[],
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        gen = CandidateGenerator(candidate_root=Path(tmp) / "pending")
        upper = gen.generate(_request(), _decision(MotionSource.DIFFUSION_UPPER_BODY), execute=False)
        assert upper.status in {"dry_run", "blocked"}
        assert upper.candidate_path is not None
        assert "skillmotion_library" not in str(upper.candidate_path)

        future_rl = gen.generate(_request(), _decision(MotionSource.FUTURE_RL), execute=False)
        assert future_rl.status == "blocked"
        assert "future_rl_interface_only" in ";".join(future_rl.errors)
    print("Candidate generator dry-run validation passed.")


if __name__ == "__main__":
    main()
