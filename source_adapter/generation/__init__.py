"""Missing-motion source selection and candidate-generation interfaces."""
from source_adapter.generation.candidate_generator import (
    CandidateGenerator,
    CandidateResult,
)
from source_adapter.generation.missing_skill import (
    GenerationConstraints,
    MissingSkillRequest,
    TaskContext,
)
from source_adapter.generation.source_selector import (
    MotionSource,
    RuleBasedSourceSelector,
    SourceDecision,
)
from source_adapter.generation.verified_motion_registry import (
    VerifiedMotionRegistry,
    VerifiedMotionSelection,
)

__all__ = [
    "CandidateGenerator",
    "CandidateResult",
    "GenerationConstraints",
    "MissingSkillRequest",
    "MotionSource",
    "RuleBasedSourceSelector",
    "SourceDecision",
    "TaskContext",
    "VerifiedMotionRegistry",
    "VerifiedMotionSelection",
]
