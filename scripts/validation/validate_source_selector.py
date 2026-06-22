"""Validate rule-based missing-motion source selection."""
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from middle_architecture.motion_generation.missing_skill import (
    GenerationConstraints,
    MissingSkillRequest,
    TaskContext,
)
from middle_architecture.motion_generation.source_selector import (
    MotionSource,
    RuleBasedSourceSelector,
)


def _request(intent, canonical=None, matches=None, contact=False, locomotion=False):
    return MissingSkillRequest(
        intent=intent,
        canonical_skill=canonical or intent,
        params={},
        task_context=TaskContext(
            previous_skill="stable_stand_bridge",
            next_skill="stable_stand_bridge",
            requires_locomotion=locomotion,
            requires_contact_change=contact,
        ),
        constraints=GenerationConstraints(must_return_to_stand=True),
        library_matches=list(matches or []),
    )


def main() -> None:
    selector = RuleBasedSourceSelector(
        source_config_dir=REPO_ROOT / "configs" / "sources",
        planner_skills_config=REPO_ROOT / "configs" / "final_planner_skills.yaml",
    )
    assert selector.select(_request("walk_forward", matches=["walk_forward"])).source_type == MotionSource.EXISTING_LIBRARY
    assert selector.select(_request("kick_leg")).source_type == MotionSource.QPOS_CLIP
    assert selector.select(_request("wave right hand", "wave_right_hand")).source_type == MotionSource.DIFFUSION_UPPER_BODY
    assert selector.select(_request("freestyle dance", "generated_dance", contact=True)).source_type == MotionSource.DIFFUSION_FULL_BODY
    assert selector.select(_request("backflip", "backflip", contact=True)).source_type == MotionSource.UNSUPPORTED
    assert all(
        selector.select(_request(intent)).source_type != MotionSource.FUTURE_RL
        for intent in ["wave right hand", "kick_leg", "freestyle dance", "backflip"]
    )
    print("Motion source selector validation passed.")


if __name__ == "__main__":
    main()
