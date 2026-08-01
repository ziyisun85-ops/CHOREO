"""Check that Source Adapter admission uses one real harness result for both gates."""
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.validation_gate import checks
from source_adapter.onboarding.asset_inspector import inspect_asset
from source_adapter.skill import load_skill
from source_adapter.trajectory_repair import REPAIR_PROFILES, repair_for_tracker


def main() -> None:
    original = checks._validate_candidate_runtime
    try:
        checks._validate_candidate_runtime = lambda *_: {
            "single_skill_ok": True,
            "stand_transition_ok": True,
            "single_skill_reason": "",
            "stand_transition_reason": "",
        }
        assert checks.check_single_skill("candidate", "harness.yaml").status == "pass"
        assert checks.check_stand_skill_stand("candidate", "harness.yaml").status == "pass"
        checks._validate_candidate_runtime = lambda *_: {
            "single_skill_ok": True,
            "stand_transition_ok": False,
            "single_skill_reason": "",
            "stand_transition_reason": "failed_segments=['transition']",
        }
        assert checks.check_single_skill("candidate", "harness.yaml").status == "pass"
        stand_audit = checks.check_stand_skill_stand("candidate", "harness.yaml")
        assert stand_audit.status == "warning"
        assert "failed_segments=['transition']" in stand_audit.detail
    finally:
        checks._validate_candidate_runtime = original
    assert not checks._full_coverage_failures(
        [{"start_frame": 0, "end_frame": 30}], 30
    )
    assert checks._full_coverage_failures(
        [{"start_frame": 28, "end_frame": 30}], 30
    ) == ["incomplete_reference_coverage:[28,30)/30"]
    inspection = inspect_asset("external_assets/datasets/amass/demo_stageii.npz")
    assert inspection.source_type == "amass_smplx"
    assert inspection.offline_convertible
    assert "official GMR" in inspection.notes
    stand = load_skill("assets/actions/skills", "sm_5108426ae30e")
    repaired = repair_for_tracker(stand, REPAIR_PROFILES[0])
    assert repaired.num_frames > stand.num_frames
    assert repaired.asset_id is None
    assert repaired.boundaries.default_start_frame == 0
    assert repaired.boundaries.default_end_frame == repaired.num_frames
    print("Validation Gate runtime result mapping passed.")


if __name__ == "__main__":
    main()
