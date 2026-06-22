"""Validate generated_motions quarantine candidate store behavior."""
import json
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from middle_architecture.motion_generation.candidate_store import CandidateStore


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = CandidateStore(pending_root=Path(tmp) / "pending")
        candidate = store.new_candidate_dir("generated_wave_001")
        assert candidate.exists()
        assert "skillmotion_library" not in str(candidate)
        record_path = store.write_generation_record(
            candidate,
            {
                "skill_id": "generated_wave_001",
                "source_type": "diffusion_upper_body",
                "prompt": "wave right hand",
                "model_name": "mdm",
                "retarget_method": "upper_body_wave_v1",
                "validation_result": None,
            },
        )
        data = json.loads(record_path.read_text(encoding="utf-8"))
        assert data["skill_id"] == "generated_wave_001"
        assert data["candidate_path"] == str(candidate)
        try:
            store.write_generation_record(Path(tmp) / "skillmotion_library" / "bad", {})
        except ValueError as exc:
            assert "skillmotion_library" in str(exc)
        else:
            raise AssertionError("expected candidate store to reject skillmotion_library")
    print("Candidate store validation passed.")


if __name__ == "__main__":
    main()
