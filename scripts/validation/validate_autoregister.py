"""Validate generated-skill registration and rollback without touching main library."""
import shutil
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from middle_architecture.validation_gate.approval_record import ApprovalRecord
from middle_architecture.validation_gate.registry_writer import ApprovedSkillRegistrar


def main() -> None:
    source = REPO_ROOT / "skillmotion_library" / "stable_stand_bridge"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        candidate = root / "pending" / "generated_stand_test"
        shutil.copytree(source, candidate)
        registrar = ApprovedSkillRegistrar(
            approved_root=root / "approved",
            callable_config=root / "generated_callable_skills.yaml",
            planner_config=root / "generated_planner_skills.yaml",
        )
        record = ApprovalRecord(
            skill_id="generated_stand_test",
            candidate_path=str(candidate),
            checks={"schema": "pass", "features": "pass", "stand_skill_stand": "pass"},
            approved=True,
        )
        token = registrar.register(record, planner_visible=True)
        assert (root / "approved" / "generated_stand_test" / "metadata.yaml").exists()
        callable_doc = yaml.safe_load((root / "generated_callable_skills.yaml").read_text(encoding="utf-8"))
        planner_doc = yaml.safe_load((root / "generated_planner_skills.yaml").read_text(encoding="utf-8"))
        assert "generated_stand_test" in callable_doc["skills"]
        assert "generated_stand_test" in planner_doc["skills"]
        assert "skillmotion_library" not in str(root / "approved")

        registrar.rollback(token)
        assert not (root / "approved" / "generated_stand_test").exists()
        assert not (root / "generated_callable_skills.yaml").exists()
        assert not (root / "generated_planner_skills.yaml").exists()
    print("Auto-register validation passed.")


if __name__ == "__main__":
    main()
