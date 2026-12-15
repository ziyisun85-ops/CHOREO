"""Validate generated-skill registration and rollback without touching main library."""
import shutil
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from source_adapter.validation_gate.approval_record import ApprovalRecord
from source_adapter.validation_gate.registry_writer import ApprovedSkillRegistrar
from source_adapter.skill import load_skill, save_skill
from task_plan.skill_registry import SkillRegistry


def main() -> None:
    registry = SkillRegistry.from_yaml(REPO_ROOT / "configs" / "skills.yaml")
    stand_asset_id = registry.get("stable_stand_bridge").asset_id
    assert stand_asset_id
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        motion = load_skill(str(REPO_ROOT / "assets/actions/skills"), stand_asset_id)
        motion.name = "generated_stand_test"
        motion.action_id = "generated_stand_test"
        motion.asset_id = None
        candidate = save_skill(motion, str(root / "pending"))
        report = root / "approval_record.json"
        report.write_text("{}", encoding="utf-8")
        registrar = ApprovedSkillRegistrar(
            approved_root=root / "approved",
            callable_config=root / "skills.yaml",
            planner_config=root / "skills.yaml",
        )
        record = ApprovalRecord(
            skill_id="generated_stand_test",
            candidate_path=str(candidate),
            checks={"schema": "pass", "features": "pass", "single_skill_rollout": "pass", "stand_skill_stand": "pass"},
            approved=True,
            report_path=str(report),
            details={"action_id": "generated_stand_test", "asset_id": candidate.name},
        )
        token = registrar.register(record, planner_visible=True)
        approved = root / "approved" / candidate.name
        assert (approved / "metadata.yaml").exists()
        assert (approved / "validation_report.json").exists()
        registry_doc = yaml.safe_load((root / "skills.yaml").read_text(encoding="utf-8"))
        assert registry_doc["skills"]["generated_stand_test"]["role"]["purpose"] == "task"
        assert SkillRegistry.from_yaml(root / "skills.yaml").get("generated_stand_test").planner_eligible
        assert registry_doc["skills"]["generated_stand_test"]["sources"][0]["source_type"] == "skill"
        assert registry_doc["skills"]["generated_stand_test"]["sources"][0]["asset_id"] == candidate.name
        assert "assets/actions/skills" not in str(root / "approved")

        repeated = ApprovalRecord(
            skill_id="generated_stand_test",
            candidate_path=str(candidate),
            checks={"schema": "pass"},
            approved=True,
            details={"asset_id": candidate.name},
        )
        repeated_token = registrar.register(repeated, planner_visible=True)
        assert repeated_token.approved_existed is True
        repeated_doc = yaml.safe_load((root / "skills.yaml").read_text(encoding="utf-8"))
        assert len(repeated_doc["skills"]["generated_stand_test"]["sources"]) == 1
        registrar.rollback(repeated_token)
        assert approved.exists()

        conflicting = load_skill(str(root / "pending"), candidate.name)
        conflicting.qpos = conflicting.qpos.copy()
        conflicting.qpos[0, 7] += 0.01
        conflict_path = save_skill(conflicting, str(root / "conflict"))
        try:
            registrar.register(
                ApprovalRecord(
                    skill_id="generated_stand_test",
                    candidate_path=str(conflict_path),
                    checks={"schema": "pass"},
                    approved=True,
                    details={"asset_id": candidate.name},
                )
            )
        except ValueError as exc:
            assert "qpos differs" in str(exc)
        else:
            raise AssertionError("conflicting repeated registration was accepted")

        registrar.rollback(token)
        assert not approved.exists()
        assert not (root / "skills.yaml").exists()
    print("Auto-register validation passed.")


if __name__ == "__main__":
    main()
