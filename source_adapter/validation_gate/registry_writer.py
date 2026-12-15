"""Transactional writer for generated CHOREO skill configs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Optional

import numpy as np
import yaml

from source_adapter.skill import load_skill
from source_adapter.validation_gate.approval_record import ApprovalRecord
from task_plan.skill_registry import SkillRegistry


@dataclass(frozen=True)
class RollbackToken:
    approved_path: Path
    approved_existed: bool
    callable_config: Path
    callable_before: Optional[str]
    planner_config: Path
    planner_before: Optional[str]


class ApprovedSkillRegistrar:
    """Promote an approved candidate into the formal asset library and registry."""

    def __init__(
        self,
        approved_root: str | Path = "assets/actions/skills",
        callable_config: str | Path = "configs/skills.yaml",
        planner_config: str | Path = "configs/skills.yaml",
    ) -> None:
        self.approved_root = Path(approved_root)
        self.callable_config = Path(callable_config)
        self.planner_config = Path(planner_config)

    def register(self, record: ApprovalRecord, planner_visible: bool = False) -> RollbackToken:
        if not record.approved:
            raise ValueError("cannot register an unapproved candidate")
        candidate = Path(record.candidate_path)
        if not candidate.exists():
            raise ValueError(f"candidate path does not exist: {candidate}")
        asset_id = str(record.details.get("asset_id") or record.library_entry or record.skill_id)
        target = self.approved_root / asset_id
        token = RollbackToken(
            approved_path=target,
            approved_existed=target.exists(),
            callable_config=self.callable_config,
            callable_before=(
                self.callable_config.read_text(encoding="utf-8")
                if self.callable_config.exists()
                else None
            ),
            planner_config=self.planner_config,
            planner_before=(
                self.planner_config.read_text(encoding="utf-8")
                if self.planner_config.exists()
                else None
            ),
        )
        try:
            if target.exists():
                candidate_skill = load_skill(str(candidate.parent), candidate.name)
                approved_skill = load_skill(str(self.approved_root), asset_id)
                for field_name in ("qpos", "qvel", "local_body_pos"):
                    left = getattr(candidate_skill, field_name)
                    right = getattr(approved_skill, field_name)
                    if (left is None) != (right is None) or (
                        left is not None and not np.array_equal(left, right)
                    ):
                        raise ValueError(
                            f"approved target conflict for {asset_id}: {field_name} differs"
                        )
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(candidate, target)
            record.approved_library_path = str(target)
            if record.report_path:
                source_report = Path(record.report_path)
                if source_report.is_file():
                    validation_report = target / "validation_report.json"
                    shutil.copy2(source_report, validation_report)
                    record.report_path = str(validation_report)
            if self.callable_config.resolve() == self.planner_config.resolve():
                self._append_skill(self.callable_config, record, stand_visible=planner_visible)
                record.planner_config_updated = bool(planner_visible)
            else:
                # Read-only migration compatibility for callers that explicitly
                # supply the old split registries.
                self._append_skill(self.callable_config, record, stand_visible=False)
            if planner_visible and self.callable_config.resolve() != self.planner_config.resolve():
                self._append_skill(self.planner_config, record, stand_visible=True)
                record.planner_config_updated = True
            if self.planner_config.exists():
                registry = SkillRegistry.from_yaml(self.planner_config)
                record.planner_config_updated = registry.has(record.skill_id) and registry.get(record.skill_id).planner_eligible
            return token
        except Exception:
            self.rollback(token)
            raise

    def rollback(self, token: RollbackToken) -> None:
        if not token.approved_existed and token.approved_path.exists():
            shutil.rmtree(token.approved_path)
        self._restore_file(token.callable_config, token.callable_before)
        self._restore_file(token.planner_config, token.planner_before)

    def mark_invalid(self, asset_id: str, reason: str) -> int:
        """Remove a falsely admitted asset from planner selection without deleting it."""
        path = self.callable_config
        if not path.is_file():
            return 0
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        changed = 0
        for spec in (doc.get("skills") or {}).values():
            for source in spec.get("sources") or []:
                if str(source.get("asset_id") or "") != str(asset_id):
                    continue
                source["validation"] = {
                    "single_skill": {"status": "failed", "reason": reason},
                    "stand_transition": {"status": "failed", "reason": reason},
                }
                changed += 1
        if changed:
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
            temporary.replace(path)
        return changed

    def _append_skill(
        self,
        path: Path,
        record: ApprovalRecord,
        stand_visible: bool,
    ) -> None:
        doc = {}
        if path.exists():
            doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        doc.setdefault("version", 3)
        doc.setdefault("skills", {})
        unified_catalog = int(doc["version"]) >= 3
        asset_id = str(record.details.get("asset_id") or record.library_entry or record.skill_id)
        spec = doc["skills"].setdefault(
            record.skill_id,
            {
                "description": record.skill_id.replace("_", " "),
                "role": {
                    **({"purpose": record.details.get("purpose", "task")} if unified_catalog else {"planner_visible": bool(stand_visible)}),
                    "skill_type": "motion",
                    "recovery_tag": "normal",
                },
                "sources": [],
                "execution": {"default_start_frame": 0, "default_end_frame": None},
            },
        )
        if not unified_catalog:
            spec.setdefault("role", {})["planner_visible"] = bool(
                spec.get("role", {}).get("planner_visible", False) or stand_visible
            )
        sources = spec.setdefault("sources", [])
        if not any(str(item.get("asset_id") or "") == asset_id for item in sources):
            sources.append(
                {
                    "source_type": "skill",
                    "asset_id": asset_id,
                    "skills_root": str(self.approved_root),
                    "priority": 100,
                    "validation": {
                        "single_skill": {"status": "pending" if unified_catalog else "passed"},
                        "stand_transition": {"status": "passed" if stand_visible and not unified_catalog else "pending"},
                    },
                }
            )
        if unified_catalog:
            source = next(item for item in sources if str(item.get("asset_id") or "") == asset_id)
            for check, field in (("single_skill_rollout", "single_skill"), ("stand_skill_stand", "stand_transition")):
                status = record.checks.get(check)
                if status is not None:
                    source.setdefault("validation", {})[field] = {
                        "status": {"pass": "passed", "fail": "failed"}.get(status, status),
                        **({"report": record.report_path} if record.report_path else {}),
                    }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    @staticmethod
    def _restore_file(path: Path, content: Optional[str]) -> None:
        if content is None:
            if path.exists():
                path.unlink()
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
