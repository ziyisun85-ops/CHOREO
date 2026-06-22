"""Transactional writer for generated CHOREO skill configs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Optional

import yaml

from middle_architecture.validation_gate.approval_record import ApprovalRecord


@dataclass(frozen=True)
class RollbackToken:
    approved_path: Path
    approved_existed: bool
    callable_config: Path
    callable_before: Optional[str]
    planner_config: Path
    planner_before: Optional[str]


class ApprovedSkillRegistrar:
    """Register approved generated candidates outside the curated main library."""

    def __init__(
        self,
        approved_root: str | Path = "generated_motions/approved",
        callable_config: str | Path = "configs/generated_callable_skills.yaml",
        planner_config: str | Path = "configs/generated_planner_skills.yaml",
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
        target = self.approved_root / record.skill_id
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
        if target.exists():
            raise ValueError(f"approved target already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(candidate, target)
        record.approved_library_path = str(target)
        self._append_skill(self.callable_config, record, target, stand_visible=False)
        if planner_visible:
            self._append_skill(self.planner_config, record, target, stand_visible=True)
            record.planner_config_updated = True
        return token

    def rollback(self, token: RollbackToken) -> None:
        if not token.approved_existed and token.approved_path.exists():
            shutil.rmtree(token.approved_path)
        self._restore_file(token.callable_config, token.callable_before)
        self._restore_file(token.planner_config, token.planner_before)

    def _append_skill(
        self,
        path: Path,
        record: ApprovalRecord,
        approved_path: Path,
        stand_visible: bool,
    ) -> None:
        doc = {}
        if path.exists():
            doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        doc.setdefault("version", 1)
        doc.setdefault("library_root", str(self.approved_root))
        doc.setdefault("purpose", "Generated CHOREO SkillMotion config; curated configs remain untouched.")
        doc.setdefault("skills", {})
        doc["skills"][record.skill_id] = {
            "library_entry": record.skill_id,
            "library_root": str(self.approved_root),
            "default_start_frame": 0,
            "default_end_frame": None,
            "fps": 30.0,
            "generated": True,
            "single_skill_validated": True,
            "stand_transition_validated": bool(stand_visible),
            "approval_record": record.report_path,
            "approved_path": str(approved_path),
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
