"""Quarantine storage for generated Skill candidates."""
from __future__ import annotations

from pathlib import Path
import json
from typing import Any, Dict
from datetime import datetime, timezone


class CandidateStore:
    def __init__(
        self,
        pending_root: str | Path = "assets/actions/candidates/generated/pending",
        rejected_root: str | Path = "assets/actions/candidates/generated/rejected",
    ) -> None:
        self.pending_root = Path(pending_root)
        self.rejected_root = Path(rejected_root)

    def new_candidate_dir(self, skill_id: str) -> Path:
        safe = self._safe_skill_id(skill_id)
        target = self.pending_root / safe
        self._reject_live_library_path(target)
        target.mkdir(parents=True, exist_ok=True)
        return target

    def write_generation_record(self, candidate_dir: str | Path, record: Dict[str, Any]) -> Path:
        target = Path(candidate_dir)
        self._reject_live_library_path(target)
        target.mkdir(parents=True, exist_ok=True)
        payload = dict(record)
        payload.setdefault("created_at", datetime.now(timezone.utc).isoformat())
        payload.setdefault("validation_result", None)
        payload["candidate_path"] = str(target)
        path = target / "generation_record.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @staticmethod
    def _safe_skill_id(skill_id: str) -> str:
        safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(skill_id))
        return safe.strip("_") or "generated_motion"

    @staticmethod
    def _reject_live_library_path(path: Path) -> None:
        parts = {part.lower() for part in path.parts}
        if "assets/actions/skills" in parts:
            raise ValueError(f"candidate store refuses to write under assets/actions/skills: {path}")
