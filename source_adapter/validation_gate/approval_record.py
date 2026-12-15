"""Serializable records produced by the CHOREO Validation Gate."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    detail: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ValidationResult:
    skill_id: str
    candidate_path: str
    checks: List[CheckResult]
    single_skill_ok: bool
    stand_transition_ok: bool
    overall: str
    gmt_config: str
    elapsed_sec: float

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["checks"] = [check.to_dict() for check in self.checks]
        return raw


@dataclass
class ApprovalRecord:
    skill_id: str
    candidate_path: str
    checks: Dict[str, str]
    approved: bool
    library_entry: Optional[str] = None
    approved_library_path: Optional[str] = None
    planner_config_updated: bool = False
    report_path: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target
