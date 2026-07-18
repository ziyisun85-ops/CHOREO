"""Dynamic missing-skill generation chain orchestrator.

Composes the existing source selector + candidate generator + a real GMT/MuJoCo
tracker audit into one auditable chain:

  HumanML3D retrieval -> text-to-motion diffusion -> retarget to G1
  -> temporary Skill candidate -> tracker audit -> ready for insertion

It NEVER fabricates motion. Backends that cannot run offline (full-body diffusion
for novel whole-body skills like boxing, future_rl) return a structured
``blocked``/``failed`` result with a ``failure_reason``; only candidates that both
export a real Skill AND pass the tracker audit (success AND not fell AND
finite) are marked ``inserted`` and become eligible for bundle insertion.

Every run writes ``generation_chain.json`` next to the candidate, recording each
stage's status, reason, and artifact paths.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from source_adapter.generation.candidate_generator import (
    CandidateGenerator,
    CandidateResult,
)
from source_adapter.generation.missing_skill import MissingSkillRequest
from source_adapter.generation.source_selector import (
    MotionSource,
    SourceDecision,
)

# Sources whose synthesis genuinely runs offline in this repo. Everything else is
# routed honestly but returns a blocked candidate until a real backend exists.
OFFLINE_CAPABLE_SOURCES = {
    MotionSource.DIFFUSION_UPPER_BODY,
    MotionSource.DIFFUSION_FULL_BODY,
    MotionSource.QPOS_CLIP,
}

# CandidateResult.status values that mean a real Skill was exported.
_EXPORTED_STATUSES = {"generated", "converted", "ran"}


@dataclass
class DynamicSkillResult:
    skill: str
    status: str  # inserted | blocked | failed | dry_run
    source_type: str
    candidate_path: Optional[str] = None
    library_root: Optional[str] = None
    library_entry: Optional[str] = None
    tracker_audit: Optional[Dict[str, Any]] = None
    failure_reason: Optional[str] = None
    stages: List[Dict[str, Any]] = field(default_factory=list)
    decision: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DynamicSkillGenerator:
    def __init__(
        self,
        candidate_generator: Optional[CandidateGenerator] = None,
        tracker_auditor: Optional[Any] = None,
    ) -> None:
        self.generator = candidate_generator or CandidateGenerator()
        # tracker_auditor(candidate_root, entry) -> dict with keys
        # {passed, status, fell, finite, ...}. Injected so the dry-run/offline
        # tests stay MuJoCo-free; the real GMT auditor is wired in stage 2.
        self.tracker_auditor = tracker_auditor

    def generate_and_audit(
        self,
        request: MissingSkillRequest,
        decision: SourceDecision,
        *,
        execute: bool = False,
    ) -> DynamicSkillResult:
        skill_id = request.canonical_skill or request.intent.replace(" ", "_")
        stages: List[Dict[str, Any]] = []

        def stage(name: str, status: str, **detail: Any) -> None:
            stages.append({"stage": name, "status": status, **detail})

        stage("source_selection", "done", source_type=decision.source_type.value,
              required_pipeline=list(decision.required_pipeline),
              previous_skill=(decision.metadata or {}).get("previous_skill"),
              next_skill=(decision.metadata or {}).get("next_skill"))

        result = DynamicSkillResult(
            skill=skill_id,
            status="dry_run",
            source_type=decision.source_type.value,
            stages=stages,
            decision=decision.to_dict(),
        )

        offline_ok = decision.source_type in OFFLINE_CAPABLE_SOURCES
        if not offline_ok:
            stage("candidate_generation", "blocked",
                  reason=f"{decision.source_type.value}_backend_not_available_offline")
            candidate = self.generator.generate(request, decision, execute=False)
            result.candidate_path = candidate.candidate_path
            result.status = "blocked"
            result.failure_reason = (
                candidate.errors[0] if candidate.errors
                else f"{decision.source_type.value}_not_generatable_offline"
            )
            self._write_chain_log(candidate.candidate_path, request, result)
            return result

        if not execute:
            candidate = self.generator.generate(request, decision, execute=False)
            result.candidate_path = candidate.candidate_path
            stage("candidate_generation", "dry_run", note=candidate.status)
            stage("tracker_audit", "skipped", reason="dry_run; pass execute=True to synthesize")
            result.status = "dry_run"
            self._write_chain_log(candidate.candidate_path, request, result)
            return result

        candidate = self.generator.generate(request, decision, execute=True)
        result.candidate_path = candidate.candidate_path
        if candidate.status not in _EXPORTED_STATUSES:
            stage("candidate_generation", candidate.status,
                  errors=list(candidate.errors))
            result.status = "blocked" if candidate.status == "blocked" else "failed"
            result.failure_reason = (
                candidate.errors[0] if candidate.errors
                else f"candidate_generation_{candidate.status}"
            )
            self._write_chain_log(candidate.candidate_path, request, result)
            return result

        stage("candidate_generation", "exported", candidate_path=candidate.candidate_path)
        library_root, library_entry = self._resolve_candidate_entry(candidate)
        audit = self._audit(library_root, library_entry)
        result.tracker_audit = audit
        if audit.get("passed"):
            stage("tracker_audit", "passed", audit=audit)
            result.status = "inserted"
            result.library_root = library_root
            result.library_entry = library_entry
        else:
            stage("tracker_audit", "failed", audit=audit)
            result.status = "failed"
            result.failure_reason = audit.get("reason", "tracker_audit_failed")
        self._write_chain_log(candidate.candidate_path, request, result)
        return result

    def _audit(self, library_root: Optional[str], entry: Optional[str]) -> Dict[str, Any]:
        if library_root is None or entry is None:
            return {"passed": False, "reason": "no_exported_candidate_to_audit"}
        if self.tracker_auditor is None:
            return {"passed": False, "reason": "no_tracker_auditor_configured"}
        try:
            return dict(self.tracker_auditor(library_root, entry))
        except Exception as exc:  # noqa: BLE001
            return {"passed": False, "reason": f"tracker_audit_error:{type(exc).__name__}:{exc}"}

    @staticmethod
    def _resolve_candidate_entry(candidate: CandidateResult):
        """Locate the exported Skill dir (contains metadata.yaml) inside the
        candidate path. Returns (library_root, library_entry) for the resolver."""
        root = candidate.candidate_path
        if not root:
            return None, None
        base = Path(root)
        if (base / "metadata.yaml").exists():
            return str(base.parent), base.name
        for child in sorted(p for p in base.glob("*") if p.is_dir()):
            if (child / "metadata.yaml").exists():
                return str(base), child.name
        return None, None

    @staticmethod
    def _write_chain_log(
        candidate_path: Optional[str],
        request: MissingSkillRequest,
        result: DynamicSkillResult,
    ) -> None:
        if not candidate_path:
            return
        target = Path(candidate_path)
        target.mkdir(parents=True, exist_ok=True)
        payload = {
            "skill_id": result.skill,
            "intent": request.intent,
            "action_category": getattr(request, "action_category", ""),
            "status": result.status,
            "source_type": result.source_type,
            "failure_reason": result.failure_reason,
            "tracker_audit": result.tracker_audit,
            "library_root": result.library_root,
            "library_entry": result.library_entry,
            "stages": result.stages,
            "decision": result.decision,
        }
        (target / "generation_chain.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
