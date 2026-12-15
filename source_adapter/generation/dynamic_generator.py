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

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from source_adapter.generation.candidate_generator import (
    CandidateGenerator,
    CandidateResult,
)
from source_adapter.generation.missing_skill import GenerationRequest, MissingSkillRequest
from source_adapter.generation.profiles import (
    TrackerCompatibilityReport,
    evaluate_skill_contract,
)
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
    MotionSource.RL_COMMAND,
}

# CandidateResult.status values that mean a real Skill was exported.
_EXPORTED_STATUSES = {"generated", "converted", "ran"}


@dataclass
class GenerationResult:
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
    selected_generator_id: Optional[str] = None
    attempted_generator_ids: List[str] = field(default_factory=list)
    requested_duration_s: Optional[float] = None
    achieved_duration_s: Optional[float] = None
    requested_cycle_count: Optional[int] = None
    detected_cycle_count: Optional[int] = None
    requested_target_angle_deg: Optional[float] = None
    achieved_target_angle_deg: Optional[float] = None
    complete_event_passed: Optional[bool] = None
    terminal_state_passed: Optional[bool] = None
    semantic_satisfaction: Optional[bool] = None
    semantic_evidence: Dict[str, Any] = field(default_factory=dict)
    retarget_result: Optional[Dict[str, Any]] = None
    tracker_compatibility: Optional[Dict[str, Any]] = None
    registration_result: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DynamicSkillGenerator:
    def __init__(
        self,
        candidate_generator: Optional[CandidateGenerator] = None,
        tracker_auditor: Optional[Any] = None,
        registrar: Optional[Any] = None,
        planner_visible: bool = True,
    ) -> None:
        self.generator = candidate_generator or CandidateGenerator()
        # tracker_auditor(candidate_root, entry) -> dict with keys
        # {passed, status, fell, finite, ...}. Injected so the dry-run/offline
        # tests stay MuJoCo-free; the real GMT auditor is wired in stage 2.
        self.tracker_auditor = tracker_auditor
        self.registrar = registrar
        self.planner_visible = bool(planner_visible)

    def generate_and_audit(
        self,
        request: GenerationRequest,
        decision: SourceDecision,
        *,
        execute: bool = False,
    ) -> GenerationResult:
        skill_id = request.canonical_skill or request.intent.replace(" ", "_")
        stages: List[Dict[str, Any]] = []

        def stage(name: str, status: str, **detail: Any) -> None:
            stages.append({"stage": name, "status": status, **detail})

        stage("source_selection", "done", source_type=decision.source_type.value,
              required_pipeline=list(decision.required_pipeline),
              previous_skill=(decision.metadata or {}).get("previous_skill"),
              next_skill=(decision.metadata or {}).get("next_skill"))

        generator_id = str((decision.metadata or {}).get("generator_id") or "") or None
        result = GenerationResult(
            skill=skill_id,
            status="dry_run",
            source_type=decision.source_type.value,
            stages=stages,
            decision=decision.to_dict(),
            selected_generator_id=generator_id,
            attempted_generator_ids=[generator_id] if generator_id else [],
            requested_duration_s=request.requested_duration_s,
            requested_cycle_count=request.cycle_count,
            requested_target_angle_deg=request.target_angle_deg,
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

        attempts = 3 if request.completion_mode in {"cycle_count", "complete_event"} else 1
        candidate = None
        exported_candidate = None
        library_root = library_entry = None
        for attempt in range(attempts):
            attempted_request = replace(request, seed=request.seed + attempt)
            candidate = self.generator.generate(attempted_request, decision, execute=True)
            result.candidate_path = candidate.candidate_path
            stage(
                "candidate_generation",
                candidate.status,
                attempt=attempt + 1,
                seed=attempted_request.seed,
                candidate_path=candidate.candidate_path,
                errors=list(candidate.errors),
            )
            if candidate.status not in _EXPORTED_STATUSES:
                continue
            library_root, library_entry = self._resolve_candidate_entry(candidate)
            library_root, library_entry = self._annotate_candidate(
                library_root, library_entry, request, generator_id
            )
            exported_candidate = candidate
            contract = self._evaluate_contract(library_root, library_entry, request)
            self._apply_contract(result, contract)
            stage("semantic_contract", "passed" if contract.get("passed") else "failed", **contract)
            if not contract.get("passed"):
                repaired = self._repair_contract(
                    library_root, library_entry, request, contract
                )
                if repaired is not None:
                    library_root, library_entry, repaired_contract = repaired
                    self._apply_contract(result, repaired_contract)
                    stage(
                        "semantic_contract_repair",
                        "passed" if repaired_contract.get("passed") else "failed",
                        candidate_path=str(Path(library_root) / library_entry),
                        **repaired_contract,
                    )
            if contract.get("passed"):
                break
            if result.semantic_satisfaction:
                break
        if exported_candidate is None:
            result.status = "blocked" if candidate and candidate.status == "blocked" else "failed"
            result.failure_reason = (
                candidate.errors[0] if candidate and candidate.errors
                else "candidate_generation_failed"
            )
            self._write_chain_log(result.candidate_path, request, result)
            return result
        candidate = exported_candidate
        if not result.semantic_satisfaction:
            result.status = "failed"
            result.failure_reason = "semantic_contract_failed"
            self._write_chain_log(result.candidate_path, request, result)
            return result

        result.retarget_result = dict(candidate.metadata.get("conversion_status") or {}) or None
        audit = self._audit(library_root, library_entry)
        if not (audit.get("passed") and audit.get("admitted", True)):
            repaired = self._repair_tracker(
                library_root, library_entry, request, audit, stage
            )
            if repaired is not None:
                library_root, library_entry, audit = repaired
        result.tracker_audit = audit
        result.tracker_compatibility = TrackerCompatibilityReport.from_audit(audit).to_dict()
        if audit.get("passed") and audit.get("admitted", True):
            stage("tracker_audit", "passed", audit=audit)
            try:
                result.library_root, result.library_entry, result.registration_result = self._register(
                    library_root, library_entry, request, audit
                )
                registration = result.registration_result or {}
                if registration.get("registered") and not registration.get("planner_eligible"):
                    result.status = "blocked"
                    result.failure_reason = "registered_candidate_pending_stand_transition_validation"
                else:
                    result.status = "inserted"
                stage("registration", result.status, **registration)
            except Exception as exc:  # noqa: BLE001
                result.status = "failed"
                result.failure_reason = f"registration_failed:{type(exc).__name__}:{exc}"
                stage("registration", "failed", reason=result.failure_reason)
        else:
            stage("tracker_audit", "failed", audit=audit)
            result.status = "failed"
            result.failure_reason = (
                audit.get("admission_reason")
                or audit.get("reason")
                or "tracker_audit_failed"
            )
        self._write_chain_log(candidate.candidate_path, request, result)
        return result

    @staticmethod
    def _annotate_candidate(
        library_root: Optional[str],
        entry: Optional[str],
        request: GenerationRequest,
        generator_id: Optional[str],
    ) -> tuple[Optional[str], Optional[str]]:
        if not library_root or not entry:
            return library_root, entry
        from source_adapter.skill import load_skill, save_skill

        motion = load_skill(library_root, entry)
        motion.name = str(request.canonical_skill or motion.name)
        motion.action_id = str(request.canonical_skill or motion.action_id or motion.name)
        motion.semantic_metadata = dict(motion.semantic_metadata)
        motion.semantic_metadata.update(
            {
                "semantic_label": str(request.motion_semantics),
                "action_category": str(
                    request.semantic_category or request.action_category
                ),
            }
        )
        motion.source.metadata = dict(motion.source.metadata)
        motion.source.metadata["generation_request"] = {
            "generator_id": generator_id,
            "motion_semantics": request.motion_semantics,
            "semantic_category": request.semantic_category,
            "completion_mode": request.completion_mode,
            "seed": request.seed,
        }
        semantic = str(request.motion_semantics).lower()
        if any(token in semantic for token in ("wave", "clap", "raise", "spread")):
            motion.role.skill_type = "upper_body_gesture"
        elif str(request.semantic_category) == "locomotion":
            motion.role.skill_type = "locomotion"
        motion.asset_id = None
        saved = save_skill(motion, library_root)
        return str(saved.parent), saved.name

    @staticmethod
    def _repair_contract(
        library_root: Optional[str],
        entry: Optional[str],
        request: GenerationRequest,
        contract: Dict[str, Any],
    ) -> Optional[tuple[str, str, Dict[str, Any]]]:
        if not library_root or not entry:
            return None
        from source_adapter.skill import load_skill, save_skill
        from source_adapter.trajectory_repair import repair_for_completion_contract

        repaired = repair_for_completion_contract(
            load_skill(library_root, entry), request, contract
        )
        if repaired is None:
            return None
        saved = save_skill(repaired, library_root)
        repaired_contract = evaluate_skill_contract(repaired, request)
        return str(saved.parent), saved.name, repaired_contract

    def _repair_tracker(
        self,
        library_root: Optional[str],
        entry: Optional[str],
        request: GenerationRequest,
        initial_audit: Dict[str, Any],
        stage,
    ) -> Optional[tuple[str, str, Dict[str, Any]]]:
        if not library_root or not entry:
            return None
        from source_adapter.skill import load_skill, save_skill
        from source_adapter.trajectory_repair import REPAIR_PROFILES, repair_for_tracker

        motion = load_skill(library_root, entry)
        for attempt, raw_profile in enumerate(REPAIR_PROFILES, 1):
            profile = dict(raw_profile)
            if request.requested_duration_s is not None:
                profile["time_scale"] = 1.0
            repaired = repair_for_tracker(motion, profile)
            contract = evaluate_skill_contract(repaired, request)
            saved = save_skill(repaired, library_root)
            if not contract.get("passed"):
                stage(
                    "trajectory_repair",
                    "contract_failed",
                    attempt=attempt,
                    profile=profile,
                    candidate_path=str(saved),
                )
                continue
            audit = self._audit(str(saved.parent), saved.name)
            stage(
                "trajectory_repair",
                "passed" if audit.get("passed") and audit.get("admitted", True) else "failed",
                attempt=attempt,
                profile=profile,
                candidate_path=str(saved),
                initial_failure=initial_audit.get("reason"),
                audit=audit,
            )
            if audit.get("passed") and audit.get("admitted", True):
                return str(saved.parent), saved.name, audit
        return None

    @staticmethod
    def _evaluate_contract(
        library_root: Optional[str], entry: Optional[str], request: GenerationRequest
    ) -> Dict[str, Any]:
        if not library_root or not entry:
            return {"passed": False, "reason": "no_exported_candidate_to_validate"}
        try:
            from source_adapter.skill import load_skill

            return evaluate_skill_contract(load_skill(library_root, entry), request)
        except Exception as exc:  # noqa: BLE001
            return {"passed": False, "reason": f"contract_evaluation_error:{type(exc).__name__}:{exc}"}

    @staticmethod
    def _apply_contract(result: GenerationResult, contract: Dict[str, Any]) -> None:
        result.achieved_duration_s = contract.get("actual_duration_s")
        result.detected_cycle_count = contract.get("detected_cycle_count")
        result.achieved_target_angle_deg = contract.get("achieved_angle_deg")
        result.complete_event_passed = contract.get("complete_event_passed")
        result.terminal_state_passed = contract.get("terminal_state_passed")
        result.semantic_satisfaction = bool(contract.get("semantic_satisfied"))
        result.semantic_evidence = dict(contract.get("evidence") or {})

    def _register(
        self,
        library_root: Optional[str],
        entry: Optional[str],
        request: GenerationRequest,
        audit: Dict[str, Any],
    ) -> tuple[Optional[str], Optional[str], Dict[str, Any]]:
        if not library_root or not entry:
            raise ValueError("no candidate available for registration")
        if self.registrar is None:
            return library_root, entry, {"registered": False, "candidate_only": True}
        from source_adapter.skill import load_skill
        from source_adapter.validation_gate.approval_record import ApprovalRecord

        skill = load_skill(library_root, entry)
        record = ApprovalRecord(
            skill_id=request.canonical_skill or skill.action_id or skill.name,
            candidate_path=str(Path(library_root) / entry),
            checks={
                "semantic_contract": "pass", "gmt_tracker": "pass",
                "single_skill_rollout": "pass" if audit.get("passed") and audit.get("admitted", True) else "fail",
                "stand_skill_stand": "pass" if audit.get("stand_transition_ok") is True else "warning",
            },
            approved=True,
            library_entry=entry,
            details={"asset_id": skill.asset_id, "tracker_audit": audit},
        )
        self.registrar.register(record, planner_visible=self.planner_visible)
        registered_entry = str(skill.asset_id or entry)
        return (
            str(self.registrar.approved_root),
            registered_entry,
            {"registered": True, "asset_id": registered_entry,
             "planner_eligible": record.planner_config_updated},
        )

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
        output_skill = str(
            (candidate.metadata.get("conversion_status") or {}).get("output_skill") or ""
        )
        if output_skill:
            exported = Path(output_skill)
            if (exported / "metadata.yaml").is_file():
                return str(exported.parent), exported.name
        library_entry = str(candidate.metadata.get("library_entry") or "")
        if library_entry and (base / library_entry / "metadata.yaml").is_file():
            return str(base), library_entry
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
        result: GenerationResult,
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
            "selected_generator_id": result.selected_generator_id,
            "attempted_generator_ids": result.attempted_generator_ids,
            "semantic_satisfaction": result.semantic_satisfaction,
            "semantic_evidence": result.semantic_evidence,
            "tracker_compatibility": result.tracker_compatibility,
            "registration_result": result.registration_result,
        }
        (target / "generation_chain.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )


DynamicSkillResult = GenerationResult
