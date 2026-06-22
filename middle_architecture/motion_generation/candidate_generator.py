"""Candidate generation dispatchers for missing CHOREO motion."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from middle_architecture.motion_generation.candidate_store import CandidateStore
from middle_architecture.motion_generation.missing_skill import MissingSkillRequest
from middle_architecture.motion_generation.source_selector import MotionSource, SourceDecision


@dataclass(frozen=True)
class CandidateResult:
    status: str
    candidate_path: Optional[str]
    source_type: MotionSource
    metadata: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["source_type"] = self.source_type.value
        return raw


class CandidateGenerator:
    """Thin wrappers around existing source adapters.

    Heavy generation is opt-in. Dry-run mode writes only a generation record into
    `generated_motions/pending`, never into the live SkillMotion library.
    """

    def __init__(
        self,
        candidate_root: str | Path = "generated_motions/pending",
        source_config_dir: str | Path = "configs/sources",
    ) -> None:
        self.store = CandidateStore(pending_root=candidate_root)
        self.source_config_dir = Path(source_config_dir)

    def generate(
        self,
        request: MissingSkillRequest,
        decision: SourceDecision,
        execute: bool = False,
    ) -> CandidateResult:
        skill_id = request.canonical_skill or request.intent.replace(" ", "_")
        candidate_dir = self.store.new_candidate_dir(skill_id)
        try:
            if decision.source_type == MotionSource.FUTURE_RL:
                return self._blocked(candidate_dir, decision, "future_rl_interface_only")
            if decision.source_type == MotionSource.MANUAL_RETARGET:
                return self._manual_manifest(candidate_dir, request, decision)
            if decision.source_type == MotionSource.DIFFUSION_FULL_BODY:
                return self._full_body(candidate_dir, request, decision, execute=execute)
            if decision.source_type == MotionSource.DIFFUSION_UPPER_BODY:
                return self._diffusion_upper_body(candidate_dir, request, decision, execute=execute)
            if decision.source_type == MotionSource.QPOS_CLIP:
                return self._qpos_clip(candidate_dir, request, decision, execute=execute)
            return self._blocked(candidate_dir, decision, f"source_not_generatable:{decision.source_type.value}")
        except Exception as exc:  # noqa: BLE001
            return CandidateResult(
                status="failed",
                candidate_path=str(candidate_dir),
                source_type=decision.source_type,
                errors=[f"{type(exc).__name__}: {exc}"],
            )

    def _record(self, candidate_dir: Path, request: MissingSkillRequest, decision: SourceDecision, extra: Dict[str, Any]) -> None:
        self.store.write_generation_record(
            candidate_dir,
            {
                "skill_id": request.canonical_skill or request.intent,
                "prompt": request.intent,
                "source_type": decision.source_type.value,
                "retarget_method": extra.get("retarget_method"),
                "model_name": extra.get("model_name"),
                "dry_run": extra.get("dry_run", True),
                "decision": decision.to_dict(),
                **extra,
            },
        )

    def _qpos_clip(self, candidate_dir: Path, request: MissingSkillRequest, decision: SourceDecision, execute: bool) -> CandidateResult:
        argv = [
            "python",
            "scripts/convert_qpos_clips_to_skillmotion.py",
            "--skills",
            "configs/sources/qpos_clip_import.yaml",
            "--output",
            str(candidate_dir),
        ]
        self._record(candidate_dir, request, decision, {"dry_run": not execute, "argv": argv})
        return CandidateResult(
            status="dry_run" if not execute else "blocked",
            candidate_path=str(candidate_dir),
            source_type=decision.source_type,
            metadata={"argv": argv, "note": "qpos candidate import is intentionally not executed by default"},
            errors=[] if not execute else ["execute_qpos_clip_generation_not_enabled_in_mvp"],
        )

    def _diffusion_upper_body(self, candidate_dir: Path, request: MissingSkillRequest, decision: SourceDecision, execute: bool) -> CandidateResult:
        config_path = Path("configs/sources/diffusion_mdm_wave_real.yaml")
        metadata: Dict[str, Any] = {"config": str(config_path)}
        try:
            from middle_architecture.source_adapters.diffusion_motion import (
                DiffusionMotionAdapter,
                DiffusionSourceConfig,
            )

            adapter = DiffusionMotionAdapter(DiffusionSourceConfig.from_yaml(str(config_path)))
            gen_status = adapter.generate(execute=execute)
            status = str(gen_status.get("status", "dry_run"))
            metadata["generation_status"] = gen_status
        except Exception as exc:  # noqa: BLE001
            status = "blocked"
            metadata["generation_status"] = {"status": "blocked", "reason": str(exc)}
        self._record(
            candidate_dir,
            request,
            decision,
            {
                "dry_run": not execute,
                "model_name": "mdm",
                "retarget_method": "upper_body_wave_v1",
                **metadata,
            },
        )
        return CandidateResult(
            status=status if execute else "dry_run",
            candidate_path=str(candidate_dir),
            source_type=decision.source_type,
            metadata=metadata,
        )

    def _full_body(self, candidate_dir: Path, request: MissingSkillRequest, decision: SourceDecision, execute: bool) -> CandidateResult:
        metadata = {
            "status": "blocked",
            "reason": "full_body_diffusion_retargeting_not_in_final_scope",
            "next_step": "manual_retarget_or_future_full_body_pipeline",
        }
        self._record(
            candidate_dir,
            request,
            decision,
            {
                "dry_run": True,
                "model_name": "mdm",
                "retarget_method": "full_body_future_work",
                "pipeline_decision": metadata,
            },
        )
        return CandidateResult(
            status="blocked",
            candidate_path=str(candidate_dir),
            source_type=decision.source_type,
            metadata=metadata,
            errors=["full_body_diffusion_not_in_final_scope"],
        )

    def _manual_manifest(self, candidate_dir: Path, request: MissingSkillRequest, decision: SourceDecision) -> CandidateResult:
        self._record(
            candidate_dir,
            request,
            decision,
            {
                "dry_run": True,
                "model_name": None,
                "retarget_method": "manual_retarget_required",
                "todo": "human-in-the-loop retargeting required",
            },
        )
        return CandidateResult(
            status="blocked",
            candidate_path=str(candidate_dir),
            source_type=decision.source_type,
            errors=["manual_retarget_required"],
        )

    def _blocked(self, candidate_dir: Path, decision: SourceDecision, reason: str) -> CandidateResult:
        self.store.write_generation_record(
            candidate_dir,
            {
                "skill_id": candidate_dir.name,
                "source_type": decision.source_type.value,
                "prompt": "",
                "model_name": None,
                "retarget_method": None,
                "dry_run": True,
                "blocked_reason": reason,
            },
        )
        return CandidateResult(
            status="blocked",
            candidate_path=str(candidate_dir),
            source_type=decision.source_type,
            errors=[reason],
        )
