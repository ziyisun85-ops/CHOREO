"""Candidate generation dispatchers for missing CHOREO motion."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional

from source_adapter.generation.candidate_store import CandidateStore
from source_adapter.generation.missing_skill import MissingSkillRequest
from source_adapter.generation.source_selector import MotionSource, SourceDecision
from source_adapter.generation.verified_motion_registry import (
    VerifiedMotionRegistry,
)

# Diffusion outputs needing a human->G1 retargeter (gated on a supported profile).
_HUMAN_REPRESENTATIONS = {"human_joints", "smpl_or_body_params"}
# Raw formats with a real parser/conversion path in this repo.
_SUPPORTED_RAW_FORMATS = {
    "mdm_results_npy",
    "joint_positions_array",
    "robot_qpos_npz",
    "robot_qpos_npy",
}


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
    `assets/actions/candidates/generated/pending`, never into the live Skill library.
    """

    def __init__(
        self,
        candidate_root: str | Path = "assets/actions/candidates/generated/pending",
        source_config_dir: str | Path = "configs/sources",
        runtime_config_path: str | Path = "configs/harness.yaml",
        reuse_verified_motion: bool = True,
    ) -> None:
        self.store = CandidateStore(pending_root=candidate_root)
        self.source_config_dir = Path(source_config_dir)
        self.verified_registry = VerifiedMotionRegistry(config_path=runtime_config_path)
        self.reuse_verified_motion = bool(reuse_verified_motion)

    def generate(
        self,
        request: MissingSkillRequest,
        decision: SourceDecision,
        execute: bool = False,
    ) -> CandidateResult:
        skill_id = request.canonical_skill or request.intent.replace(" ", "_")
        candidate_dir = self.store.new_candidate_dir(skill_id)
        try:
            registry_candidate = self._verified_motion_registry_candidate(
                candidate_dir, request, decision, execute=execute
            )
            if registry_candidate is not None:
                return registry_candidate
            if decision.source_type == MotionSource.FUTURE_RL:
                return self._blocked(candidate_dir, decision, "future_rl_interface_only")
            if decision.source_type == MotionSource.RL_COMMAND:
                return self._rl_command(candidate_dir, request, decision, execute=execute)
            if decision.source_type == MotionSource.MANUAL_RETARGET:
                return self._manual_manifest(candidate_dir, request, decision)
            if decision.source_type in (
                MotionSource.DIFFUSION_FULL_BODY,
                MotionSource.DIFFUSION_UPPER_BODY,
                MotionSource.TEXT_MOTION,
            ):
                return self._diffusion(candidate_dir, request, decision, execute=execute)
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

    def _verified_motion_registry_candidate(
        self,
        candidate_dir: Path,
        request: MissingSkillRequest,
        decision: SourceDecision,
        *,
        execute: bool,
    ) -> Optional[CandidateResult]:
        if not execute or not self.reuse_verified_motion:
            return None
        selections = self.verified_registry.resolve_candidates(request)
        if not selections:
            return None
        selection = selections[0]
        output = self.verified_registry.materialize(
            selection,
            candidate_dir=candidate_dir,
            requested_skill_name=request.canonical_skill or selection.action_id,
        )
        provenance = selection.to_provenance(materialized_artifact_path=str(output))
        self._record(
            candidate_dir,
            request,
            decision,
            {
                "dry_run": False,
                "model_name": "mdm",
                "retarget_method": selection.retarget_profile,
                "selection_source": "verified_motion_registry",
                "runtime_selection": provenance,
            },
        )
        return CandidateResult(
            status="generated",
            candidate_path=str(candidate_dir),
            source_type=decision.source_type,
            metadata={
                "selection_source": "verified_motion_registry",
                "runtime_selection": provenance,
                "selected_asset_id": selection.asset_id,
                "candidate_asset_ids": [item.asset_id for item in selections],
                "library_entry": output.name,
            },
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
            "scripts/convert_qpos_clips_to_skill.py",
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

    def _diffusion(self, candidate_dir: Path, request: MissingSkillRequest, decision: SourceDecision, execute: bool) -> CandidateResult:
        """Generate from the diffusion source the selector chose (no hardcoding).

        Honest blocked: a missing source_config, an unloadable config, an
        unsupported retarget_profile (human outputs), or an unsupported
        raw_output_format all return a structured blocked result before any
        generation runs.
        """
        config_path = (decision.metadata or {}).get("source_config")
        if not config_path:
            return self._blocked(candidate_dir, decision, "no_diffusion_source_config_selected")
        try:
            from source_adapter.diffusion.diffusion_motion import (
                DiffusionMotionAdapter,
                DiffusionSourceConfig,
            )

            config = DiffusionSourceConfig.from_yaml(str(config_path))
            if decision.source_type == MotionSource.TEXT_MOTION:
                config.skill_name = request.canonical_skill or config.skill_name
                config.skill_export_path = str(Path(config.skill_export_path).parent / config.skill_name)
            adapter = DiffusionMotionAdapter(config)
        except Exception as exc:  # noqa: BLE001
            return self._blocked(candidate_dir, decision, f"source_config_load_failed:{exc}")

        rep = config.output_representation
        if rep in _HUMAN_REPRESENTATIONS and config.retarget_profile not in adapter.supported_retarget_profiles:
            return self._blocked(candidate_dir, decision, f"retarget_profile_unsupported:{config.retarget_profile}")
        if rep == "unknown" or config.raw_output_format not in _SUPPORTED_RAW_FORMATS:
            return self._blocked(candidate_dir, decision, f"raw_output_format_unsupported:{config.raw_output_format}")

        overrides = {
            "prompt": request.intent or config.prompt,
            "seed": str(request.seed),
            "output_dir": str(Path(candidate_dir) / "raw"),
            "duration": str(
                request.requested_duration_s
                or request.max_duration_s
                or (config.raw.get("generation") or {}).get("default_duration_s")
                or ""
            ),
            "cycle_count": str(request.cycle_count or ""),
            "target_angle_deg": str(request.target_angle_deg or ""),
        }
        metadata: Dict[str, Any] = {
            "config": str(config_path),
            "representation": rep,
            "retarget_profile": config.retarget_profile,
        }
        try:
            gen_status = adapter.generate(execute=execute, overrides=overrides)
            status = str(gen_status.get("status", "dry_run"))
            metadata["generation_status"] = gen_status
        except Exception as exc:  # noqa: BLE001
            status = "blocked"
            metadata["generation_status"] = {"status": "blocked", "reason": str(exc)}
        if execute and status == "ran":
            raw_path = self._generated_output_path(
                raw_output_dir=str(gen_status.get("raw_output_dir") or ""),
                raw_output_format=config.raw_output_format,
            )
            if raw_path is None or not raw_path.exists():
                status = "blocked"
                metadata["conversion_status"] = {
                    "status": "blocked",
                    "reason": f"generated_output_missing:{raw_path}",
                }
            else:
                conversion_status = adapter.convert_file(
                    str(raw_path),
                    library_root=str(candidate_dir),
                    status_dir=str(candidate_dir),
                    tracker_audit=False,
                )
                status = str(conversion_status.get("status", "failed"))
                metadata["conversion_status"] = conversion_status
        self._record(
            candidate_dir,
            request,
            decision,
            {
                "dry_run": not execute,
                "model_name": config.model_name,
                "retarget_method": config.retarget_profile,
                **metadata,
            },
        )
        return CandidateResult(
            status=status if execute else "dry_run",
            candidate_path=str(candidate_dir),
            source_type=decision.source_type,
            metadata=metadata,
            errors=[] if status in {"dry_run", "converted", "ran"} else [
                str(
                    (metadata.get("conversion_status") or {}).get("reason")
                    or (metadata.get("generation_status") or {}).get("reason")
                    or status
                )
            ],
        )

    def _rl_command(
        self,
        candidate_dir: Path,
        request: MissingSkillRequest,
        decision: SourceDecision,
        *,
        execute: bool,
    ) -> CandidateResult:
        config_path = str((decision.metadata or {}).get("source_config") or "")
        if not config_path:
            return self._blocked(candidate_dir, decision, "no_rl_source_config_selected")
        from source_adapter.rl.rl_policy_rollout import RLRolloutSourceConfig

        rollout_config = RLRolloutSourceConfig.from_yaml(config_path)
        retarget_method = (
            "g1_29_to_gmt_g1_23_joint_projection"
            if rollout_config.joint_order == "g1_29"
            else "g1_12_to_gmt_g1_23_joint_map"
        )
        request_path = candidate_dir / "generation_request.json"
        request_path.write_text(json.dumps(request.to_dict(), indent=2), encoding="utf-8")
        argv = [
            sys.executable,
            "scripts/rollout_rl_policy_to_skill.py",
            "--config",
            config_path,
            "--output",
            str(candidate_dir),
            "--request-json",
            str(request_path),
            "--seed",
            str(request.seed),
        ]
        self._record(
            candidate_dir,
            request,
            decision,
            {
                "dry_run": not execute,
                "model_name": (decision.metadata or {}).get("generator_id"),
                "retarget_method": retarget_method,
                "argv": argv,
            },
        )
        if not execute:
            return CandidateResult(
                status="dry_run",
                candidate_path=str(candidate_dir),
                source_type=decision.source_type,
                metadata={"argv": argv},
            )
        proc = subprocess.run(argv, cwd=Path.cwd(), capture_output=True, text=True)
        exported = [
            line.split("=", 1)[1].strip()
            for line in (proc.stdout or "").splitlines()
            if line.startswith("EXPORTED_SKILL_PATH=")
        ]
        entries = []
        if len(exported) == 1:
            entry = Path(exported[0])
            if not entry.is_absolute():
                entry = Path.cwd() / entry
            try:
                inside_candidate = entry.resolve().parent == candidate_dir.resolve()
            except OSError:
                inside_candidate = False
            if inside_candidate and (entry / "metadata.yaml").is_file():
                entries = [entry]
        if proc.returncode or len(entries) != 1:
            reason = (
                f"rl_rollout_failed:returncode={proc.returncode}:entries={len(entries)}:"
                f"{(proc.stderr or proc.stdout or '')[-1000:]}"
            )
            return CandidateResult(
                status="failed",
                candidate_path=str(candidate_dir),
                source_type=decision.source_type,
                metadata={"argv": argv, "stdout_tail": (proc.stdout or "")[-2000:]},
                errors=[reason],
            )
        return CandidateResult(
            status="ran",
            candidate_path=str(candidate_dir),
            source_type=decision.source_type,
            metadata={"argv": argv, "library_entry": entries[0].name},
        )

    @staticmethod
    def _generated_output_path(
        *,
        raw_output_dir: str,
        raw_output_format: str,
    ) -> Optional[Path]:
        if not raw_output_dir:
            return None
        root = Path(raw_output_dir)
        if raw_output_format == "mdm_results_npy":
            return root / "results.npy"
        if raw_output_format == "joint_positions_array":
            hits = sorted(root.glob("*.npy"))
            return hits[0] if len(hits) == 1 else None
        if raw_output_format == "robot_qpos_npz":
            hits = sorted(root.glob("*.npz"))
            return hits[0] if len(hits) == 1 else None
        if raw_output_format == "robot_qpos_npy":
            hits = sorted(root.glob("*.npy"))
            return hits[0] if len(hits) == 1 else None
        return None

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
