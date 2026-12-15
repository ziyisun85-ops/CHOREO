"""Asset onboarding orchestrator.

Pipeline: inspect -> classify -> synthesize metadata (LLM) -> [execute] convert
to a real Skill -> Validation Gate (real Tracker full-skill playback; stand
transition is advisory) -> register into the generated lane -> move the source file.

Dry-run (execute=False) stops after authoring the draft + report; it writes
nothing under assets/actions/skills/ or configs/ and does not move files.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

from source_adapter.onboarding.asset_inspector import inspect_asset
from source_adapter.onboarding.config_synthesizer import synthesize_config
from source_adapter.onboarding import intake
from source_adapter.motion_profile import populate_motion_profile
from source_adapter.semantic_enrichment import apply_semantic_enrichment
from task_plan.skill_registry import SkillRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class OnboardingResult:
    asset: str
    status: str  # drafted | registered | blocked | rejected | failed
    source_type: str
    skill_type: str
    action_category: str
    canonical_name: str
    candidate_path: Optional[str] = None
    library_root: Optional[str] = None
    library_entry: Optional[str] = None
    approval_record_path: Optional[str] = None
    failure_reason: Optional[str] = None
    moved_to: Optional[str] = None
    stages: List[Dict[str, Any]] = field(default_factory=list)
    inspection: Dict[str, Any] = field(default_factory=dict)
    config_draft: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class OnboardingAgent:
    def __init__(
        self,
        intake_dir: str | Path = "incoming_motions",
        repo_root: str | Path = REPO_ROOT,
        planner: Optional[Any] = None,
        pending_root: str | Path = "assets/actions/candidates/generated/pending",
        outputs_root: str | Path = "outputs/asset_onboarding",
        run_gmt_checks: bool = True,
        planner_visible: bool = False,
        smplx_body_model_path: str | Path | None = None,
        conversion_workers: int = 1,
        smplx_device: str = "cpu",
    ) -> None:
        self.intake_dir = Path(intake_dir)
        self.repo_root = Path(repo_root)
        self.planner = planner
        self.pending_root = Path(pending_root)
        self.outputs_root = Path(outputs_root)
        self.run_gmt_checks = bool(run_gmt_checks)
        self.planner_visible = bool(planner_visible)
        self.smplx_body_model_path = (
            Path(smplx_body_model_path).resolve()
            if smplx_body_model_path is not None
            else None
        )
        self.conversion_workers = int(conversion_workers)
        if not 1 <= self.conversion_workers <= 4:
            raise ValueError("conversion_workers must be between 1 and 4")
        self.smplx_device = str(smplx_device).lower()
        self._gmr_adapter = None
        self._gmr_adapter_lock = threading.Lock()
        self._candidate_write_lock = threading.Lock()

    def onboard_all(self, execute: bool = False) -> List[OnboardingResult]:
        return [self.onboard(p, execute=execute) for p in intake.discover(self.intake_dir, self.repo_root)]

    def onboard(
        self,
        path: str | Path,
        execute: bool = False,
        *,
        force: bool = False,
        preserve_source: bool = False,
    ) -> OnboardingResult:
        return self.finalize_onboarding(
            self.prepare_onboarding(
                path,
                execute=execute,
                force=force,
                preserve_source=preserve_source,
            )
        )

    def prepare_onboarding(
        self,
        path: str | Path,
        *,
        execute: bool,
        force: bool,
        preserve_source: bool,
    ) -> tuple[Path, OnboardingResult, Path | None, bool, bool]:
        """Convert one source; validation and registration stay serialized."""
        path = Path(path)
        stages: List[Dict[str, Any]] = []

        inspection = inspect_asset(path, motions_root=self.repo_root)
        stages.append({"stage": "inspect", "source_type": inspection.source_type,
                       "loadable_qpos": inspection.loadable_qpos})
        draft = synthesize_config(inspection, self.planner)
        stages.append({"stage": "synthesize_config", "authored_by": draft.authored_by,
                       "skill_type": draft.skill_type, "action_category": draft.action_category})

        result = OnboardingResult(
            asset=str(path),
            status="drafted",
            source_type=inspection.source_type,
            skill_type=draft.skill_type,
            action_category=draft.action_category,
            canonical_name=draft.canonical_name,
            stages=stages,
            inspection=inspection.to_dict(),
            config_draft=draft.to_dict(),
        )

        formal_entry = None if force else self._formal_entry(draft.canonical_name)
        if formal_entry is not None and not force:
            result.status = "reused"
            result.library_root = str(formal_entry.parent)
            result.library_entry = formal_entry.name
            stages.append({"stage": "reuse", "path": str(formal_entry)})
            return path, result, None, preserve_source, execute

        if not execute:
            return path, result, None, preserve_source, execute

        if not inspection.offline_convertible:
            result.status = "blocked"
            result.failure_reason = (
                f"no offline conversion path for source_type={inspection.source_type}"
            )
            stages.append({"stage": "convert", "status": "blocked",
                           "reason": result.failure_reason})
            return path, result, None, preserve_source, execute

        try:
            candidate_dir = self._convert(path, inspection, draft)
            result.candidate_path = str(candidate_dir)
            stages.append({"stage": "convert", "status": "exported",
                           "candidate_path": str(candidate_dir)})
        except Exception as exc:  # noqa: BLE001
            result.status = "failed"
            result.failure_reason = f"conversion_error:{type(exc).__name__}:{exc}"
            stages.append({"stage": "convert", "status": "failed",
                           "reason": result.failure_reason})
            return path, result, None, preserve_source, execute
        return path, result, candidate_dir, preserve_source, execute

    def finalize_onboarding(
        self,
        prepared: tuple[Path, OnboardingResult, Path | None, bool, bool],
    ) -> OnboardingResult:
        path, result, candidate_dir, preserve_source, execute = prepared
        stages = result.stages
        if candidate_dir is None:
            if result.status == "drafted" and not execute:
                intake.write_report(
                    self.outputs_root / result.canonical_name, result.to_dict()
                )
            elif result.status in {"blocked", "failed"}:
                result.moved_to = self._finish_source(
                    path, result, accepted=False, preserve=preserve_source
                )
            return result

        record = self._gate(candidate_dir, dry_run=True)
        result.approval_record_path = record.report_path
        stages.append({"stage": "validation_gate", "approved": bool(record.approved),
                       "checks": record.checks})
        if not record.approved:
            repaired = self._try_tracker_repairs(candidate_dir, record, stages)
            if repaired is not None:
                # Preserve the rejected original candidate before promoting the repair.
                self._gate(candidate_dir, dry_run=False)
                candidate_dir, record = repaired
                result.candidate_path = str(candidate_dir)
                result.approval_record_path = record.report_path
            else:
                record = self._gate(candidate_dir, dry_run=False)
        if not record.approved:
            result.status = "rejected"
            result.failure_reason = f"validation_gate_rejected:{record.checks}"
            result.moved_to = self._finish_source(path, result, accepted=False, preserve=preserve_source)
            return result

        # A real full-skill playback is sufficient; stand-transition remains audited.
        planner_visible = self.planner_visible or (
            record.checks.get("single_skill_rollout") == "pass"
        )
        token = self._register(record, planner_visible)
        result.library_root = str(token.approved_path.parent)
        result.library_entry = token.approved_path.name
        result.status = "registered"
        stages.append({"stage": "register", "approved_path": str(token.approved_path),
                       "planner_visible": record.planner_config_updated})
        result.moved_to = self._finish_source(path, result, accepted=True, preserve=preserve_source)
        return result

    def reprocess_skill(self, path: str | Path, *, execute: bool = True) -> OnboardingResult:
        """Revalidate one stored candidate/Skill through the same formal gate."""
        from source_adapter.skill import load_skill, save_skill
        from source_adapter.validation_gate.registry_writer import ApprovedSkillRegistrar

        source_dir = Path(path)
        motion = load_skill(str(source_dir.parent), source_dir.name)
        category = str(
            motion.semantic_metadata.get("action_category")
            or motion.semantic_metadata.get("semantic_label")
            or motion.role.skill_type
        )
        result = OnboardingResult(
            asset=str(source_dir),
            status="drafted",
            source_type=motion.source.type,
            skill_type=motion.role.skill_type,
            action_category=category,
            canonical_name=str(motion.action_id or motion.name),
            inspection={
                "source_type": motion.source.type,
                "representation": "g1_23dof_skill",
                "num_frames": motion.num_frames,
                "fps": motion.fps,
            },
        )
        if not execute:
            return result

        motion.source.metadata = dict(motion.source.metadata)
        motion.source.metadata["reprocessed_via_source_adapter"] = True
        candidate_dir = save_skill(motion, str(self.pending_root))
        result.candidate_path = str(candidate_dir)
        result.stages.append({"stage": "identify", "representation": "g1_23dof_skill"})
        result.stages.append({"stage": "stage", "candidate_path": str(candidate_dir)})
        record = self._gate(candidate_dir, dry_run=True)
        result.stages.append(
            {"stage": "validation_gate", "approved": record.approved, "checks": record.checks}
        )
        original_failed = not record.approved
        if original_failed:
            repaired = self._try_tracker_repairs(candidate_dir, record, result.stages)
            if repaired is not None:
                self._gate(candidate_dir, dry_run=False)
                candidate_dir, record = repaired
                result.candidate_path = str(candidate_dir)
            else:
                record = self._gate(candidate_dir, dry_run=False)

        production_root = (self.repo_root / "assets/actions/skills").resolve()
        is_production = source_dir.parent.resolve() == production_root
        registrar = ApprovedSkillRegistrar()
        if original_failed and is_production:
            count = registrar.mark_invalid(
                str(motion.asset_id or source_dir.name),
                "full_trajectory_source_adapter_revalidation_failed",
            )
            result.stages.append({"stage": "invalidate_false_admission", "sources": count})
        if not record.approved:
            result.status = "rejected"
            result.failure_reason = f"validation_gate_rejected:{record.checks}"
            result.approval_record_path = record.report_path
            return result

        planner_visible = record.checks.get("single_skill_rollout") == "pass"
        token = registrar.register(record, planner_visible=planner_visible)
        result.status = "registered"
        result.library_root = str(token.approved_path.parent)
        result.library_entry = token.approved_path.name
        result.approval_record_path = record.report_path
        result.stages.append(
            {
                "stage": "register",
                "approved_path": str(token.approved_path),
                "planner_visible": record.planner_config_updated,
            }
        )
        return result

    # ------------------------------------------------------------------
    def _formal_entry(self, action_id: str) -> Optional[Path]:
        registry_path = self.repo_root / "configs" / "skills.yaml"
        if not registry_path.is_file():
            return None
        registry = SkillRegistry.from_yaml(registry_path)
        if not registry.has(action_id):
            return None
        asset_id = registry.get(action_id).asset_id
        candidate = self.repo_root / "assets" / "actions" / "skills" / str(asset_id)
        return candidate if asset_id and (candidate / "metadata.yaml").is_file() else None

    def _adapter_for(self, source_type: str):
        if source_type == "motion_dataset":
            from source_adapter.qpos.lafan1_csv_clip import Lafan1CsvClipAdapter
            return Lafan1CsvClipAdapter(motions_root=str(self.repo_root))
        if source_type == "robot_qpos":
            from source_adapter.qpos.robot_qpos_clip import RobotQposClipAdapter
            return RobotQposClipAdapter(motions_root=str(self.repo_root))
        if source_type == "openhe_qpos":
            from source_adapter.qpos.robot_qpos_clip import RobotQposClipAdapter
            return RobotQposClipAdapter(motions_root=str(self.repo_root))
        from source_adapter.qpos.qpos_clip import QposClipAdapter
        return QposClipAdapter(motions_root=str(self.repo_root))

    def _amass_gmr_adapter(self):
        if self._gmr_adapter is not None:
            return self._gmr_adapter
        with self._gmr_adapter_lock:
            if self._gmr_adapter is None:
                from source_adapter.diffusion.gmr_retarget import GMRRetargetAdapter

                self._gmr_adapter = GMRRetargetAdapter(
                    repo_root=self.repo_root,
                    smplx_body_model_path=self.smplx_body_model_path,
                    worker_count=self.conversion_workers,
                    smplx_device=self.smplx_device,
                )
        return self._gmr_adapter

    def _convert(self, path: Path, inspection, draft) -> Path:
        from source_adapter.skill import (
            SkillRole,
            save_skill,
        )
        from task_plan.skill_registry import SkillSpec

        motion_file = str(path)
        if inspection.source_type == "openhe_qpos":
            from source_adapter.qpos.openhe_g1_onboardbench import normalize_openhe_clip

            normalized = normalize_openhe_clip(
                path,
                normalized_root=self.pending_root / "_openhe_normalized",
                normalized_name=draft.canonical_name,
            )
            if normalized.get("status") != "normalized":
                raise ValueError(normalized.get("failure_reason") or "OpenHE normalization failed")
            motion_file = str(normalized["normalized_path"])
        target_safe_state = "stand_ready" if draft.recovery_tag == "safe_reentry" else None
        role = SkillRole(
            skill_type=draft.skill_type,
            recovery_tag=draft.recovery_tag,
            target_safe_state=target_safe_state,
        )
        if inspection.source_type == "amass_smplx":
            converted = self._amass_gmr_adapter().retarget(
                source_motion=path,
                source_format="amass_smplx",
                skill_name=draft.canonical_name,
            )
            if converted["status"] != "ok":
                raise ValueError(
                    f"{converted['reason']}:{converted.get('diagnostics', {})}"
                )
            motion = converted["skill"]
            motion.role = role
        else:
            spec = SkillSpec(
                action_id=draft.canonical_name,
                motion_file=motion_file,
                fps=float(inspection.fps_hint or 30.0),
                description=draft.description,
            )
            motion = self._adapter_for(inspection.source_type).convert(spec, role)
        motion.tracking.recommended_tracker = draft.recommended_tracker
        motion.semantic_metadata.update({
            "description": draft.description,
            "semantic_label": draft.semantic_label,
            "aliases": list(draft.aliases),
            "action_category": draft.action_category,
            "onboarded_from": str(path),
            "config_authored_by": draft.authored_by,
            "coarse_label": inspection.coarse_label,
        })
        motion.source.metadata.update({
            "onboarding_agent": True,
            "coarse_label": inspection.coarse_label,
        })
        if inspection.source_type == "openhe_qpos":
            motion.source.original_asset = str(path)
            motion.source.adapter = "OpenHEG1JoblibAdapter+RobotQposClipAdapter"
        elif inspection.source_type == "amass_smplx":
            motion.source.original_asset = str(path)
        motion = populate_motion_profile(motion)
        motion = apply_semantic_enrichment(motion)
        motion.action_id = draft.canonical_name
        with self._candidate_write_lock:
            return save_skill(motion, str(self.pending_root))

    def _gate(self, candidate_dir: Path, *, dry_run: bool = False):
        from source_adapter.validation_gate.gate import ValidationGate

        gate = ValidationGate(
            gmt_config=str(self.repo_root / "configs" / "harness.yaml"),
            library_root=str(self.repo_root / "assets/actions/skills"),
            pending_root=self.pending_root,
            run_gmt_checks=self.run_gmt_checks,
        )
        return gate.admit(candidate_dir, dry_run=dry_run)

    def _register(self, record, planner_visible: bool):
        from source_adapter.validation_gate.registry_writer import ApprovedSkillRegistrar

        registrar = ApprovedSkillRegistrar()
        return registrar.register(record, planner_visible=planner_visible)

    def _try_tracker_repairs(self, candidate_dir: Path, record, stages):
        single = next(
            (
                check
                for check in record.details.get("checks", [])
                if check.get("name")
                in {"physical_reference", "physical_execution", "single_skill_rollout"}
                and check.get("status") == "fail"
            ),
            {},
        )
        evidence = " ".join(
            (
                str(single.get("detail") or ""),
                str((single.get("metrics") or {}).get("single_skill_reason") or ""),
            )
        ).lower()
        if single.get("status") != "fail" or not any(
            token in evidence
            for token in (
                "maje>",
                "foot_slip>",
                "joint_limit_violation_frame_ratio>",
                "fall",
                "early_termin",
                "no_real_tracker",
                "max_joint_",
                "max_root_",
                "reference dynamics",
            )
        ):
            return None
        from source_adapter.skill import load_skill, save_skill
        from source_adapter.trajectory_repair import REPAIR_PROFILES, repair_for_tracker

        motion = load_skill(str(candidate_dir.parent), candidate_dir.name)
        semantic_text = f"{motion.action_id or ''} {motion.name}".lower()
        profiles = (
            REPAIR_PROFILES[-2:] + REPAIR_PROFILES[:-2]
            if "sit" in semantic_text
            else REPAIR_PROFILES
        )
        for attempt, profile in enumerate(profiles, 1):
            repaired = repair_for_tracker(motion, profile)
            repaired_dir = save_skill(repaired, str(self.pending_root))
            repaired_record = self._gate(repaired_dir, dry_run=True)
            stages.append(
                {
                    "stage": "trajectory_repair",
                    "attempt": attempt,
                    "profile": profile,
                    "candidate_path": str(repaired_dir),
                    "approved": bool(repaired_record.approved),
                    "checks": repaired_record.checks,
                }
            )
            if repaired_record.approved:
                return repaired_dir, repaired_record
            self._gate(repaired_dir, dry_run=False)
        return None

    def _finish_source(
        self,
        path: Path,
        result: OnboardingResult,
        *,
        accepted: bool,
        preserve: bool,
    ) -> str:
        if preserve:
            report = intake.write_report(
                self.outputs_root / result.canonical_name,
                result.to_dict(),
            )
            return str(report.parent)
        target = (
            intake.mark_processed(path, self.intake_dir, result.to_dict())
            if accepted
            else intake.mark_rejected(path, self.intake_dir, result.to_dict())
        )
        return str(target)
