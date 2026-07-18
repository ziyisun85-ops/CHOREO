"""Asset onboarding orchestrator.

Pipeline: inspect -> classify -> synthesize metadata (LLM) -> [execute] convert
to a real Skill -> Validation Gate (real GMT single-skill + stand->skill->
stand) -> register into the generated lane -> move the source file out of intake.

Dry-run (execute=False) stops after authoring the draft + report; it writes
nothing under assets/actions/skills/ or configs/ and does not move files.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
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
    ) -> None:
        self.intake_dir = Path(intake_dir)
        self.repo_root = Path(repo_root)
        self.planner = planner
        self.pending_root = Path(pending_root)
        self.outputs_root = Path(outputs_root)
        self.run_gmt_checks = bool(run_gmt_checks)
        self.planner_visible = bool(planner_visible)

    def onboard_all(self, execute: bool = False) -> List[OnboardingResult]:
        return [self.onboard(p, execute=execute) for p in intake.discover(self.intake_dir, self.repo_root)]

    def onboard(self, path: str | Path, execute: bool = False) -> OnboardingResult:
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

        formal_entry = self._formal_entry(draft.canonical_name)
        if formal_entry is not None:
            result.status = "reused"
            result.library_root = str(formal_entry.parent)
            result.library_entry = formal_entry.name
            stages.append({"stage": "reuse", "path": str(formal_entry)})
            return result

        if not execute:
            intake.write_report(self.outputs_root / draft.canonical_name, result.to_dict())
            return result

        if not inspection.offline_convertible:
            result.status = "blocked"
            result.failure_reason = (
                f"no offline conversion path for source_type={inspection.source_type}"
            )
            stages.append({"stage": "convert", "status": "blocked",
                           "reason": result.failure_reason})
            result.moved_to = str(intake.mark_rejected(path, self.intake_dir, result.to_dict()))
            return result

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
            result.moved_to = str(intake.mark_rejected(path, self.intake_dir, result.to_dict()))
            return result

        record = self._gate(candidate_dir)
        result.approval_record_path = record.report_path
        stages.append({"stage": "validation_gate", "approved": bool(record.approved),
                       "checks": record.checks})
        if not record.approved:
            result.status = "rejected"
            result.failure_reason = f"validation_gate_rejected:{record.checks}"
            # the gate already quarantines the candidate dir; move the source file too.
            result.moved_to = str(intake.mark_rejected(path, self.intake_dir, result.to_dict()))
            return result

        # Planner-visible only when the skill passed stand->skill->stand in the gate
        # (or explicitly forced via the constructor flag).
        planner_visible = self.planner_visible or (
            record.checks.get("stand_skill_stand") == "pass"
        )
        token = self._register(record, planner_visible)
        result.library_root = str(token.approved_path.parent)
        result.library_entry = token.approved_path.name
        result.status = "registered"
        stages.append({"stage": "register", "approved_path": str(token.approved_path),
                       "planner_visible": planner_visible})
        result.moved_to = str(intake.mark_processed(path, self.intake_dir, result.to_dict()))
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
        from source_adapter.qpos.qpos_clip import QposClipAdapter
        return QposClipAdapter(motions_root=str(self.repo_root))

    def _convert(self, path: Path, inspection, draft) -> Path:
        from source_adapter.skill import (
            SkillRole,
            save_skill,
        )
        from task_plan.skill_registry import SkillSpec

        spec = SkillSpec(
            action_id=draft.canonical_name,
            motion_file=str(path),
            fps=float(inspection.fps_hint or 30.0),
            description=draft.description,
        )
        target_safe_state = "stand_ready" if draft.recovery_tag == "safe_reentry" else None
        role = SkillRole(
            skill_type=draft.skill_type,
            recovery_tag=draft.recovery_tag,
            target_safe_state=target_safe_state,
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
        motion = populate_motion_profile(motion)
        motion = apply_semantic_enrichment(motion)
        motion.action_id = draft.canonical_name
        return save_skill(motion, str(self.pending_root))

    def _gate(self, candidate_dir: Path):
        from source_adapter.validation_gate.gate import ValidationGate

        gate = ValidationGate(
            gmt_config=str(self.repo_root / "configs" / "harness.yaml"),
            library_root=str(self.repo_root / "assets/actions/skills"),
            pending_root=self.pending_root,
            run_gmt_checks=self.run_gmt_checks,
        )
        return gate.admit(candidate_dir)

    def _register(self, record, planner_visible: bool):
        from source_adapter.validation_gate.registry_writer import ApprovedSkillRegistrar

        registrar = ApprovedSkillRegistrar()
        return registrar.register(record, planner_visible=planner_visible)
