"""Controlled promotion of runtime-valid native G1 qpos assets."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional

import yaml

from source_adapter.generation.candidate_generator import CandidateGenerator
from source_adapter.generation.dynamic_generator import DynamicSkillGenerator
from source_adapter.generation.missing_skill import (
    GenerationConstraints,
    MissingSkillRequest,
    TaskContext,
)
from source_adapter.generation.source_selector import RuleBasedSourceSelector
from source_adapter.generation.tracker_audit import gmt_tracker_audit
from source_adapter.motion_profile import populate_motion_profile
from source_adapter.semantic_enrichment import apply_semantic_enrichment
from source_adapter.skill import load_skill, save_skill
from source_adapter.qpos.g1_qpos_admission import (
    AdmissionStatus,
    G1QposAdmissionReport,
    StatusHistoryEntry,
    load_admission_report,
)
from source_adapter.validation_gate.approval_record import ApprovalRecord
from source_adapter.validation_gate.registry_writer import ApprovedSkillRegistrar


class ReviewSemanticType(str, Enum):
    SKILL = "skill"
    BRIDGE = "bridge"
    RECOVERY = "recovery"


@dataclass
class PromotionReviewSpec:
    asset_id: str
    action_id: str
    display_name: str
    semantic_type: ReviewSemanticType
    aliases: List[str]
    description: str
    reviewer_note: str
    source_hash: Optional[str] = None
    source_reference: Optional[str] = None
    side: Optional[str] = None
    direction: Optional[str] = None
    entry_metadata: Dict[str, Any] = field(default_factory=dict)
    exit_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["semantic_type"] = self.semantic_type.value
        return raw


@dataclass
class G1QposPromotionReport:
    asset_id: str
    action_id: str
    approved_asset_path: str
    review_spec_path: str
    pending_asset_path: str
    pending_report_path: str
    registry_config_path: str
    registry_path: str
    current_status: AdmissionStatus
    status_history: List[StatusHistoryEntry]
    review: PromotionReviewSpec
    registry_entry: Dict[str, Any]
    callable_config_path: Optional[str] = None
    planner_config_path: Optional[str] = None
    promotion_report_path: Optional[str] = None
    retrieval_validation: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["current_status"] = self.current_status.value
        payload["review"] = self.review.to_dict()
        return payload

    def write(self, output_dir: str | Path) -> Path:
        target_dir = Path(output_dir) / self.asset_id
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / "promotion_report.json"
        self.promotion_report_path = str(target)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


def _repo_root() -> Path:
    return Path.cwd()


def _load_spec(path: str | Path) -> Dict[str, Any]:
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    if target.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text) or {}


def _default_registry_payload() -> Dict[str, Any]:
    return {
        "registry_version": "verified_motion_candidate_registry_v1",
        "source_benchmark": "",
        "full_clip_candidates": [],
        "verified_subclip_candidates": [],
        "remaining_failures_by_family": {},
    }


def _safe_action_id(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("review spec action_id is required")
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in raw.lower())
    safe = safe.strip("_")
    if safe != raw:
        raise ValueError(f"action_id must already be normalized; got {raw!r}")
    return safe


def _resolve_report_path(pending_asset_dir: Path, explicit: Optional[str | Path]) -> Path:
    if explicit is not None:
        return Path(explicit)
    return _repo_root() / "outputs" / "g1_qpos_validation" / pending_asset_dir.name / "admission_report.json"


def _load_review_spec(review_spec_path: str | Path) -> PromotionReviewSpec:
    payload = _load_spec(review_spec_path)
    if not isinstance(payload, dict):
        raise ValueError("review spec must be a mapping")
    missing = [
        key
        for key in ("asset_id", "action_id", "display_name", "semantic_type", "aliases", "description", "reviewer_note")
        if payload.get(key) in (None, "")
    ]
    if missing:
        raise ValueError(f"review spec missing required fields: {', '.join(missing)}")
    if not payload.get("source_hash") and not payload.get("source_reference"):
        raise ValueError("review spec must include source_hash or source_reference")
    aliases = payload.get("aliases")
    if not isinstance(aliases, list) or not aliases:
        raise ValueError("review spec aliases must be a non-empty list")
    action_id = _safe_action_id(str(payload["action_id"]))
    return PromotionReviewSpec(
        asset_id=str(payload["asset_id"]),
        action_id=action_id,
        display_name=str(payload["display_name"]),
        semantic_type=ReviewSemanticType(str(payload["semantic_type"])),
        aliases=[str(item) for item in aliases],
        description=str(payload["description"]),
        reviewer_note=str(payload["reviewer_note"]),
        source_hash=(str(payload["source_hash"]).strip() if payload.get("source_hash") else None),
        source_reference=(str(payload["source_reference"]).strip() if payload.get("source_reference") else None),
        side=(str(payload["side"]).strip() if payload.get("side") else None),
        direction=(str(payload["direction"]).strip() if payload.get("direction") else None),
        entry_metadata=dict(payload.get("entry_metadata") or {}),
        exit_metadata=dict(payload.get("exit_metadata") or {}),
    )


def _load_registry_config(config_path: str | Path) -> Dict[str, Any]:
    target = Path(config_path)
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    block = data.get("verified_motion_registry") or {}
    if not isinstance(block, dict):
        raise ValueError(f"{target}: verified_motion_registry must be a mapping")
    if not block.get("registry_path"):
        raise ValueError(f"{target}: verified_motion_registry.registry_path is required")
    return block


def _resolve_registry_path(config_path: str | Path, block: Dict[str, Any]) -> Path:
    raw = str(block.get("registry_path") or "").strip()
    path = Path(raw)
    if path.is_absolute():
        return path
    direct = (_repo_root() / path)
    if direct.exists():
        return direct
    return (Path(config_path).parent / path).resolve()


def _load_registry(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return _default_registry_payload()
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: registry payload must be an object")
    for key, default in _default_registry_payload().items():
        payload.setdefault(key, default if not isinstance(default, list) else list(default))
    return payload


def _registry_matches(payload: Dict[str, Any], action_id: str) -> List[Dict[str, Any]]:
    matches: List[Dict[str, Any]] = []
    for key in ("full_clip_candidates", "verified_subclip_candidates"):
        for item in payload.get(key) or []:
            if str((item or {}).get("action_id", "")).strip() == action_id:
                matches.append(item)
    return matches


def _registry_matches_asset(payload: Dict[str, Any], asset_id: str) -> List[Dict[str, Any]]:
    matches: List[Dict[str, Any]] = []
    for key in ("full_clip_candidates", "verified_subclip_candidates"):
        for item in payload.get(key) or []:
            if str((item or {}).get("asset_id", "")).strip() == asset_id:
                matches.append(item)
    return matches


def _strip_registry_asset(payload: Dict[str, Any], asset_id: str) -> None:
    for key in ("full_clip_candidates", "verified_subclip_candidates"):
        payload[key] = [
            item for item in (payload.get(key) or [])
            if str((item or {}).get("asset_id", "")).strip() != asset_id
        ]


def _assert_source_match(report: G1QposAdmissionReport, review: PromotionReviewSpec) -> None:
    if review.source_hash and review.source_hash != report.source_hash:
        raise ValueError(
            f"source hash mismatch: review={review.source_hash} report={report.source_hash}"
        )
    if review.source_reference:
        review_ref = str(Path(review.source_reference))
        report_ref = str(Path(report.source_path))
        if review_ref != report_ref and Path(review_ref).name != Path(report_ref).name:
            raise ValueError(
                f"source reference mismatch: review={review.source_reference} report={report.source_path}"
            )


def _clone_for_approval(
    *,
    pending_asset_dir: Path,
    review: PromotionReviewSpec,
    report: G1QposAdmissionReport,
    staging_root: Path,
    review_spec_path: Path,
    report_path: Path,
    human_semantic: Optional[Dict[str, Any]] = None,
    extra_semantic_metadata: Optional[Dict[str, Any]] = None,
    extra_source_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    motion = load_skill(str(pending_asset_dir.parent), pending_asset_dir.name)
    motion.name = review.asset_id
    motion.schema_version = 2
    motion.asset_id = review.asset_id
    motion.action_id = review.action_id
    promotion_meta = {
        "asset_id": review.asset_id,
        "action_id": review.action_id,
        "display_name": review.display_name,
        "semantic_type": review.semantic_type.value,
        "aliases": list(review.aliases),
        "description": review.description,
        "reviewer_note": review.reviewer_note,
        "source_hash": report.source_hash,
        "source_reference": review.source_reference or report.source_path,
        "side": review.side,
        "direction": review.direction,
        "entry_metadata": dict(review.entry_metadata),
        "exit_metadata": dict(review.exit_metadata),
        "pending_asset_path": str(pending_asset_dir),
        "pending_report_path": str(report_path),
    }
    motion.semantic_metadata.update(
        {
            "asset_id": review.asset_id,
            "action_id": review.action_id,
            "display_name": review.display_name,
            "semantic_type": review.semantic_type.value,
            "aliases": list(review.aliases),
            "description": review.description,
            "reviewer_note": review.reviewer_note,
            "side": review.side,
            "direction": review.direction,
            "entry_metadata": dict(review.entry_metadata),
            "exit_metadata": dict(review.exit_metadata),
            "promotion": promotion_meta,
            "admission_status": AdmissionStatus.SEMANTIC_VERIFIED.value,
        }
    )
    if extra_semantic_metadata:
        motion.semantic_metadata.update(dict(extra_semantic_metadata))
    motion.source.metadata = {
        **dict(motion.source.metadata or {}),
        "promotion": promotion_meta,
        "runtime_metrics": dict(report.validation_metrics or {}),
        "admission_history": [asdict(item) for item in report.status_history],
    }
    if extra_source_metadata:
        motion.source.metadata.update(dict(extra_source_metadata))
    motion.tracker_audit = {
        "gmt_g1": {
            "status": report.current_status.value,
            "source": "g1_qpos_promotion",
            "runtime_metrics": dict(report.validation_metrics or {}),
        }
    }
    motion = populate_motion_profile(motion)
    motion = apply_semantic_enrichment(motion, human_semantic=human_semantic)
    saved = save_skill(motion, str(staging_root))
    shutil.copy2(review_spec_path, saved / f"review_spec{review_spec_path.suffix.lower() or '.yaml'}")
    shutil.copy2(report_path, saved / "admission_report.json")
    return saved


def _build_registry_entry(
    *,
    approved_asset_path: Path,
    review: PromotionReviewSpec,
    report: G1QposAdmissionReport,
    motion,
    registry_entry_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    entry = {
        "candidate_type": "full_clip",
        "candidate_status": "full_clip_pass",
        "action_id": review.action_id,
        "prompt": review.description,
        "seed": 0,
        "raw_motion_hash": report.source_hash,
        "mdm_checkpoint": "native_g1_qpos",
        "source_config": str(approved_asset_path / f"review_spec.yaml"),
        "gmr_revision": "native_g1_qpos",
        "retarget_profile": "native_g1_qpos",
        "resolved_adapter": str(motion.source.adapter or "RobotQposParser+RobotMotionNormalizer+G1QposAdmission"),
        "resolved_adapter_class": "G1QposPromotion",
        "resolved_adapter_module": "source_adapter.qpos.g1_qpos_promotion",
        "retarget_backend": "native_g1_qpos",
        "provenance_ok": True,
        "tracker": str(motion.tracking.primary_tracker or "gmt_g1"),
        "audit_status": "tracked",
        "verified_frame_range": f"[0, {motion.num_frames})",
        "fps": float(motion.fps),
        "artifact_path": str(approved_asset_path),
        "display_name": review.display_name,
        "semantic_type": review.semantic_type.value,
        "asset_id": review.asset_id,
        "library_entry": review.asset_id,
    }
    if registry_entry_overrides:
        entry.update(dict(registry_entry_overrides))
    return entry


def _write_registry(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _update_admission_for_promotion(report: G1QposAdmissionReport) -> None:
    if report.current_status != AdmissionStatus.RUNTIME_VALID:
        raise ValueError(
            f"pending admission report must have current_status=runtime_valid, got {report.current_status.value}"
        )
    report.append_status(AdmissionStatus.SEMANTIC_VERIFIED)
    report.append_status(AdmissionStatus.REGISTRY_ADMITTED)
    if report.report_path:
        Path(report.report_path).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")


def _validate_candidate_resolution(
    *,
    registry_config_path: Path,
    output_dir: Path,
    review: PromotionReviewSpec,
) -> Dict[str, Any]:
    request = MissingSkillRequest(
        intent=review.description or review.display_name,
        canonical_skill=review.action_id,
        params={},
        task_context=TaskContext(previous_skill="stable_stand_bridge", next_skill="stable_stand_bridge"),
        constraints=GenerationConstraints(must_return_to_stand=True),
        action_category="locomotion",
        motion_semantics=review.action_id,
        semantic_category="locomotion",
        complete_event=True,
    )
    selector = RuleBasedSourceSelector(
        source_config_dir=_repo_root() / "configs" / "sources",
        planner_skills_config=_repo_root() / "configs" / "skills.yaml",
    )
    generator = CandidateGenerator(
        candidate_root=output_dir / "candidate_validation",
        runtime_config_path=registry_config_path,
    )
    dynamic = DynamicSkillGenerator(
        candidate_generator=generator,
        tracker_auditor=lambda library_root, entry: gmt_tracker_audit(
            library_root,
            entry,
            repo_root=_repo_root(),
            skill=review.action_id,
            source_type="manual_clip",
            fps=30.0,
        ),
    )
    result = dynamic.generate_and_audit(request, selector.select(request), execute=True)
    if result.status != "inserted":
        raise ValueError(f"retrieval validation failed: {result.to_dict()}")
    return result.to_dict()


def promote_g1_qpos_asset(
    *,
    pending_asset_dir: str | Path,
    review_spec_path: str | Path,
    approved_root: str | Path,
    registry_config_path: str | Path,
    output_dir: str | Path = "outputs/g1_qpos_promotion",
    report_path: Optional[str | Path] = None,
    callable_config_path: str | Path = "configs/skills.yaml",
    planner_config_path: str | Path = "configs/skills.yaml",
    allow_action_id_reuse: bool = False,
    validate_retrieval: bool = False,
    planner_visible: bool = False,
    human_semantic: Optional[Dict[str, Any]] = None,
    extra_semantic_metadata: Optional[Dict[str, Any]] = None,
    extra_source_metadata: Optional[Dict[str, Any]] = None,
    registry_entry_overrides: Optional[Dict[str, Any]] = None,
) -> G1QposPromotionReport:
    pending_dir = Path(pending_asset_dir)
    if not pending_dir.exists():
        raise ValueError(f"pending asset does not exist: {pending_dir}")
    review_path = Path(review_spec_path)
    if not review_path.exists():
        raise ValueError(f"review spec does not exist: {review_path}")
    approval_report_path = _resolve_report_path(pending_dir, report_path)
    if not approval_report_path.exists():
        raise ValueError(f"pending report does not exist: {approval_report_path}")

    review = _load_review_spec(review_path)
    report = load_admission_report(approval_report_path)
    if report.current_status != AdmissionStatus.RUNTIME_VALID:
        raise ValueError(
            f"pending admission report must have current_status=runtime_valid, got {report.current_status.value}"
        )
    if review.asset_id != pending_dir.name or review.asset_id != report.asset_id:
        raise ValueError(
            f"asset_id mismatch: review={review.asset_id} pending={pending_dir.name} report={report.asset_id}"
        )
    _assert_source_match(report, review)

    motion = load_skill(str(pending_dir.parent), pending_dir.name)
    if report.pending_skill_path and Path(report.pending_skill_path).name != pending_dir.name:
        raise ValueError(
            f"pending report points at a different Skill: {report.pending_skill_path}"
        )

    registry_block = _load_registry_config(registry_config_path)
    registry_path = _resolve_registry_path(registry_config_path, registry_block)
    registry_payload = _load_registry(registry_path)
    existing = _registry_matches(registry_payload, review.action_id)
    existing_asset = _registry_matches_asset(registry_payload, review.asset_id)
    if existing_asset and not allow_action_id_reuse:
        raise ValueError(f"asset_id already exists in verified registry: {review.asset_id}")
    if existing_asset and allow_action_id_reuse:
        _strip_registry_asset(registry_payload, review.asset_id)

    approved_target = Path(approved_root) / review.asset_id
    if approved_target.exists() and not allow_action_id_reuse:
        raise ValueError(f"approved asset already exists: {approved_target}")
    if approved_target.exists() and allow_action_id_reuse:
        # ponytail: explicit override replaces the previous approved action_id in place;
        # archive/versions can be added later if overwrites become a real workflow.
        shutil.rmtree(approved_target)

    staging_root = Path(tempfile.mkdtemp(prefix="g1_qpos_promotion_"))
    try:
        staged_asset = _clone_for_approval(
            pending_asset_dir=pending_dir,
            review=review,
            report=report,
            staging_root=staging_root,
            review_spec_path=review_path,
            report_path=approval_report_path,
            human_semantic=human_semantic,
            extra_semantic_metadata=extra_semantic_metadata,
            extra_source_metadata=extra_source_metadata,
        )
        promotion_output_dir = Path(output_dir)
        intended_report_path = promotion_output_dir / review.asset_id / "promotion_report.json"
        approval = ApprovalRecord(
            skill_id=review.action_id,
            library_entry=review.asset_id,
            candidate_path=str(staged_asset),
            checks={
                "pending_report": "passed",
                "runtime_status": report.current_status.value,
                "skill_payload": "valid",
                "review_spec": "valid",
                "source_match": "passed",
                "action_id": "shared" if existing else "unique",
            },
            approved=True,
            report_path=str(intended_report_path),
            details={"asset_id": review.asset_id, "review": review.to_dict()},
        )
        registrar = ApprovedSkillRegistrar(
            approved_root=approved_root,
            callable_config=callable_config_path,
            planner_config=planner_config_path,
        )
        registrar.register(approval, planner_visible=planner_visible)
        approved_asset_path = Path(approval.approved_library_path or approved_target)

        normalized_review_name = f"review_spec{review_path.suffix.lower() or '.yaml'}"
        if normalized_review_name != "review_spec.yaml":
            shutil.copy2(approved_asset_path / normalized_review_name, approved_asset_path / "review_spec.yaml")

        approved_motion = load_skill(str(approved_asset_path.parent), approved_asset_path.name)
        registry_entry = _build_registry_entry(
            approved_asset_path=approved_asset_path,
            review=review,
            report=report,
            motion=approved_motion,
            registry_entry_overrides=registry_entry_overrides,
        )
        registry_payload.setdefault("full_clip_candidates", [])
        registry_payload["full_clip_candidates"].append(registry_entry)
        registry_payload["full_clip_candidates"] = sorted(
            registry_payload["full_clip_candidates"],
            key=lambda item: (
                str(item.get("action_id", "")),
                str(item.get("asset_id", "")),
            ),
        )
        _write_registry(registry_path, registry_payload)

        _update_admission_for_promotion(report)
        approved_motion.semantic_metadata["admission_status"] = AdmissionStatus.REGISTRY_ADMITTED.value
        approved_motion.semantic_metadata.setdefault("promotion", {})
        approved_motion.semantic_metadata["promotion"]["registry_path"] = str(registry_path)
        approved_motion.source.metadata.setdefault("promotion", {})
        approved_motion.source.metadata["promotion"]["registry_path"] = str(registry_path)
        save_skill(approved_motion, str(approved_asset_path.parent))
        shutil.copy2(approval_report_path, approved_asset_path / "admission_report.json")

        promotion = G1QposPromotionReport(
            asset_id=review.asset_id,
            action_id=review.action_id,
            approved_asset_path=str(approved_asset_path),
            review_spec_path=str(review_path),
            pending_asset_path=str(pending_dir),
            pending_report_path=str(approval_report_path),
            registry_config_path=str(registry_config_path),
            registry_path=str(registry_path),
            current_status=AdmissionStatus.REGISTRY_ADMITTED,
            status_history=list(report.status_history),
            review=review,
            registry_entry=registry_entry,
            callable_config_path=str(callable_config_path),
            planner_config_path=str(planner_config_path),
        )
        if validate_retrieval:
            promotion.retrieval_validation = _validate_candidate_resolution(
                registry_config_path=Path(registry_config_path),
                output_dir=promotion_output_dir,
                review=review,
            )
        report_path_out = promotion.write(promotion_output_dir)
        shutil.copy2(report_path_out, approved_asset_path / "promotion_report.json")
        return promotion
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def load_promotion_report(report_path: str | Path) -> G1QposPromotionReport:
    payload = json.loads(Path(report_path).read_text(encoding="utf-8"))
    return G1QposPromotionReport(
        asset_id=str(payload["asset_id"]),
        action_id=str(payload["action_id"]),
        approved_asset_path=str(payload["approved_asset_path"]),
        review_spec_path=str(payload["review_spec_path"]),
        pending_asset_path=str(payload["pending_asset_path"]),
        pending_report_path=str(payload["pending_report_path"]),
        registry_config_path=str(payload["registry_config_path"]),
        registry_path=str(payload["registry_path"]),
        current_status=AdmissionStatus(str(payload["current_status"])),
        status_history=[
            StatusHistoryEntry(**item) for item in (payload.get("status_history") or [])
        ],
        review=PromotionReviewSpec(
            asset_id=str(payload["review"]["asset_id"]),
            action_id=str(payload["review"]["action_id"]),
            display_name=str(payload["review"]["display_name"]),
            semantic_type=ReviewSemanticType(str(payload["review"]["semantic_type"])),
            aliases=[str(item) for item in (payload["review"].get("aliases") or [])],
            description=str(payload["review"]["description"]),
            reviewer_note=str(payload["review"]["reviewer_note"]),
            source_hash=payload["review"].get("source_hash"),
            source_reference=payload["review"].get("source_reference"),
            side=payload["review"].get("side"),
            direction=payload["review"].get("direction"),
            entry_metadata=dict(payload["review"].get("entry_metadata") or {}),
            exit_metadata=dict(payload["review"].get("exit_metadata") or {}),
        ),
        registry_entry=dict(payload.get("registry_entry") or {}),
        callable_config_path=payload.get("callable_config_path"),
        planner_config_path=payload.get("planner_config_path"),
        promotion_report_path=str(report_path),
        retrieval_validation=payload.get("retrieval_validation"),
    )
