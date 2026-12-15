"""Named ingestion wrapper for native G1 qpos clips."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from source_adapter.qpos.g1_qpos_admission import (
    AdmissionStatus,
    load_admission_report,
    run_g1_qpos_admission,
)
from source_adapter.qpos.g1_qpos_promotion import (
    _load_registry,
    _load_registry_config,
    _registry_matches,
    _resolve_registry_path,
    _safe_action_id,
    ReviewSemanticType,
    load_promotion_report,
    promote_g1_qpos_asset,
)


@dataclass
class NamedG1QposIngestionReport:
    action_id: str
    asset_id: str
    input_path: str
    source_hash: str
    display_name: str
    aliases: List[str]
    semantic_type: str
    description: str
    side: Optional[str]
    direction: Optional[str]
    entry_metadata: Dict[str, Any]
    exit_metadata: Dict[str, Any]
    reviewer_note: str
    semantic_source: str
    semantic_verification_mode: str
    apply: bool
    validate_runtime: bool
    validate_retrieval: bool
    final_status: str
    admission_report_path: Optional[str] = None
    pending_skill_path: Optional[str] = None
    approved_asset_path: Optional[str] = None
    promotion_report_path: Optional[str] = None
    registry_path: Optional[str] = None
    registry_entry: Optional[Dict[str, Any]] = None
    retrieval_validation: Optional[Dict[str, Any]] = None
    review_spec: Dict[str, Any] = field(default_factory=dict)
    review_spec_path: Optional[str] = None
    conversion_result: Dict[str, Any] = field(default_factory=dict)
    runtime_metrics: Dict[str, Any] = field(default_factory=dict)
    admission_history: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    failure_reason: Optional[str] = None
    output_report_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def write(self, output_dir: str | Path) -> Path:
        target_dir = Path(output_dir) / self.asset_id
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / "named_ingestion_report.json"
        self.output_report_path = str(target)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


def _parse_aliases(value: Any, *, action_id: str) -> List[str]:
    if value is None:
        return [action_id]
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",")]
    else:
        items = [str(item).strip() for item in value]
    aliases = [item for item in items if item]
    return aliases or [action_id]


def _parse_mapping(value: Any, *, field_name: str) -> Dict[str, Any]:
    if value in (None, "", {}):
        return {}
    if isinstance(value, dict):
        return dict(value)
    path = Path(str(value))
    if path.exists():
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    else:
        payload = yaml.safe_load(str(value)) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"{field_name} must decode to a mapping")
    return dict(payload)


def _optional_mapping(value: Any, *, field_name: str) -> Optional[Dict[str, Any]]:
    if value in (None, "", {}):
        return None
    return _parse_mapping(value, field_name=field_name)


def _write_yaml(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _registry_has_action(
    *,
    asset_id: str,
    approved_root: str | Path,
    registry_config_path: str | Path,
) -> bool:
    # ponytail: reuse the promotion module's registry parser instead of
    # inventing another one; extract a shared public helper only if a third
    # caller shows up.
    registry_block = _load_registry_config(registry_config_path)
    registry_path = _resolve_registry_path(registry_config_path, registry_block)
    registry_payload = _load_registry(registry_path)
    if any(
        str((item or {}).get("asset_id", "")).strip() == asset_id
        for key in ("full_clip_candidates", "verified_subclip_candidates")
        for item in (registry_payload.get(key) or [])
    ):
        return True
    return (Path(approved_root) / asset_id).exists()


def _derive_asset_id(input_path: str | Path) -> str:
    path = Path(input_path).resolve()
    digest = hashlib.sha256()
    digest.update(str(path).encode("utf-8"))
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sm_{digest.hexdigest()[:12]}"


def _build_review_spec(
    *,
    asset_id: str,
    action_id: str,
    display_name: str,
    aliases: List[str],
    semantic_type: str,
    description: str,
    reviewer_note: str,
    source_hash: str,
    source_reference: str,
    side: Optional[str],
    direction: Optional[str],
    entry_metadata: Dict[str, Any],
    exit_metadata: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "asset_id": asset_id,
        "action_id": action_id,
        "display_name": display_name,
        "semantic_type": ReviewSemanticType(str(semantic_type)).value,
        "aliases": list(aliases),
        "description": description,
        "reviewer_note": reviewer_note,
        "source_hash": source_hash,
        "source_reference": source_reference,
        "side": side,
        "direction": direction,
        "entry_metadata": dict(entry_metadata),
        "exit_metadata": dict(exit_metadata),
    }


def run_named_g1_qpos_ingestion(
    *,
    input_path: str | Path,
    action_id: str,
    display_name: str,
    aliases: Any = None,
    semantic_type: str = "skill",
    fps: Optional[float] = None,
    timestamps: Any = None,
    description: Optional[str] = None,
    side: Optional[str] = None,
    direction: Optional[str] = None,
    entry_metadata: Any = None,
    exit_metadata: Any = None,
    reviewer_note: Optional[str] = None,
    human_semantic: Any = None,
    pending_root: str | Path = "assets/actions/candidates/generated/pending",
    approved_root: str | Path = "assets/actions/candidates/generated/approved",
    registry_config_path: str | Path = "configs/harness.yaml",
    output_dir: str | Path = "outputs/g1_qpos_named_ingestion",
    admission_output_dir: str | Path = "outputs/g1_qpos_validation",
    callable_config_path: str | Path = "configs/skills.yaml",
    planner_config_path: str | Path = "configs/skills.yaml",
    apply: bool = False,
    override: bool = False,
    validate_runtime: bool = True,
    validate_retrieval: bool = False,
    render: bool = False,
    runner_factory: Optional[Callable[[bool], Any]] = None,
    normalizer_config_overrides: Optional[Dict[str, Any]] = None,
    fall_config_overrides: Optional[Dict[str, Any]] = None,
    asset_id_override: Optional[str] = None,
) -> NamedG1QposIngestionReport:
    safe_action_id = _safe_action_id(action_id)
    name = str(display_name or "").strip()
    if not name:
        raise ValueError("display_name is required")
    if apply and not validate_runtime:
        raise ValueError("apply requires validate_runtime")
    if validate_retrieval and not apply:
        raise ValueError("validate_retrieval requires apply")
    asset_id = _safe_action_id(asset_id_override) if asset_id_override else _derive_asset_id(input_path)
    if _registry_has_action(
        asset_id=asset_id,
        approved_root=approved_root,
        registry_config_path=registry_config_path,
    ) and not override:
        raise ValueError(f"duplicate asset_id already exists: {asset_id}")

    parsed_aliases = _parse_aliases(aliases, action_id=safe_action_id)
    parsed_entry = _parse_mapping(entry_metadata, field_name="entry_metadata")
    parsed_exit = _parse_mapping(exit_metadata, field_name="exit_metadata")
    parsed_human_semantic = _optional_mapping(human_semantic, field_name="human_semantic")
    note = str(reviewer_note or "User-provided semantic metadata.").strip()
    desc = str(description or name).strip()
    admission = run_g1_qpos_admission(
        input_path=input_path,
        output_dir=admission_output_dir,
        pending_root=pending_root,
        runtime_config_path=registry_config_path,
        fps=fps,
        timestamps=timestamps,
        asset_id=asset_id,
        render=render,
        run_runtime_validation=validate_runtime,
        runner_factory=runner_factory,
        normalizer_config_overrides=normalizer_config_overrides,
        fall_config_overrides=fall_config_overrides,
    )
    admission = load_admission_report(admission.report_path or (Path(admission_output_dir) / asset_id / "admission_report.json"))
    review_payload = _build_review_spec(
        asset_id=asset_id,
        action_id=safe_action_id,
        display_name=name,
        aliases=parsed_aliases,
        semantic_type=semantic_type,
        description=desc,
        reviewer_note=note,
        source_hash=admission.source_hash,
        source_reference=str(Path(input_path)),
        side=(str(side).strip() if side else None),
        direction=(str(direction).strip() if direction else None),
        entry_metadata=parsed_entry,
        exit_metadata=parsed_exit,
    )
    review_spec_path = _write_yaml(Path(output_dir) / asset_id / "review_spec.yaml", review_payload)

    report = NamedG1QposIngestionReport(
        action_id=safe_action_id,
        asset_id=asset_id,
        input_path=str(input_path),
        source_hash=admission.source_hash,
        display_name=name,
        aliases=list(parsed_aliases),
        semantic_type=ReviewSemanticType(str(semantic_type)).value,
        description=desc,
        side=(str(side).strip() if side else None),
        direction=(str(direction).strip() if direction else None),
        entry_metadata=dict(parsed_entry),
        exit_metadata=dict(parsed_exit),
        reviewer_note=note,
        semantic_source="user_provided",
        semantic_verification_mode="user_provided",
        apply=bool(apply),
        validate_runtime=bool(validate_runtime),
        validate_retrieval=bool(validate_retrieval),
        final_status=admission.current_status.value,
        admission_report_path=admission.report_path,
        pending_skill_path=admission.pending_skill_path,
        review_spec=review_payload,
        review_spec_path=str(review_spec_path),
        conversion_result={
            "input_format": admission.input_format,
            "qpos_layout": admission.qpos_layout,
            "qpos_dim": admission.qpos_dim,
            "qvel_dim": admission.qvel_dim,
            "fps": admission.fps,
            "duration_s": admission.duration_s,
            "conversion_metadata": dict(admission.conversion_metadata or {}),
        },
        runtime_metrics=dict(admission.validation_metrics or {}),
        admission_history=[asdict(item) for item in admission.status_history],
        warnings=list(admission.conversion_warnings or []),
        failure_reason=admission.failure_reason,
    )

    if admission.current_status != AdmissionStatus.RUNTIME_VALID:
        report.final_status = admission.current_status.value
        report.write(output_dir)
        return report

    if not apply:
        report.final_status = admission.current_status.value
        report.write(output_dir)
        return report

    try:
        promotion = promote_g1_qpos_asset(
            pending_asset_dir=Path(pending_root) / asset_id,
            review_spec_path=review_spec_path,
            approved_root=approved_root,
            registry_config_path=registry_config_path,
            output_dir=output_dir,
            report_path=admission.report_path,
            callable_config_path=callable_config_path,
            planner_config_path=planner_config_path,
            allow_action_id_reuse=override,
            validate_retrieval=validate_retrieval,
            planner_visible=False,
            human_semantic=parsed_human_semantic,
            extra_semantic_metadata={
                "semantic_source": "user_provided",
                "semantic_verification_mode": "user_provided",
                "planner_eligible": True,
                "transition_status": "unverified",
            },
            extra_source_metadata={
                "named_ingestion": {
                    "action_id": safe_action_id,
                    "display_name": name,
                    "semantic_source": "user_provided",
                    "semantic_verification_mode": "user_provided",
                    "admission_report_path": admission.report_path,
                }
            },
            registry_entry_overrides={
                "planner_eligible": True,
                "transition_status": "unverified",
                "semantic_verification_mode": "user_provided",
            },
        )
        promotion = load_promotion_report(promotion.promotion_report_path or (Path(output_dir) / asset_id / "promotion_report.json"))
    except Exception as exc:  # noqa: BLE001
        report.failure_reason = str(exc)
        report.write(output_dir)
        return report
    report.final_status = promotion.current_status.value
    report.approved_asset_path = promotion.approved_asset_path
    report.promotion_report_path = promotion.promotion_report_path
    report.registry_path = promotion.registry_path
    report.registry_entry = dict(promotion.registry_entry or {})
    report.retrieval_validation = promotion.retrieval_validation
    report.admission_history = [asdict(item) for item in promotion.status_history]
    report.write(output_dir)
    return report


def load_named_ingestion_report(report_path: str | Path) -> NamedG1QposIngestionReport:
    payload = json.loads(Path(report_path).read_text(encoding="utf-8"))
    return NamedG1QposIngestionReport(
        action_id=str(payload["action_id"]),
        asset_id=str(payload["asset_id"]),
        input_path=str(payload["input_path"]),
        source_hash=str(payload["source_hash"]),
        display_name=str(payload["display_name"]),
        aliases=[str(item) for item in (payload.get("aliases") or [])],
        semantic_type=str(payload["semantic_type"]),
        description=str(payload["description"]),
        side=payload.get("side"),
        direction=payload.get("direction"),
        entry_metadata=dict(payload.get("entry_metadata") or {}),
        exit_metadata=dict(payload.get("exit_metadata") or {}),
        reviewer_note=str(payload["reviewer_note"]),
        semantic_source=str(payload["semantic_source"]),
        semantic_verification_mode=str(payload["semantic_verification_mode"]),
        apply=bool(payload.get("apply", False)),
        validate_runtime=bool(payload.get("validate_runtime", False)),
        validate_retrieval=bool(payload.get("validate_retrieval", False)),
        final_status=str(payload["final_status"]),
        admission_report_path=payload.get("admission_report_path"),
        pending_skill_path=payload.get("pending_skill_path"),
        approved_asset_path=payload.get("approved_asset_path"),
        promotion_report_path=payload.get("promotion_report_path"),
        registry_path=payload.get("registry_path"),
        registry_entry=dict(payload.get("registry_entry") or {}) if payload.get("registry_entry") is not None else None,
        retrieval_validation=payload.get("retrieval_validation"),
        review_spec=dict(payload.get("review_spec") or {}),
        review_spec_path=payload.get("review_spec_path"),
        conversion_result=dict(payload.get("conversion_result") or {}),
        runtime_metrics=dict(payload.get("runtime_metrics") or {}),
        admission_history=list(payload.get("admission_history") or []),
        warnings=list(payload.get("warnings") or []),
        failure_reason=payload.get("failure_reason"),
        output_report_path=str(report_path),
    )
