"""One-command OpenHE G1 importer into a local Skill library."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from fnmatch import fnmatch
import json
from pathlib import Path
import shutil
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import yaml

from source_adapter.feature_extraction import populate_skill_features
from source_adapter.motion_profile import populate_motion_profile
from source_adapter.semantic_enrichment import apply_semantic_enrichment
from source_adapter.skill import load_skill, save_skill
from source_adapter.qpos.g1_qpos_named_ingestion import (
    run_named_g1_qpos_ingestion,
)
from source_adapter.qpos.openhe_g1_onboardbench import (
    OPENHE_DATASET_NAME,
    OPENHE_DATASET_REVISION,
    RUNTIME_G1_JOINT_ORDER,
    discover_openhe_pickles,
    load_openhe_manifest,
    normalize_openhe_clip,
    write_isolated_registry_config,
)


OPENHE_IMPORT_ADAPTER_VERSION = "openhe_g1_import_v1"
OPENHE_JOINT_MAP_VERSION = "openhe_g1_default_joint_order_v1"
CONTRACT_TYPES = {"upright", "floor_contact", "unknown"}
FAILURE_STAGES = (
    "source_import_failed",
    "source_incompatible",
    "qpos_validation_failed",
    "runtime_failed",
    "contract_failed",
    "import_failed",
)


@dataclass
class OpenHEImportRunResult:
    summary_path: str
    summary_csv_path: str
    summary_md_path: str
    failed_clips_path: str
    per_clip_root: str
    skill_root: str


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: List[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )
    return path


def _write_summary_md(path: Path, summary: Dict[str, Any]) -> Path:
    lines = [
        "# OpenHE G1 Import",
        "",
        f"- total clips: {summary['totals']['total_clips']}",
        f"- imported clips: {summary['totals']['imported_clips']}",
        f"- manual contract review clips: {summary['totals']['manual_contract_review_clips']}",
        f"- failed clips: {summary['totals']['failed_clips']}",
        f"- apply: {summary['apply']}",
        f"- dry_run: {summary['dry_run']}",
        "",
        "## Failure Counts",
        "",
    ]
    for stage in FAILURE_STAGES:
        lines.append(f"- {stage}: {summary['failure_counts'].get(stage, 0)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _manifest_override(manifest: Dict[str, Any], path: Path, source_clip_id: Optional[str]) -> Dict[str, Any]:
    clips = dict(manifest.get("clips") or {})
    for key in (path.name, path.stem, str(path), str(path.as_posix()), str(source_clip_id or "")):
        if key and key in clips:
            return dict(clips[key] or {})
    return {}


def _matches_any(path: Path, patterns: Sequence[str]) -> bool:
    if not patterns:
        return True
    rel = path.as_posix()
    stem = path.stem
    name = path.name
    return any(
        fnmatch(rel, pattern) or fnmatch(name, pattern) or fnmatch(stem, pattern)
        for pattern in patterns
    )


def _split_patterns(value: Optional[str]) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _pickles_for_import(
    *,
    raw_root: str | Path,
    include: Optional[str],
    exclude: Optional[str],
    limit: Optional[int],
) -> List[Path]:
    include_patterns = _split_patterns(include)
    exclude_patterns = _split_patterns(exclude)
    out: List[Path] = []
    for path in discover_openhe_pickles(raw_root):
        if include_patterns and not _matches_any(path, include_patterns):
            continue
        if exclude_patterns and _matches_any(path, exclude_patterns):
            continue
        out.append(path)
        if limit is not None and len(out) >= int(limit):
            break
    return out


def _safe_action_id(value: str) -> str:
    keep = [ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(value).strip().lower()]
    out = "".join(keep).strip("_")
    while "__" in out:
        out = out.replace("__", "_")
    if not out:
        raise ValueError("empty action_id")
    return out


def _next_working_id(base_action_id: str, seen: Dict[str, int]) -> str:
    count = int(seen.get(base_action_id, 0))
    seen[base_action_id] = count + 1
    if count == 0:
        return base_action_id
    return f"{base_action_id}__{count + 1}"


def _resolve_target_id(
    *,
    desired_action_id: str,
    skill_root: str | Path,
    overwrite_policy: str,
    imported_ids: set[str],
) -> str:
    root = Path(skill_root)
    desired = _safe_action_id(desired_action_id)
    if overwrite_policy not in {"reject", "version", "replace"}:
        raise ValueError(f"unsupported overwrite_policy: {overwrite_policy}")
    exists = (root / desired).exists() or desired in imported_ids
    if not exists:
        return desired
    if overwrite_policy == "reject":
        raise ValueError(f"target asset already exists: {desired}")
    if overwrite_policy == "replace":
        return desired
    version = 2
    while True:
        candidate = f"{desired}_v{version}"
        if not (root / candidate).exists() and candidate not in imported_ids:
            return candidate
        version += 1


def _parse_execution_contract(value: Any) -> Dict[str, Any]:
    if value in (None, "", {}):
        return {"type": "unknown"}
    if isinstance(value, str):
        contract_type = str(value).strip().lower()
        payload = {"type": contract_type}
    elif isinstance(value, dict):
        payload = dict(value)
        contract_type = str(payload.get("type") or payload.get("mode") or "unknown").strip().lower()
        payload["type"] = contract_type
    else:
        raise ValueError("execution_contract must be a string or mapping")
    if contract_type not in CONTRACT_TYPES:
        raise ValueError(f"unsupported execution_contract type: {contract_type}")
    return payload


def _default_body_contact_summary() -> Dict[str, Any]:
    return {
        "body_names": [],
        "head_contact_supported": False,
        "head_contact_frames": 0,
        "torso_contact_frames": 0,
        "hand_contact_frames": 0,
        "foot_contact_frames": 0,
        "ground_contact_bodies": [],
    }


def build_g1_local_body_pos(motion) -> Dict[str, Any]:
    import mujoco

    model_path = (Path.cwd() / "assets" / "robots" / "g1" / "g1.xml").resolve()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    body_names = [str(model.body(i).name or f"body_{i}") for i in range(model.nbody)]
    local_body_pos = np.zeros((motion.num_frames, model.nbody, 3), dtype=np.float32)
    torso_contact_frames = 0
    hand_contact_frames = 0
    head_contact_frames = 0
    foot_contact_frames = 0
    ground_contact_bodies: set[str] = set()
    head_supported = any("head" in name for name in body_names)
    for frame_idx in range(motion.num_frames):
        qpos = np.asarray(motion.qpos[frame_idx], dtype=np.float32)
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        data.qpos[:3] = qpos[:3]
        data.qpos[3:7] = np.asarray([qpos[6], qpos[3], qpos[4], qpos[5]], dtype=np.float32)
        data.qpos[-motion.dof :] = qpos[7:]
        mujoco.mj_forward(model, data)
        local_body_pos[frame_idx] = np.asarray(data.xpos, dtype=np.float32)
        frame_bodies: set[str] = set()
        for contact_idx in range(int(data.ncon)):
            contact = data.contact[contact_idx]
            body1 = int(model.geom_bodyid[int(contact.geom1)])
            body2 = int(model.geom_bodyid[int(contact.geom2)])
            if 0 not in {body1, body2}:
                continue
            other = body2 if body1 == 0 else body1
            if other <= 0 or other >= len(body_names):
                continue
            name = body_names[other]
            frame_bodies.add(name)
            ground_contact_bodies.add(name)
        if any("torso" in name or "pelvis" in name or "waist" in name for name in frame_bodies):
            torso_contact_frames += 1
        if any("hand" in name or "wrist" in name for name in frame_bodies):
            hand_contact_frames += 1
        if any("head" in name for name in frame_bodies):
            head_contact_frames += 1
        if any("ankle_roll" in name for name in frame_bodies):
            foot_contact_frames += 1
    return {
        "local_body_pos": local_body_pos.astype(np.float32),
        "body_contact_summary": {
            "body_names": body_names,
            "head_contact_supported": head_supported,
            "head_contact_frames": head_contact_frames,
            "torso_contact_frames": torso_contact_frames,
            "hand_contact_frames": hand_contact_frames,
            "foot_contact_frames": foot_contact_frames,
            "ground_contact_bodies": sorted(ground_contact_bodies),
        },
    }


def _contract_verdict(
    *,
    execution_contract: Dict[str, Any],
    runtime_metrics: Dict[str, Any],
    body_contact_summary: Dict[str, Any],
) -> Dict[str, Any]:
    warnings: List[str] = []
    contract_type = str(execution_contract.get("type") or "unknown")
    hard_safety_triggers = [str(item) for item in (runtime_metrics.get("safety_trigger_errors") or []) if item]
    completion = str(runtime_metrics.get("clip_completion_status") or "")
    if completion and completion != "completed":
        return {
            "status": "failed",
            "failure_stage": "runtime_failed",
            "failure_reason": f"incomplete trajectory: {completion}",
            "warnings": warnings,
        }
    if int(runtime_metrics.get("joint_limit_violations") or 0) > 0:
        return {
            "status": "failed",
            "failure_stage": "runtime_failed",
            "failure_reason": "joint-limit violations detected",
            "warnings": warnings,
        }
    if hard_safety_triggers:
        return {
            "status": "failed",
            "failure_stage": "runtime_failed",
            "failure_reason": f"hard safety trigger detected: {', '.join(hard_safety_triggers)}",
            "warnings": warnings,
        }
    if (
        str(runtime_metrics.get("safety_trigger_status") or "") == "triggered"
        and not runtime_metrics.get("safety_event_details")
    ):
        # ponytail: preserve old report compatibility; drop this fallback once all reports carry severity.
        return {
            "status": "failed",
            "failure_stage": "runtime_failed",
            "failure_reason": "hard safety trigger detected",
            "warnings": warnings,
        }
    if body_contact_summary.get("head_contact_supported") and int(body_contact_summary.get("head_contact_frames") or 0) > 0:
        return {
            "status": "failed",
            "failure_stage": "contract_failed",
            "failure_reason": "dangerous head-ground contact detected",
            "warnings": warnings,
        }
    if not body_contact_summary.get("head_contact_supported"):
        warnings.append("g1 model has no explicit head body; head-ground contact cannot be confirmed")
    if contract_type == "upright":
        if int(body_contact_summary.get("torso_contact_frames") or 0) > 0:
            return {
                "status": "failed",
                "failure_stage": "contract_failed",
                "failure_reason": "upright contract violated by torso-ground contact",
                "warnings": warnings,
            }
        if int(body_contact_summary.get("hand_contact_frames") or 0) > 0:
            return {
                "status": "failed",
                "failure_stage": "contract_failed",
                "failure_reason": "upright contract violated by hand-ground contact",
                "warnings": warnings,
            }
        return {"status": "imported", "failure_stage": None, "failure_reason": None, "warnings": warnings}
    if contract_type == "floor_contact":
        return {"status": "imported", "failure_stage": None, "failure_reason": None, "warnings": warnings}
    warnings.append("execution contract is unknown; manual contract review required")
    return {
        "status": "manual_contract_review_required",
        "failure_stage": None,
        "failure_reason": None,
        "warnings": warnings,
    }


def _runtime_status(named_report: Dict[str, Any]) -> str:
    status = str(named_report.get("final_status") or "")
    if status == "runtime_valid":
        return "runtime_valid"
    if status == "quarantined":
        history = [str(item.get("status") or "") for item in (named_report.get("admission_history") or [])]
        return "qpos_validation_failed" if "representation_valid" not in history else "runtime_failed"
    return "qpos_validation_failed"


def _clone_into_skill_library(
    *,
    pending_skill_path: str,
    target_asset_id: str,
    semantic_action_id: str,
    skill_root: str | Path,
    overwrite_policy: str,
    raw_path: str,
    source_clip_id: str,
    source_hash: str,
    normalized_info: Dict[str, Any],
    named_report: Dict[str, Any],
    execution_contract: Dict[str, Any],
    contract_status: str,
    contract_warnings: List[str],
    local_body_pos_payload: Dict[str, Any],
    human_semantic: Optional[Dict[str, Any]] = None,
) -> Path:
    pending_path = Path(pending_skill_path)
    motion = load_skill(str(pending_path.parent), pending_path.name)
    motion.name = target_asset_id
    motion.asset_id = target_asset_id
    motion.action_id = semantic_action_id
    motion.local_body_pos = np.asarray(local_body_pos_payload["local_body_pos"], dtype=np.float32)
    motion = populate_skill_features(motion)
    motion.source.original_asset = str(raw_path)
    motion.source.metadata.update(
        {
            "openhe_import": {
                "dataset": OPENHE_DATASET_NAME,
                "dataset_revision": normalized_info["source_metadata"]["dataset_revision"],
                "original_clip_id": source_clip_id,
                "original_path": str(raw_path),
                "adapter_version": OPENHE_IMPORT_ADAPTER_VERSION,
                "joint_map_version": OPENHE_JOINT_MAP_VERSION,
                "fps": float(normalized_info["fps"]),
                "runtime_metrics": dict(named_report.get("runtime_metrics") or {}),
                "source_hash": source_hash,
                "openhe_joint_order": list(normalized_info["source_metadata"]["source_joint_order"]),
                "humaskill_joint_order": list(RUNTIME_G1_JOINT_ORDER),
                "reorder_map": list(normalized_info["reorder_map"]),
                "body_contact_summary": dict(local_body_pos_payload["body_contact_summary"]),
                "execution_contract": dict(execution_contract),
            }
        }
    )
    motion.semantic_metadata.update(
        {
            "semantic_review_status": "pending",
            "planner_eligible": False,
            "transition_status": "unverified",
            "execution_contract": dict(execution_contract),
            "contract_validation_status": contract_status,
            "contract_validation_warnings": list(contract_warnings),
        }
    )
    motion.tracking.playability = {
        "status": contract_status,
        "runtime_validated": True,
    }
    motion.tracker_audit = {
        "gmt_g1": {
            "status": contract_status,
            "source": "openhe_g1_import",
            "runtime_metrics": dict(named_report.get("runtime_metrics") or {}),
        }
    }
    motion = populate_motion_profile(motion)
    motion = apply_semantic_enrichment(motion, human_semantic=human_semantic)
    target_dir = Path(skill_root) / target_asset_id
    if target_dir.exists() and overwrite_policy == "replace":
        shutil.rmtree(target_dir)
    return save_skill(motion, str(skill_root))


def run_openhe_g1_import(
    *,
    raw_root: str | Path,
    skill_root: str | Path,
    report_root: str | Path,
    apply: bool = False,
    dry_run: bool = False,
    validate_runtime: bool = True,
    limit: Optional[int] = None,
    include: Optional[str] = None,
    exclude: Optional[str] = None,
    overwrite_policy: str = "reject",
    render: bool = False,
    manifest_path: Optional[str | Path] = None,
    runner_factory: Optional[Callable[[bool], Any]] = None,
    local_body_pos_builder: Optional[Callable[[Any], Dict[str, Any]]] = None,
) -> OpenHEImportRunResult:
    if apply and dry_run:
        raise ValueError("choose apply or dry_run, not both")
    report_root = Path(report_root)
    work_root = report_root / "work"
    if work_root.exists():
        shutil.rmtree(work_root)
    pending_root = work_root / "pending_assets"
    normalized_root = work_root / "normalized_qpos"
    named_output_root = work_root / "named_ingestion"
    admission_output_root = work_root / "admission"
    approved_scratch = work_root / "approved_scratch"
    registry_root = work_root / "registry"
    registry_path = registry_root / "verified_registry.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(
        registry_path,
        {
            "registry_version": "verified_motion_candidate_registry_v1",
            "source_benchmark": "",
            "full_clip_candidates": [],
            "verified_subclip_candidates": [],
            "remaining_failures_by_family": {},
        },
    )
    runtime_config_path = write_isolated_registry_config(
        registry_config_path=registry_root / "harness.yaml",
        registry_path=registry_path,
    )
    manifest = load_openhe_manifest(manifest_path)
    per_clip_root = report_root / "per_clip"
    clips = _pickles_for_import(raw_root=raw_root, include=include, exclude=exclude, limit=limit)
    builder = local_body_pos_builder or build_g1_local_body_pos
    per_clip_rows: List[Dict[str, Any]] = []
    working_id_counts: Dict[str, int] = {}
    imported_ids: set[str] = set()

    for path in clips:
        source_clip_id = None
        try:
            normalized_probe = normalize_openhe_clip(path, normalized_root=normalized_root)
            source_clip_id = normalized_probe.get("source_clip_id")
        except Exception:  # pragma: no cover - normalize_openhe_clip already returns structured errors
            normalized_probe = {
                "status": "source_import_failed",
                "failure_stage": "source_import_failed",
                "failure_reason": "unexpected normalization failure",
                "source_path": str(path),
            }
        override = _manifest_override(manifest, Path(path), source_clip_id)
        normalized = normalize_openhe_clip(
            path,
            normalized_root=normalized_root,
            manifest_entry=override,
        )
        desired_action_id = (
            str(override.get("action_id") or normalized.get("action_id") or Path(path).stem)
            if normalized.get("status") == "normalized"
            else _safe_action_id(Path(path).stem)
        )
        working_action_id = _next_working_id(desired_action_id, working_id_counts)
        if normalized["status"] != "normalized":
            row = {
                "source_path": str(path),
                "source_clip_id": normalized.get("source_clip_id"),
                "desired_action_id": desired_action_id,
                "working_action_id": working_action_id,
                "final_action_id": None,
                "display_name": None,
                "execution_contract": _parse_execution_contract(override.get("execution_contract")).get("type"),
                "final_status": "failed",
                "failure_stage": normalized["failure_stage"],
                "failure_reason": normalized["failure_reason"],
                "imported_asset_path": None,
                "source_hash": None,
                "runtime_metrics": {},
                "body_contact_summary": _default_body_contact_summary(),
            }
            per_clip_rows.append(row)
            _write_json(per_clip_root / f"{working_action_id}.json", row)
            continue

        contract = _parse_execution_contract(override.get("execution_contract"))
        display_name = str(override.get("display_name") or normalized["display_name"])
        description = str(override.get("description") or normalized["description"])
        normalizer_overrides = {}
        if contract["type"] in {"floor_contact", "unknown"}:
            normalizer_overrides["min_root_height"] = 0.0
        try:
            named_report = run_named_g1_qpos_ingestion(
                input_path=normalized["normalized_path"],
                action_id=desired_action_id,
                display_name=display_name,
                aliases=override.get("aliases") or [desired_action_id],
                semantic_type="skill",
                fps=float(normalized["fps"]),
                description=description,
                pending_root=pending_root,
                approved_root=approved_scratch,
                registry_config_path=runtime_config_path,
                output_dir=named_output_root,
                admission_output_dir=admission_output_root,
                apply=False,
                validate_runtime=validate_runtime,
                validate_retrieval=False,
                render=render,
                runner_factory=runner_factory,
                normalizer_config_overrides=normalizer_overrides or None,
            ).to_dict()
        except Exception as exc:  # noqa: BLE001
            row = {
                "source_path": str(path),
                "source_clip_id": normalized["source_clip_id"],
                "desired_action_id": desired_action_id,
                "working_action_id": working_action_id,
                "final_action_id": None,
                "display_name": display_name,
                "execution_contract": contract["type"],
                "final_status": "failed",
                "failure_stage": "import_failed",
                "failure_reason": str(exc),
                "imported_asset_path": None,
                "source_hash": None,
                "runtime_metrics": {},
                "body_contact_summary": _default_body_contact_summary(),
            }
            per_clip_rows.append(row)
            _write_json(per_clip_root / f"{working_action_id}.json", row)
            continue

        runtime_stage = _runtime_status(named_report)
        source_hash = str(named_report.get("source_hash") or "")
        asset_id = str(named_report.get("asset_id") or "")
        if runtime_stage != "runtime_valid":
            row = {
                "source_path": str(path),
                "source_clip_id": normalized["source_clip_id"],
                "desired_action_id": desired_action_id,
                "working_action_id": working_action_id,
                "final_action_id": None,
                "asset_id": asset_id or None,
                "display_name": display_name,
                "execution_contract": contract["type"],
                "final_status": "failed",
                "failure_stage": runtime_stage,
                "failure_reason": named_report.get("failure_reason"),
                "imported_asset_path": None,
                "source_hash": source_hash,
                "runtime_metrics": dict(named_report.get("runtime_metrics") or {}),
                "body_contact_summary": _default_body_contact_summary(),
                "admission_report_path": named_report.get("admission_report_path"),
                "named_ingestion_report_path": named_report.get("output_report_path"),
            }
            per_clip_rows.append(row)
            _write_json(per_clip_root / f"{working_action_id}.json", row)
            continue

        pending_skill_path = str(named_report["pending_skill_path"])
        motion = load_skill(str(Path(pending_skill_path).parent), Path(pending_skill_path).name)
        local_body_payload = builder(motion)
        verdict = _contract_verdict(
            execution_contract=contract,
            runtime_metrics=dict(named_report.get("runtime_metrics") or {}),
            body_contact_summary=dict(local_body_payload["body_contact_summary"]),
        )
        imported_asset_path = None
        final_action_id = desired_action_id
        final_asset_id = None
        if verdict["status"] != "failed":
            try:
                final_asset_id = _resolve_target_id(
                    desired_action_id=asset_id,
                    skill_root=skill_root,
                    overwrite_policy=overwrite_policy,
                    imported_ids=imported_ids,
                )
                if apply and not dry_run:
                    imported_asset_path = str(
                        _clone_into_skill_library(
                            pending_skill_path=pending_skill_path,
                            target_asset_id=final_asset_id,
                            semantic_action_id=desired_action_id,
                            skill_root=skill_root,
                            overwrite_policy=overwrite_policy,
                            raw_path=str(path),
                            source_clip_id=str(normalized["source_clip_id"]),
                            source_hash=source_hash,
                            normalized_info=normalized,
                            named_report=named_report,
                            execution_contract=contract,
                            contract_status=verdict["status"],
                            contract_warnings=list(verdict["warnings"]),
                            local_body_pos_payload=local_body_payload,
                            human_semantic=override.get("semantic"),
                        )
                    )
                    imported_ids.add(final_asset_id)
                elif final_asset_id is not None:
                    imported_ids.add(final_asset_id)
            except Exception as exc:  # noqa: BLE001
                verdict = {
                    "status": "failed",
                    "failure_stage": "import_failed",
                    "failure_reason": str(exc),
                    "warnings": list(verdict["warnings"]),
                }

        final_status = (
            "dry_run_ready"
            if verdict["status"] == "imported" and not apply
            else "dry_run_manual_contract_review_required"
            if verdict["status"] == "manual_contract_review_required" and not apply
            else verdict["status"]
        )
        row = {
            "source_path": str(path),
            "source_clip_id": normalized["source_clip_id"],
            "desired_action_id": desired_action_id,
            "working_action_id": working_action_id,
            "final_action_id": final_action_id,
            "asset_id": final_asset_id or asset_id,
            "display_name": display_name,
            "execution_contract": contract["type"],
            "final_status": final_status,
            "failure_stage": verdict["failure_stage"],
            "failure_reason": verdict["failure_reason"],
            "imported_asset_path": imported_asset_path,
            "source_hash": source_hash,
            "runtime_metrics": dict(named_report.get("runtime_metrics") or {}),
            "body_contact_summary": dict(local_body_payload["body_contact_summary"]),
            "contract_warnings": list(verdict["warnings"]),
            "admission_report_path": named_report.get("admission_report_path"),
            "named_ingestion_report_path": named_report.get("output_report_path"),
            "normalized_path": normalized["normalized_path"],
            "source_metadata": normalized["source_metadata"],
            "joint_map_version": OPENHE_JOINT_MAP_VERSION,
            "adapter_version": OPENHE_IMPORT_ADAPTER_VERSION,
            "applied": bool(apply and not dry_run),
        }
        per_clip_rows.append(row)
        _write_json(per_clip_root / f"{working_action_id}.json", row)

    summary_path = report_root / "summary.json"
    summary_csv_path = report_root / "summary.csv"
    summary_md_path = report_root / "summary.md"
    failed_clips_path = report_root / "failed_clips.csv"
    failure_counts = {stage: 0 for stage in FAILURE_STAGES}
    imported_clips = 0
    manual_contract_review_clips = 0
    failed_clips = 0
    for row in per_clip_rows:
        stage = row.get("failure_stage")
        if stage in failure_counts:
            failure_counts[stage] += 1
        status = str(row.get("final_status") or "")
        if status in {"imported", "dry_run_ready"}:
            imported_clips += 1
        elif "manual_contract_review_required" in status:
            manual_contract_review_clips += 1
        elif status == "failed":
            failed_clips += 1
    summary = {
        "dataset": OPENHE_DATASET_NAME,
        "dataset_revision": OPENHE_DATASET_REVISION,
        "adapter_version": OPENHE_IMPORT_ADAPTER_VERSION,
        "joint_map_version": OPENHE_JOINT_MAP_VERSION,
        "raw_root": str(Path(raw_root)),
        "skill_root": str(Path(skill_root)),
        "report_root": str(report_root),
        "apply": bool(apply and not dry_run),
        "dry_run": bool(dry_run or not apply),
        "validate_runtime": bool(validate_runtime),
        "overwrite_policy": overwrite_policy,
        "totals": {
            "total_clips": len(per_clip_rows),
            "imported_clips": imported_clips,
            "manual_contract_review_clips": manual_contract_review_clips,
            "failed_clips": failed_clips,
        },
        "failure_counts": failure_counts,
        "clips": per_clip_rows,
        "confirmed_layout": {
            "quaternion_convention": "xyzw",
            "runtime_g1_23_dof_order": list(RUNTIME_G1_JOINT_ORDER),
        },
        "summary_path": str(summary_path),
        "summary_csv_path": str(summary_csv_path),
        "summary_md_path": str(summary_md_path),
        "failed_clips_path": str(failed_clips_path),
        "per_clip_root": str(per_clip_root),
    }
    _write_json(summary_path, summary)
    _write_csv(summary_csv_path, per_clip_rows)
    _write_summary_md(summary_md_path, summary)
    _write_csv(failed_clips_path, [row for row in per_clip_rows if row.get("final_status") == "failed"])
    return OpenHEImportRunResult(
        summary_path=str(summary_path),
        summary_csv_path=str(summary_csv_path),
        summary_md_path=str(summary_md_path),
        failed_clips_path=str(failed_clips_path),
        per_clip_root=str(per_clip_root),
        skill_root=str(Path(skill_root)),
    )


def load_openhe_import_summary(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
