"""OpenHE G1 onboarding benchmark helpers."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import re
import shutil
import subprocess
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np
import yaml

from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
from source_adapter.generation.candidate_generator import CandidateGenerator
from source_adapter.generation.dynamic_generator import DynamicSkillGenerator
from source_adapter.generation.missing_skill import (
    GenerationConstraints,
    MissingSkillRequest,
    TaskContext,
)
from source_adapter.generation.source_selector import RuleBasedSourceSelector
from source_adapter.generation.tracker_audit import gmt_tracker_audit
from execution_runtime.robot_state import ReferenceFrames
from source_adapter.skill import load_skill
from source_adapter.qpos.g1_qpos_admission import _build_runtime_metrics
from source_adapter.qpos.g1_qpos_named_ingestion import (
    run_named_g1_qpos_ingestion,
)
from source_adapter.diffusion.humanml3d_retarget import G1_DOF_INDICES


OPENHE_DATASET_NAME = "openhe/g1-retargeted-motions"
OPENHE_DATASET_URL = "https://huggingface.co/datasets/openhe/g1-retargeted-motions"
OPENHE_DATASET_REVISION = "ed9c2541c2e6014ce8154ac9feee478351b7eeb6"
OPENHE_G1_JOINT_ORDER = [
    name for name, _ in sorted(G1_DOF_INDICES.items(), key=lambda item: item[1])
]
RUNTIME_G1_JOINT_ORDER = list(OPENHE_G1_JOINT_ORDER)
FAILURE_STAGES = (
    "source_import_failed",
    "source_incompatible",
    "qpos_validation_failed",
    "runtime_failed",
    "promotion_failed",
    "planner_retrieval_failed",
)


@dataclass
class OpenHEBenchmarkRunResult:
    summary_path: str
    summary_csv_path: str
    summary_md_path: str
    failure_breakdown_path: str
    tracker_metrics_path: str
    registry_admission_table_path: str
    registry_config_path: str
    registry_path: str


def _utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _load_optional_joblib():
    try:
        import joblib  # type: ignore
    except ImportError:
        return None
    return joblib


def _load_openhe_pickle(path: str | Path) -> Dict[str, Any]:
    import pathlib

    src = Path(path)
    joblib = _load_optional_joblib()
    original_posix = pathlib.PosixPath
    # ponytail: OpenHE pickles can contain PosixPath objects from Linux training
    # hosts; swap in PurePosixPath during load and restore immediately. If this
    # ever needs concurrency, move the load into a subprocess instead of global patching.
    pathlib.PosixPath = pathlib.PurePosixPath
    try:
        # ponytail: stdlib covers OpenHE's uncompressed pickles; joblib remains
        # the path for compressed joblib artifacts when that optional package exists.
        if joblib is not None:
            payload = joblib.load(src)
        else:
            with src.open("rb") as stream:
                payload = pickle.load(stream)
    finally:
        pathlib.PosixPath = original_posix
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"{src}: expected non-empty dict payload")
    return {str(key): value for key, value in payload.items()}


def download_openhe_dataset(
    *,
    raw_root: str | Path,
    revision: str = OPENHE_DATASET_REVISION,
    repo_url: str = OPENHE_DATASET_URL,
) -> Path:
    root = Path(raw_root)
    if root.exists() and any(root.iterdir()):
        if not (root / ".git").exists():
            raise ValueError(f"{root}: target exists and is not a git checkout")
        subprocess.run(["git", "-C", str(root), "fetch", "origin"], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", revision], check=True)
        return root
    root.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", repo_url, str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "checkout", revision], check=True)
    return root


def discover_openhe_pickles(raw_root: str | Path, *, limit: Optional[int] = None) -> List[Path]:
    root = Path(raw_root)
    files = sorted(path for path in root.rglob("*.pkl") if path.is_file())
    return files[: int(limit)] if limit is not None else files


def _safe_action_id(value: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(value).strip().lower())
    safe = re.sub(r"_+", "_", safe).strip("_")
    if not safe:
        raise ValueError("empty action_id")
    return safe


def _clean_openhe_stem(stem: str) -> str:
    value = re.sub(r"^(?:[A-Za-z]*\d+[A-Za-z]*[-_]+)+", "", stem.strip())
    value = value or stem.strip()
    return value


def derive_openhe_action_id(path: str | Path, *, manifest_entry: Optional[Dict[str, Any]] = None) -> str:
    if manifest_entry and manifest_entry.get("action_id"):
        return _safe_action_id(str(manifest_entry["action_id"]))
    return _safe_action_id(_clean_openhe_stem(Path(path).stem))


def _prettify_token(token: str) -> str:
    match = re.fullmatch(r"([a-z]+?)([ivx]+)", token.lower())
    if match:
        left, roman = match.groups()
        return f"{left.title()} {roman.upper()}"
    if token.lower() == "ii":
        return "II"
    return token.replace("-", " ").title()


def derive_openhe_display_name(path: str | Path, *, manifest_entry: Optional[Dict[str, Any]] = None) -> str:
    if manifest_entry and manifest_entry.get("display_name"):
        return str(manifest_entry["display_name"]).strip()
    clean = _clean_openhe_stem(Path(path).stem)
    tokens = [tok for tok in re.split(r"[_\s]+", clean) if tok]
    return " ".join(_prettify_token(tok) for tok in tokens)


def _manifest_override(manifest: Dict[str, Any], path: Path, source_clip_id: Optional[str]) -> Dict[str, Any]:
    clips = dict(manifest.get("clips") or {})
    keys = [
        path.name,
        path.stem,
        str(path),
        str(path.as_posix()),
        str(source_clip_id or ""),
    ]
    for key in keys:
        if key and key in clips:
            return dict(clips[key] or {})
    return {}


def load_openhe_manifest(path: str | Path | None) -> Dict[str, Any]:
    if path in (None, ""):
        return {}
    src = Path(path)
    if not src.exists():
        raise ValueError(f"manifest not found: {src}")
    text = src.read_text(encoding="utf-8")
    if src.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        payload = yaml.safe_load(text) or {}
    if not isinstance(payload, dict):
        raise ValueError("manifest must be a mapping")
    return payload


def _ensure_matching_joint_orders(source_order: Sequence[str]) -> List[int]:
    source = list(source_order)
    runtime = list(RUNTIME_G1_JOINT_ORDER)
    if len(source) != len(runtime):
        raise ValueError(f"joint order length mismatch: openhe={len(source)} runtime={len(runtime)}")
    if set(source) != set(runtime):
        raise ValueError("joint order names do not match runtime g1 order")
    return [source.index(name) for name in runtime]


def _coerce_float_array(value: Any, *, shape_tail: Sequence[int], field_name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != len(shape_tail) + 1:
        raise ValueError(f"{field_name} must have rank {len(shape_tail) + 1}, got {array.shape}")
    if tuple(array.shape[1:]) != tuple(shape_tail):
        raise ValueError(f"{field_name} must have shape (T, {', '.join(map(str, shape_tail))}), got {array.shape}")
    if array.shape[0] < 2:
        raise ValueError(f"{field_name} must contain at least two frames")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{field_name} contains NaN or inf")
    return array


def normalize_openhe_clip(
    path: str | Path,
    *,
    normalized_root: str | Path,
    dataset_revision: str = OPENHE_DATASET_REVISION,
    manifest_entry: Optional[Dict[str, Any]] = None,
    normalized_name: Optional[str] = None,
) -> Dict[str, Any]:
    src = Path(path)
    try:
        payload = _load_openhe_pickle(src)
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "source_import_failed",
            "failure_stage": "source_import_failed",
            "failure_reason": str(exc),
            "source_path": str(src),
        }

    source_clip_id = str(next(iter(payload)))
    motion = payload[source_clip_id]
    if not isinstance(motion, dict):
        return {
            "status": "source_incompatible",
            "failure_stage": "source_incompatible",
            "failure_reason": "top-level payload entry must be a mapping",
            "source_path": str(src),
            "source_clip_id": source_clip_id,
        }

    try:
        root_pos = _coerce_float_array(motion["root_trans_offset"], shape_tail=(3,), field_name="root_trans_offset")
        root_rot = _coerce_float_array(motion["root_rot"], shape_tail=(4,), field_name="root_rot")
        dof = _coerce_float_array(motion["dof"], shape_tail=(23,), field_name="dof")
        if root_pos.shape[0] != root_rot.shape[0] or root_pos.shape[0] != dof.shape[0]:
            raise ValueError("root/dof frame count mismatch")
        fps = float(np.asarray(motion.get("fps"), dtype=np.float32).reshape(()).item())
        if fps <= 0.0:
            raise ValueError("fps must be positive")
        quat_norm = np.linalg.norm(root_rot, axis=1, keepdims=True)
        if float(np.min(quat_norm)) < 1e-6:
            raise ValueError("root_rot contains near-zero quaternion norm")
        root_rot = (root_rot / np.clip(quat_norm, 1e-6, None)).astype(np.float32)
        source_joint_order = list((manifest_entry or {}).get("openhe_joint_order") or OPENHE_G1_JOINT_ORDER)
        reorder_map = _ensure_matching_joint_orders(source_joint_order)
        runtime_dof = dof[:, reorder_map].astype(np.float32)
        qpos = np.concatenate([root_pos, root_rot, runtime_dof], axis=1).astype(np.float32)
        timestamps = (np.arange(qpos.shape[0], dtype=np.float32) / float(fps)).astype(np.float32)
        action_id = derive_openhe_action_id(src, manifest_entry=manifest_entry)
        display_name = derive_openhe_display_name(src, manifest_entry=manifest_entry)
        aliases = list((manifest_entry or {}).get("aliases") or [display_name.lower()])
        description = str((manifest_entry or {}).get("description") or display_name).strip()
        source_metadata = {
            "dataset": OPENHE_DATASET_NAME,
            "dataset_revision": dataset_revision,
            "source_format": "openhe_g1_joblib_pkl",
            "original_file_name": src.name,
            "source_clip_id": source_clip_id,
            "source_path": str(src),
            "payload_keys": sorted(motion.keys()),
            "fps": fps,
            "source_joint_order": source_joint_order,
            "runtime_joint_order": RUNTIME_G1_JOINT_ORDER,
            "reorder_map": reorder_map,
            "contact_available": "contact_mask" in motion,
            "smpl_joints_available": "smpl_joints" in motion,
        }
        output_dir = Path(normalized_root)
        output_dir.mkdir(parents=True, exist_ok=True)
        normalized_path = output_dir / f"{_safe_action_id(normalized_name or action_id)}.npz"
        np.savez(
            normalized_path,
            qpos=qpos,
            fps=np.float32(fps),
            timestamps=timestamps,
            robot="g1",
            joint_order="gmt_g1_23",
            prompt=description,
            source_dataset=OPENHE_DATASET_NAME,
            source_dataset_revision=dataset_revision,
            source_original_file_name=src.name,
            source_clip_id=source_clip_id,
            source_metadata_json=json.dumps(source_metadata, sort_keys=True),
        )
        return {
            "status": "normalized",
            "source_path": str(src),
            "source_clip_id": source_clip_id,
            "normalized_path": str(normalized_path),
            "action_id": action_id,
            "display_name": display_name,
            "aliases": aliases,
            "description": description,
            "fps": fps,
            "frame_count": int(qpos.shape[0]),
            "duration_s": float((qpos.shape[0] - 1) / float(fps)),
            "root_rot_xyzw": root_rot,
            "reorder_map": reorder_map,
            "source_metadata": source_metadata,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "source_incompatible",
            "failure_stage": "source_incompatible",
            "failure_reason": str(exc),
            "source_path": str(src),
            "source_clip_id": source_clip_id,
        }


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
            writer.writerow({key: _csv_scalar(row.get(key)) for key in columns})
    return path


def _csv_scalar(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return value


def _write_summary_md(path: Path, summary: Dict[str, Any]) -> Path:
    lines = [
        "# OpenHE G1 Onboard Benchmark",
        "",
        f"- total clips: {summary['totals']['total_clips']}",
        f"- normalized clips: {summary['totals']['normalized_clips']}",
        f"- runtime-valid clips: {summary['totals']['runtime_valid_clips']}",
        f"- registry-admitted clips: {summary['totals']['registry_admitted_clips']}",
        f"- planner-callable clips: {summary['totals']['planner_callable_clips']}",
        f"- overall tracker success rate: {summary['rates']['isolated_tracker_success_rate']:.4f}",
        "",
        "## Failure Counts By Stage",
        "",
    ]
    for stage in FAILURE_STAGES:
        lines.append(f"- {stage}: {summary['failure_counts'].get(stage, 0)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _base_runtime_config() -> Dict[str, Any]:
    base = Path.cwd() / "configs" / "harness.yaml"
    return yaml.safe_load(base.read_text(encoding="utf-8")) or {}


def write_isolated_registry_config(
    *,
    registry_config_path: str | Path,
    registry_path: str | Path,
) -> Path:
    target = Path(registry_config_path)
    payload = _base_runtime_config()
    payload["verified_motion_registry"] = {
        "enabled": True,
        "planner_eligible_only": True,
        "registry_path": str(Path(registry_path).resolve()),
        "action_rules": [],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return target


def _request_for_action(action_id: str, description: str) -> MissingSkillRequest:
    return MissingSkillRequest(
        intent=description or action_id.replace("_", " "),
        canonical_skill=action_id,
        params={},
        task_context=TaskContext(previous_skill="stable_stand_bridge", next_skill="stable_stand_bridge"),
        constraints=GenerationConstraints(must_return_to_stand=True),
        action_category="locomotion",
        motion_semantics=action_id,
        semantic_category="locomotion",
        complete_event=True,
    )


def validate_planner_retrieval(
    *,
    action_id: str,
    description: str,
    registry_config_path: str | Path,
    candidate_root: str | Path,
    tracker_auditor: Optional[Callable[[str, str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    selector = RuleBasedSourceSelector(
        source_config_dir=Path.cwd() / "configs" / "sources",
        planner_skills_config=Path.cwd() / "configs" / "skills.yaml",
    )
    request = _request_for_action(action_id, description)
    generator = CandidateGenerator(
        candidate_root=candidate_root,
        runtime_config_path=registry_config_path,
    )
    auditor = tracker_auditor or (
        lambda library_root, entry: gmt_tracker_audit(
            library_root,
            entry,
            repo_root=Path.cwd(),
            skill=action_id,
            source_type="manual_clip",
            fps=30.0,
        )
    )
    result = DynamicSkillGenerator(
        candidate_generator=generator,
        tracker_auditor=auditor,
    ).generate_and_audit(request, selector.select(request), execute=True)
    return result.to_dict()


def _status_history(report: Dict[str, Any]) -> List[str]:
    return [str(item.get("status", "")) for item in (report.get("admission_history") or [])]


def _failure_stage_for_ingestion(report: Dict[str, Any]) -> Optional[str]:
    if str(report.get("final_status")) == "registry_admitted":
        return None
    history = _status_history(report)
    failure_reason = str(report.get("failure_reason") or "")
    if "retrieval validation failed" in failure_reason.lower():
        return "planner_retrieval_failed"
    if "representation_valid" not in history:
        return "qpos_validation_failed"
    if "runtime_valid" not in history and str(report.get("final_status")) == "quarantined":
        return "runtime_failed"
    if str(report.get("final_status")) == "runtime_valid" and failure_reason:
        return "promotion_failed"
    if str(report.get("final_status")) == "quarantined":
        return "qpos_validation_failed"
    return "promotion_failed"


def _clip_row_from_failure(
    *,
    source_path: str,
    source_clip_id: Optional[str],
    action_id: Optional[str],
    display_name: Optional[str],
    stage: str,
    reason: str,
    source_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "source_dataset": OPENHE_DATASET_NAME,
        "source_path": source_path,
        "source_clip_id": source_clip_id,
        "action_id": action_id,
        "display_name": display_name,
        "conversion_status": "failed",
        "runtime_completion_status": None,
        "expected_duration_s": None,
        "actual_duration_s": None,
        "fall_status": None,
        "safety_trigger_status": None,
        "joint_limit_violations": None,
        "tracking_error_mean": None,
        "tracking_error_max": None,
        "root_height_deviation": None,
        "max_roll": None,
        "max_pitch": None,
        "root_speed_mean": None,
        "root_speed_max": None,
        "foot_slip_total": None,
        "foot_slip_mean_step": None,
        "foot_slip_max_step": None,
        "planner_retrieval_status": None,
        "candidate_generation_status": None,
        "final_status": None,
        "failure_stage": stage,
        "failure_reason": reason,
        "approved_asset_path": None,
        "video_path": None,
        "named_ingestion_report_path": None,
        "admission_report_path": None,
        "promotion_report_path": None,
        "registry_path": None,
        "registry_entry": None,
        "source_metadata": source_metadata or {},
    }


def run_openhe_g1_onboardbench(
    *,
    raw_root: str | Path,
    normalized_root: str | Path,
    output_root: str | Path,
    approved_root: str | Path,
    registry_config_path: str | Path,
    apply: bool = False,
    validate_runtime: bool = True,
    validate_retrieval: bool = False,
    render: bool = False,
    limit: Optional[int] = None,
    manifest_path: str | Path | None = None,
    dataset_revision: str = OPENHE_DATASET_REVISION,
    runner_factory: Optional[Callable[[bool], Any]] = None,
    tracker_auditor: Optional[Callable[[str, str], Dict[str, Any]]] = None,
) -> OpenHEBenchmarkRunResult:
    root = Path(output_root)
    reports_root = root / "reports"
    per_clip_root = reports_root / "per_clip"
    review_root = root / "review"
    registry_root = root / "benchmark_registry"
    registry_root.mkdir(parents=True, exist_ok=True)
    registry_path = registry_root / "verified_registry.json"
    if not registry_path.exists():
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
    config_path = write_isolated_registry_config(
        registry_config_path=registry_config_path,
        registry_path=registry_path,
    )
    manifest = load_openhe_manifest(manifest_path)
    pending_root = root / "pending_assets"
    clips = discover_openhe_pickles(raw_root, limit=limit)
    clip_rows: List[Dict[str, Any]] = []

    for path in clips:
        seed_payload = None
        try:
            seed_payload = _load_openhe_pickle(path)
            source_clip_id = str(next(iter(seed_payload)))
        except Exception:
            source_clip_id = None
        override = _manifest_override(manifest, path, source_clip_id)
        normalized = normalize_openhe_clip(
            path,
            normalized_root=normalized_root,
            dataset_revision=dataset_revision,
            manifest_entry=override,
        )
        if normalized["status"] != "normalized":
            row = _clip_row_from_failure(
                source_path=str(path),
                source_clip_id=normalized.get("source_clip_id"),
                action_id=None,
                display_name=None,
                stage=str(normalized["failure_stage"]),
                reason=str(normalized["failure_reason"]),
            )
            clip_rows.append(row)
            _write_json(per_clip_root / f"{path.stem}.json", row)
            continue

        action_id = str(normalized["action_id"])
        try:
            report = run_named_g1_qpos_ingestion(
                input_path=normalized["normalized_path"],
                action_id=action_id,
                display_name=str(normalized["display_name"]),
                aliases=list(override.get("aliases") or normalized["aliases"]),
                semantic_type=str(override.get("semantic_type") or "skill"),
                fps=float(normalized["fps"]),
                description=str(override.get("description") or normalized["description"]),
                side=override.get("side"),
                direction=override.get("direction"),
                entry_metadata=override.get("entry_metadata"),
                exit_metadata=override.get("exit_metadata"),
                reviewer_note=str(override.get("reviewer_note") or "OpenHE benchmark onboarding."),
                pending_root=pending_root,
                approved_root=approved_root,
                registry_config_path=config_path,
                output_dir=reports_root / "named_ingestion",
                admission_output_dir=reports_root / "admission",
                callable_config_path=root / "skills.yaml",
                planner_config_path=root / "skills.yaml",
                apply=apply,
                override=bool(override.get("override", False)),
                validate_runtime=validate_runtime,
                validate_retrieval=False,
                render=render,
                runner_factory=runner_factory,
            ).to_dict()
        except Exception as exc:  # noqa: BLE001
            row = _clip_row_from_failure(
                source_path=str(path),
                source_clip_id=normalized["source_clip_id"],
                action_id=action_id,
                display_name=str(normalized["display_name"]),
                stage="promotion_failed",
                reason=str(exc),
                source_metadata=normalized["source_metadata"],
            )
            clip_rows.append(row)
            _write_json(per_clip_root / f"{action_id}.json", row)
            continue

        retrieval = None
        if apply and validate_retrieval and report.get("final_status") == "registry_admitted":
            try:
                retrieval = validate_planner_retrieval(
                    action_id=action_id,
                    description=str(normalized["description"]),
                    registry_config_path=config_path,
                    candidate_root=reports_root / "candidate_validation",
                    tracker_auditor=tracker_auditor,
                )
            except Exception as exc:  # noqa: BLE001
                retrieval = {
                    "status": "failed",
                    "failure_reason": str(exc),
                }

        metrics = dict(report.get("runtime_metrics") or {})
        retrieval_status = (retrieval or {}).get("status")
        failure_stage = _failure_stage_for_ingestion(report)
        failure_reason = report.get("failure_reason")
        if retrieval is not None and retrieval_status != "inserted":
            failure_stage = "planner_retrieval_failed"
            failure_reason = (retrieval or {}).get("failure_reason") or str(retrieval)

        row = {
            "source_dataset": OPENHE_DATASET_NAME,
            "source_path": str(path),
            "source_clip_id": normalized["source_clip_id"],
            "action_id": action_id,
            "display_name": report["display_name"],
            "conversion_status": "normalized",
            "runtime_completion_status": metrics.get("clip_completion_status"),
            "expected_duration_s": normalized["duration_s"],
            "actual_duration_s": metrics.get("rollout_duration_s"),
            "fall_status": metrics.get("fell"),
            "safety_trigger_status": metrics.get("safety_trigger_status"),
            "joint_limit_violations": metrics.get("joint_limit_violations"),
            "tracking_error_mean": metrics.get("tracking_error_mean"),
            "tracking_error_max": metrics.get("tracking_error_max"),
            "root_height_deviation": metrics.get("root_height_deviation"),
            "max_roll": metrics.get("max_roll"),
            "max_pitch": metrics.get("max_pitch"),
            "root_speed_mean": ((metrics.get("root_linear_velocity") or {}).get("mean")),
            "root_speed_max": ((metrics.get("root_linear_velocity") or {}).get("max")),
            "foot_slip_total": ((metrics.get("foot_slip") or {}).get("total")),
            "foot_slip_mean_step": ((metrics.get("foot_slip") or {}).get("mean_step")),
            "foot_slip_max_step": ((metrics.get("foot_slip") or {}).get("max_step")),
            "planner_retrieval_status": retrieval_status,
            "candidate_generation_status": retrieval_status,
            "final_status": report.get("final_status"),
            "failure_stage": failure_stage,
            "failure_reason": failure_reason,
            "approved_asset_path": report.get("approved_asset_path"),
            "video_path": ((report.get("runtime_metrics") or {}).get("video_path")) or None,
            "named_ingestion_report_path": report.get("output_report_path"),
            "admission_report_path": report.get("admission_report_path"),
            "promotion_report_path": report.get("promotion_report_path"),
            "registry_path": report.get("registry_path"),
            "registry_entry": report.get("registry_entry"),
            "source_metadata": normalized["source_metadata"],
            "review_spec": report.get("review_spec"),
            "retrieval_validation": retrieval,
        }
        clip_rows.append(row)
        _write_json(per_clip_root / f"{action_id}.json", row)

    total = len(clip_rows)
    normalized_clips = sum(1 for row in clip_rows if row["conversion_status"] == "normalized")
    runtime_valid_clips = sum(1 for row in clip_rows if row["final_status"] in {"runtime_valid", "registry_admitted"})
    registry_admitted_clips = sum(1 for row in clip_rows if row["final_status"] == "registry_admitted")
    planner_callable_clips = sum(1 for row in clip_rows if row["planner_retrieval_status"] == "inserted")
    source_import_failures = sum(1 for row in clip_rows if row["failure_stage"] == "source_import_failed")
    qpos_validated_clips = sum(1 for row in clip_rows if row["conversion_status"] == "normalized" and row["failure_stage"] not in {"qpos_validation_failed"})
    failure_counts = {stage: 0 for stage in FAILURE_STAGES}
    for row in clip_rows:
        stage = row.get("failure_stage")
        if stage in failure_counts:
            failure_counts[stage] += 1
    grouped = {
        OPENHE_DATASET_NAME: {
            "total_clips": total,
            "normalized_clips": normalized_clips,
            "runtime_valid_clips": runtime_valid_clips,
            "registry_admitted_clips": registry_admitted_clips,
            "planner_callable_clips": planner_callable_clips,
        }
    }
    summary_json_path = reports_root / "summary.json"
    summary_csv_path = reports_root / "summary.csv"
    summary_md_path = reports_root / "summary.md"
    failure_breakdown_path = reports_root / "failure_breakdown.json"
    tracker_metrics_path = reports_root / "tracker_metrics.csv"
    registry_admission_table_path = reports_root / "registry_admission.csv"
    summary = {
        "generated_at": _utcnow(),
        "dataset": OPENHE_DATASET_NAME,
        "dataset_revision": dataset_revision,
        "raw_root": str(Path(raw_root)),
        "normalized_root": str(Path(normalized_root)),
        "output_root": str(root),
        "approved_root": str(Path(approved_root)),
        "registry_config_path": str(config_path),
        "registry_path": str(registry_path),
        "review_root": str(review_root),
        "totals": {
            "total_clips": total,
            "normalized_clips": normalized_clips,
            "runtime_valid_clips": runtime_valid_clips,
            "registry_admitted_clips": registry_admitted_clips,
            "planner_callable_clips": planner_callable_clips,
        },
        "rates": {
            "source_import_rate": float((total - source_import_failures) / total) if total else 0.0,
            "qpos_validation_rate": float(qpos_validated_clips / normalized_clips) if normalized_clips else 0.0,
            "named_onboarding_success_rate": float(registry_admitted_clips / total) if total else 0.0,
            "isolated_tracker_success_rate": float(runtime_valid_clips / normalized_clips) if normalized_clips else 0.0,
            "planner_callability_rate": float(planner_callable_clips / registry_admitted_clips) if registry_admitted_clips else 0.0,
        },
        "failure_counts": failure_counts,
        "grouped_results": grouped,
        "clips": clip_rows,
        "summary_path": str(summary_json_path),
        "summary_csv_path": str(summary_csv_path),
        "summary_md_path": str(summary_md_path),
        "failure_breakdown_path": str(failure_breakdown_path),
        "tracker_metrics_path": str(tracker_metrics_path),
        "registry_admission_table_path": str(registry_admission_table_path),
    }
    _write_json(summary_json_path, summary)
    _write_csv(summary_csv_path, clip_rows)
    _write_summary_md(summary_md_path, summary)
    _write_json(
        failure_breakdown_path,
        {
            "generated_at": summary["generated_at"],
            "failure_counts": failure_counts,
            "failed_clips": [row for row in clip_rows if row["failure_stage"]],
        },
    )
    _write_csv(
        tracker_metrics_path,
        [
            {
                "action_id": row["action_id"],
                "runtime_completion_status": row["runtime_completion_status"],
                "tracking_error_mean": row["tracking_error_mean"],
                "tracking_error_max": row["tracking_error_max"],
                "root_height_deviation": row["root_height_deviation"],
                "max_roll": row["max_roll"],
                "max_pitch": row["max_pitch"],
                "root_speed_mean": row["root_speed_mean"],
                "root_speed_max": row["root_speed_max"],
                "foot_slip_total": row["foot_slip_total"],
                "foot_slip_mean_step": row["foot_slip_mean_step"],
                "foot_slip_max_step": row["foot_slip_max_step"],
                "joint_limit_violations": row["joint_limit_violations"],
                "fall_status": row["fall_status"],
                "safety_trigger_status": row["safety_trigger_status"],
            }
            for row in clip_rows
            if row["conversion_status"] == "normalized"
        ],
    )
    _write_csv(
        registry_admission_table_path,
        [
            {
                "action_id": row["action_id"],
                "display_name": row["display_name"],
                "approved_asset_path": row["approved_asset_path"],
                "registry_path": row["registry_path"],
                "planner_retrieval_status": row["planner_retrieval_status"],
            }
            for row in clip_rows
            if row["final_status"] == "registry_admitted"
        ],
    )
    return OpenHEBenchmarkRunResult(
        summary_path=str(summary_json_path),
        summary_csv_path=str(summary_csv_path),
        summary_md_path=str(summary_md_path),
        failure_breakdown_path=str(failure_breakdown_path),
        tracker_metrics_path=str(tracker_metrics_path),
        registry_admission_table_path=str(registry_admission_table_path),
        registry_config_path=str(config_path),
        registry_path=str(registry_path),
    )


def load_openhe_benchmark_summary(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def replay_skill_asset(
    *,
    approved_asset_path: str | Path,
    registry_config_path: str | Path,
    render: bool = True,
) -> Dict[str, Any]:
    asset = Path(approved_asset_path)
    if not asset.exists():
        raise ValueError(f"approved asset missing: {asset}")
    motion = load_skill(str(asset.parent), asset.name)
    runtime_config = yaml.safe_load(Path(registry_config_path).read_text(encoding="utf-8")) or {}
    gmt = runtime_config.get("gmt") or {}
    runner = GMTTrackingRunner(
        gmt_root=gmt["root"],
        robot=gmt.get("robot", "g1"),
        device=gmt.get("device", "auto"),
        model_path=gmt.get("model_path"),
        policy_path=gmt.get("policy_path"),
        fall_config=runtime_config.get("fall_detection"),
        render=True if render else None,
    )
    reference_frames = ReferenceFrames(
        fps=float(motion.fps),
        root_pos=motion.root_pos.astype(np.float32),
        root_rot=motion.root_rot.astype(np.float32),
        dof_pos=motion.dof_pos.astype(np.float32),
        local_body_pos=motion.local_body_pos.astype(np.float32) if motion.local_body_pos is not None else None,
    )
    runner.initialize()
    runner.reset_to_reference_frame(reference_frames)
    track_result = runner.track(reference_frames, capture_step_trace=True, segment_label=motion.name)
    final_state = runner.get_robot_state() if hasattr(runner, "get_robot_state") else None
    metrics = _build_runtime_metrics(track_result, reference_frames, motion, runtime_config, final_state=final_state)
    return {
        "success": bool(track_result.success),
        "failed_reason": getattr(track_result, "failed_reason", None),
        "metrics": metrics,
        "video_path": getattr(track_result, "video_path", None),
    }


def replay_benchmark_review(
    *,
    benchmark_report: str | Path,
    include: Sequence[str] = ("passed", "failed"),
    render: bool = False,
    pause: bool = False,
    command_inputs: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    summary = load_openhe_benchmark_summary(benchmark_report)
    include_set = {str(item).strip().lower() for item in include}
    clips = []
    for row in summary.get("clips") or []:
        status = "passed" if row.get("planner_retrieval_status") == "inserted" else "failed"
        if status in include_set:
            clips.append(dict(row))

    commands: Iterator[str]
    if command_inputs is None:
        commands = iter(())
    else:
        commands = iter(command_inputs)

    def read_input(prompt: str) -> str:
        if command_inputs is None:
            return input(prompt)
        try:
            return next(commands)
        except StopIteration:
            return "q"

    entries = []
    for clip in clips:
        print(json.dumps(
            {
                "action_id": clip.get("action_id"),
                "display_name": clip.get("display_name"),
                "original_clip_id": clip.get("source_clip_id"),
                "source_dataset": clip.get("source_dataset"),
                "runtime_status": clip.get("runtime_completion_status"),
                "tracking_error_mean": clip.get("tracking_error_mean"),
                "tracking_error_max": clip.get("tracking_error_max"),
                "final_duration_s": clip.get("actual_duration_s"),
                "approved_asset_path": clip.get("approved_asset_path"),
                "video_path": clip.get("video_path"),
            },
            indent=2,
        ))
        replay = None
        if render and clip.get("approved_asset_path"):
            replay = replay_skill_asset(
                approved_asset_path=clip["approved_asset_path"],
                registry_config_path=summary["registry_config_path"],
                render=True,
            )
            if pause:
                read_input("Press Enter for next replay...")
        entry = {
            "action_id": clip.get("action_id"),
            "display_name": clip.get("display_name"),
            "source_clip_id": clip.get("source_clip_id"),
            "flags": [],
            "note": "",
            "replay": replay,
        }
        while True:
            command = read_input("[Enter] next | q quit | s semantic_match | t tracking_complete | v visual_issue | n note > ").strip().lower()
            if command == "q":
                entries.append(entry)
                result = {
                    "benchmark_report": str(benchmark_report),
                    "generated_at": _utcnow(),
                    "entries": entries,
                }
                manual_path = Path(summary["review_root"]) / "manual_review.json"
                _write_json(manual_path, result)
                return {"manual_review_path": str(manual_path), "entries": entries}
            if command == "":
                break
            if command == "s":
                entry["flags"].append("semantic_match")
                continue
            if command == "t":
                entry["flags"].append("tracking_complete")
                continue
            if command == "v":
                entry["flags"].append("visual_issue")
                continue
            if command == "n":
                entry["note"] = read_input("note> ")
                continue
        entries.append(entry)

    result = {
        "benchmark_report": str(benchmark_report),
        "generated_at": _utcnow(),
        "entries": entries,
    }
    manual_path = Path(summary["review_root"]) / "manual_review.json"
    _write_json(manual_path, result)
    return {"manual_review_path": str(manual_path), "entries": entries}
