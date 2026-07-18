"""One-command external motion source onboarding into imported Skill assets."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from fnmatch import fnmatch
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import yaml

from source_adapter.feature_extraction import populate_skill_features
from source_adapter.motion_profile import populate_motion_profile
from source_adapter.semantic_enrichment import apply_semantic_enrichment
from source_adapter.onboarding.source_integration_plan import (
    SourceIntegrationPlan,
    validate_source_integration_plan,
)
from source_adapter.skill import load_skill, save_skill
from source_adapter.diffusion.diffusion_formats import DiffusionMotionFormatDetector
from source_adapter.diffusion.diffusion_parsers import parse_diffusion_motion
from source_adapter.diffusion.diffusion_retarget_registry import RetargeterRegistry
from source_adapter.diffusion.humanml3d_retarget import RIGHT_ARM_JOINTS, SUPPORTED_PROFILE
from source_adapter.qpos.g1_qpos_named_ingestion import (
    run_named_g1_qpos_ingestion,
)
from source_adapter.diffusion.gmr_retarget import GMRRetargetAdapter
from source_adapter.qpos.openhe_g1_import import (
    _contract_verdict,
    _parse_execution_contract,
    _resolve_target_id,
    build_g1_local_body_pos,
)
from source_adapter.qpos.openhe_g1_onboardbench import (
    normalize_openhe_clip,
)
from source_adapter.diffusion.humanml3d_retarget import G1_DOF_INDICES
from task_plan.planner import PlannerError, RealLLMPlanner


RUNTIME_G1_JOINT_ORDER = [
    name for name, _ in sorted(G1_DOF_INDICES.items(), key=lambda item: item[1])
]
DEFAULT_ADAPTER_CONFIG = Path("configs") / "source_onboarding_adapters.yaml"
DEFAULT_GENERATED_ADAPTER_CONFIG = Path("configs") / "generated_source_onboarding_adapters.yaml"
SOURCE_DATA_EXTENSIONS = {".npy", ".npz", ".json", ".pkl", ".bvh"}
SIDEcar_EXTENSIONS = {".json", ".yaml", ".yml"}
SUPPORTED_CONTRACT_TYPES = {"upright", "floor_contact", "unknown"}
SUPPORTED_REGISTERED_ADAPTERS = {"openhe_g1_joblib_pkl_v1"}
SUPPORTED_HUMAN_RETARGET_FORMATS = {
    "xsens_bvh",
    "humanml3d_22_joint_positions",
}
FAILURE_STAGES = (
    "unlabeled_clip",
    "adapter_required",
    "retarget_route_unavailable",
    "source_incompatible",
    "source_semantics_uncertain",
    "qpos_validation_failed",
    "runtime_failed",
    "contract_failed",
    "import_failed",
)


@dataclass
class MotionSourceOnboardingRunResult:
    summary_path: str
    summary_csv_path: str
    summary_md_path: str
    failed_clips_path: str
    per_clip_root: str
    source_profile_path: str
    adapter_decision_path: str
    deepseek_plan_path: str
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
        "# Motion Source Onboarding",
        "",
        f"- discovered clips: {summary['totals']['discovered_clips']}",
        f"- imported clips: {summary['totals']['imported_clips']}",
        f"- manual contract review clips: {summary['totals']['manual_contract_review_clips']}",
        f"- unlabeled clips: {summary['totals']['unlabeled_clips']}",
        f"- failed clips: {summary['totals']['failed_clips']}",
        f"- apply: {summary['apply']}",
        f"- validate_runtime: {summary['validate_runtime']}",
        "",
        "## Failure Counts",
        "",
    ]
    for stage in FAILURE_STAGES:
        lines.append(f"- {stage}: {summary['failure_counts'].get(stage, 0)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _failure_row(
    *,
    clip_path: Path,
    source_clip_id: Optional[str],
    action_id: Optional[str],
    display_name: Optional[str],
    route: Optional[str],
    adapter_id: Optional[str],
    failure_stage: str,
    failure_reason: str,
    source_hash: str,
    per_clip_report_path: Path,
) -> Dict[str, Any]:
    return {
        "source_path": str(clip_path),
        "source_clip_id": source_clip_id,
        "action_id": action_id,
        "display_name": display_name,
        "route": route,
        "adapter_id": adapter_id,
        "final_status": "failed",
        "failure_stage": failure_stage,
        "failure_reason": failure_reason,
        "imported_asset_path": None,
        "source_hash": source_hash,
        "runtime_metrics": {},
        "source_metadata": {},
        "per_clip_report_path": str(per_clip_report_path),
    }


def _plain_data(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_plain_data(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _plain_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_data(item) for item in value]
    return value


def _slug(value: str) -> str:
    keep = [ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(value).strip().lower()]
    out = "".join(keep).strip("_")
    while "__" in out:
        out = out.replace("__", "_")
    if not out:
        raise ValueError("empty identifier")
    return out


def _display_name(action_id: str) -> str:
    return " ".join(token.capitalize() for token in str(action_id).replace("-", "_").split("_") if token)


def _source_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _report_file_path(
    per_clip_root: Path,
    *,
    clip_path: Path,
    source_hash: str,
    action_id: Optional[str] = None,
) -> Path:
    stem = _slug(action_id or clip_path.stem)
    unique = _json_hash(
        {
            "source_path": clip_path.as_posix(),
            "source_hash": str(source_hash),
        }
    )[:12]
    return per_clip_root / f"{stem}__{unique}.json"


def _work_asset_id(action_id: str, *, clip_path: Path, source_hash: str) -> str:
    unique = _json_hash(
        {
            "source_path": clip_path.as_posix(),
            "source_hash": str(source_hash),
        }
    )[:12]
    return f"sm_{unique}"


def _load_yaml(path: str | Path) -> Dict[str, Any]:
    target = Path(path)
    if not target.exists():
        return {}
    return yaml.safe_load(target.read_text(encoding="utf-8")) or {}


def _load_labels(path: str | Path) -> Dict[str, Any]:
    payload = _load_yaml(path)
    clips = payload.get("clips") or {}
    if not isinstance(clips, dict):
        raise ValueError("labels.yaml must contain a top-level clips mapping")
    return dict(clips)


def _label_entry(
    labels: Dict[str, Any],
    clip_path: Path,
    *,
    source_root: Path,
) -> Optional[Dict[str, Any]]:
    base_root = source_root if source_root.is_dir() else source_root.parent
    relative_candidates: List[str] = []
    try:
        rel = clip_path.relative_to(base_root)
        relative_candidates = [str(rel), rel.as_posix()]
    except ValueError:
        relative_candidates = []
    candidates: List[str] = []
    for key in [*relative_candidates, clip_path.name, clip_path.stem, str(clip_path), str(clip_path.as_posix())]:
        if key and key not in candidates:
            candidates.append(key)
    for key in candidates:
        if key not in labels:
            continue
        value = labels[key]
        if isinstance(value, str):
            return {"action_id": value}
        if isinstance(value, dict):
            return dict(value)
        raise ValueError(f"labels entry for {key!r} must be a string or mapping")
    return None


def _discover_clips(source_root: str | Path) -> List[Path]:
    root = Path(source_root)
    if root.is_file():
        return [root]
    clips: List[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if _is_sidecar_metadata_file(path):
            continue
        if suffix in {".md", ".markdown", ".txt", ".yaml", ".yml"}:
            continue
        if path.name.startswith("."):
            continue
        clips.append(path)
    return clips


def _is_sidecar_metadata_file(path: Path) -> bool:
    if path.suffix.lower() not in SIDEcar_EXTENSIONS:
        return False
    return any(path.with_suffix(ext).exists() for ext in SOURCE_DATA_EXTENSIONS if ext != path.suffix.lower())


def _readme_excerpt(root: Path) -> str:
    if root.is_file():
        root = root.parent
    for pattern in ("README*", "readme*"):
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            return path.read_text(encoding="utf-8", errors="replace")[:1200]
    return ""


def _split_patterns(value: Optional[str]) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _matches_any(path: Path, patterns: Sequence[str]) -> bool:
    if not patterns:
        return True
    rel = path.as_posix()
    return any(
        fnmatch(rel, pattern) or fnmatch(path.name, pattern) or fnmatch(path.stem, pattern)
        for pattern in patterns
    )


def _read_json_or_yaml(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        payload = yaml.safe_load(text) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected mapping payload")
    return payload


def _load_joblib_pickle(path: Path) -> Any:
    import pathlib

    try:
        import joblib  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "joblib is required to inspect .pkl motion sources"
        ) from exc
    original_posix = pathlib.PosixPath
    pathlib.PosixPath = pathlib.PurePosixPath
    try:
        return joblib.load(path)
    finally:
        pathlib.PosixPath = original_posix


def _inspect_file(path: Path, *, readme_excerpt: str) -> Dict[str, Any]:
    sidecar_metadata = _load_sidecar_metadata(path)
    profile: Dict[str, Any] = {
        "source_path": str(path),
        "relative_name": path.name,
        "extension": path.suffix.lower(),
        "readme_excerpt": readme_excerpt,
        "source_hash": _source_hash(path),
        "sample_loader": "binary",
        "sample_keys": [],
        "motion_keys": [],
        "field_shapes": {},
        "field_dtypes": {},
        "candidate_fields": {},
        "source_clip_id": None,
        "direct_g1_qpos_supported": False,
        "sidecar_fields": sorted(sidecar_metadata.keys()),
        "timing_candidates": {
            "fps": "fps" if "fps" in sidecar_metadata else None,
            "timestamps": "timestamps" if "timestamps" in sidecar_metadata else None,
        },
        "detected_motion_type": "unknown",
        "detected_required_parser": "",
        "detected_conversion_path": "",
        "detected_skeleton_type": "",
    }
    try:
        if path.suffix.lower() == ".npy":
            array = np.load(path)
            profile["sample_loader"] = "npy"
            profile["field_shapes"] = {"qpos": list(array.shape)}
            profile["field_dtypes"] = {"qpos": str(array.dtype)}
            profile["direct_g1_qpos_supported"] = bool(array.ndim == 2 and array.shape[1] == 30)
        elif path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=True) as payload:
                keys = list(payload.files)
                profile["sample_loader"] = "npz"
                profile["sample_keys"] = keys
                profile["field_shapes"] = {
                    key: list(np.asarray(payload[key]).shape)
                    for key in keys
                }
                profile["field_dtypes"] = {
                    key: str(np.asarray(payload[key]).dtype)
                    for key in keys
                }
                profile["candidate_fields"] = {
                    "qpos": "qpos" if "qpos" in keys else None,
                    "timestamps": "timestamps" if "timestamps" in keys else None,
                    "fps": "fps" if "fps" in keys else None,
                    "root_translation": "translation" if "translation" in keys else None,
                    "root_quaternion": "orientation" if "orientation" in keys else None,
                    "dof": "joints" if "joints" in keys else None,
                }
                qpos = np.asarray(payload["qpos"]) if "qpos" in keys else None
                profile["direct_g1_qpos_supported"] = bool(
                    qpos is not None and qpos.ndim == 2 and qpos.shape[1] == 30
                )
                if "source_clip_id" in keys:
                    profile["source_clip_id"] = str(np.asarray(payload["source_clip_id"]).reshape(()).item())
        elif path.suffix.lower() == ".json":
            payload = _read_json_or_yaml(path)
            keys = list(payload.keys())
            profile["sample_loader"] = "json"
            profile["sample_keys"] = keys
            profile["field_shapes"] = {
                key: list(np.asarray(payload[key]).shape)
                for key in keys
                if key in {"qpos", "qvel", "timestamps", "translation", "orientation", "joints"}
            }
            profile["field_dtypes"] = {
                key: str(np.asarray(payload[key]).dtype)
                for key in profile["field_shapes"]
            }
            qpos = np.asarray(payload.get("qpos")) if "qpos" in payload else None
            profile["candidate_fields"] = {
                "qpos": "qpos" if "qpos" in payload else None,
                "timestamps": "timestamps" if "timestamps" in payload else None,
                "fps": "fps" if "fps" in payload else None,
                "root_translation": "translation" if "translation" in payload else None,
                "root_quaternion": "orientation" if "orientation" in payload else None,
                "dof": "joints" if "joints" in payload else None,
            }
            profile["direct_g1_qpos_supported"] = bool(
                qpos is not None and qpos.ndim == 2 and qpos.shape[1] == 30
            )
            if payload.get("source_clip_id") is not None:
                profile["source_clip_id"] = str(payload["source_clip_id"])
        elif path.suffix.lower() == ".pkl":
            payload = _load_joblib_pickle(path)
            profile["sample_loader"] = "joblib_pkl"
            if isinstance(payload, dict) and payload:
                top_keys = list(payload.keys())
                profile["sample_keys"] = [str(item) for item in top_keys]
                first_key = str(top_keys[0])
                motion = payload[top_keys[0]]
                profile["source_clip_id"] = first_key
                if isinstance(motion, dict):
                    motion_keys = list(motion.keys())
                    profile["motion_keys"] = [str(item) for item in motion_keys]
                    profile["field_shapes"] = {
                        key: list(np.asarray(motion[key]).shape)
                        for key in motion_keys
                        if key in {"root_trans_offset", "root_rot", "dof", "fps", "timestamps"}
                    }
                    profile["field_dtypes"] = {
                        key: str(np.asarray(motion[key]).dtype)
                        for key in profile["field_shapes"]
                    }
            profile["candidate_fields"] = {
                "root_translation": "root_trans_offset" if "root_trans_offset" in profile["motion_keys"] else None,
                "root_quaternion": "root_rot" if "root_rot" in profile["motion_keys"] else None,
                "dof": "dof" if "dof" in profile["motion_keys"] else None,
                "fps": "fps" if "fps" in profile["motion_keys"] else None,
            }
        elif path.suffix.lower() == ".bvh":
            profile["sample_loader"] = "bvh"
    except Exception as exc:  # noqa: BLE001
        profile["inspection_error"] = str(exc)
    try:
        detection = DiffusionMotionFormatDetector().detect(str(path))
        profile["detected_motion_type"] = detection.detected_type.value
        profile["detected_required_parser"] = str(detection.required_parser)
        profile["detected_conversion_path"] = str(detection.required_conversion_path)
        profile["detected_skeleton_type"] = str((detection.metadata or {}).get("skeleton_type") or "")
    except Exception as exc:  # noqa: BLE001
        profile["detection_error"] = str(exc)
    fingerprint_payload = {
        "extension": profile["extension"],
        "sample_loader": profile["sample_loader"],
        "sample_keys": profile["sample_keys"],
        "motion_keys": profile["motion_keys"],
        "field_shapes": {key: _shape_signature(value) for key, value in profile["field_shapes"].items()},
        "candidate_fields": profile["candidate_fields"],
        "detected_motion_type": profile["detected_motion_type"],
        "detected_required_parser": profile["detected_required_parser"],
        "detected_skeleton_type": profile["detected_skeleton_type"],
    }
    profile["source_fingerprint"] = _json_hash(fingerprint_payload)
    return profile


def _shape_signature(shape: Any) -> List[Any]:
    dims = list(shape or [])
    if not dims:
        return []
    return ["T", *dims[1:]]


def _load_adapter_config(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    adapters = payload.get("adapters") or []
    return [dict(item) for item in adapters if isinstance(item, dict)]


def _load_sidecar_metadata(path: Path) -> Dict[str, Any]:
    for suffix in (".json", ".yaml", ".yml"):
        candidate = path.with_suffix(suffix)
        if not candidate.exists():
            continue
        try:
            payload = _read_json_or_yaml(candidate)
        except Exception:  # noqa: BLE001
            continue
        if any(key in payload for key in ("fps", "timestamps")):
            return payload
    return {}


def _match_adapter(profile: Dict[str, Any], adapters: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for adapter in adapters:
        matcher = dict(adapter.get("matcher") or {})
        ext = matcher.get("extension")
        if ext and str(ext).lower() != str(profile.get("extension") or "").lower():
            continue
        fingerprint = matcher.get("source_fingerprint")
        if fingerprint and str(fingerprint) != str(profile.get("source_fingerprint") or ""):
            continue
        required_motion_fields = list(matcher.get("required_motion_fields") or [])
        motion_keys = set(str(item) for item in profile.get("motion_keys") or [])
        if required_motion_fields and not set(required_motion_fields).issubset(motion_keys):
            continue
        detected_motion_type = matcher.get("detected_motion_type")
        if detected_motion_type and str(detected_motion_type) != str(profile.get("detected_motion_type") or ""):
            continue
        required_parser = matcher.get("required_parser")
        if required_parser and str(required_parser) != str(profile.get("detected_required_parser") or ""):
            continue
        skeleton_type = matcher.get("skeleton_type")
        if skeleton_type and str(skeleton_type) != str(profile.get("detected_skeleton_type") or ""):
            continue
        return adapter
    return None


def _default_planner() -> RealLLMPlanner:
    return RealLLMPlanner(dry_run=False, repo_root=Path.cwd())


def _planner_retry_hint(profile: Dict[str, Any]) -> Dict[str, Any]:
    candidate_fields = dict(profile.get("candidate_fields") or {})
    explicit_mapping_candidate = bool(
        candidate_fields.get("root_translation")
        and candidate_fields.get("root_quaternion")
        and candidate_fields.get("dof")
        and (candidate_fields.get("fps") or candidate_fields.get("timestamps"))
    )
    return {
        "explicit_declarative_mapping_candidate": explicit_mapping_candidate,
        "candidate_fields": candidate_fields,
        "field_shapes": dict(profile.get("field_shapes") or {}),
        "sample_loader": str(profile.get("sample_loader") or ""),
    }


def _deepseek_plan(
    *,
    planner: Any,
    profile: Dict[str, Any],
    labels_entry: Dict[str, Any],
) -> SourceIntegrationPlan:
    system = (
        "You are the HumaSkill motion-source router. Return only JSON. "
        "Do not infer action semantics. Do not invent joint order, quaternion order, "
        "coordinate systems, units, or retarget routes without evidence. "
        "Allowed routes: registered_adapter, direct_g1_qpos, human_retarget, declarative_mapping, unsupported. "
        "If unsupported, failure_status must be one of adapter_required, retarget_route_unavailable, "
        "source_incompatible, source_semantics_uncertain. "
        "Route requirements: registered_adapter requires adapter_id and source_format; "
        "direct_g1_qpos requires source_format; human_retarget requires source_format; "
        "declarative_mapping requires source_format plus mapping.root_translation_field, "
        "mapping.root_quaternion_field, mapping.dof_field, mapping.quaternion_order, "
        "and mapping.runtime_joint_order; unsupported requires failure_status and reason. "
        "If the inspected source explicitly exposes root translation, root quaternion, dof positions, "
        "and timing fields, prefer declarative_mapping over human_retarget."
    )
    user_payload = {
        "task": "Choose the safest source integration route for this external motion clip.",
        "action_id_from_user": labels_entry.get("action_id"),
        "source_profile": profile,
        "allowed_runtime_joint_order": RUNTIME_G1_JOINT_ORDER,
        "route_contract": {
            "unsupported_failure_statuses": [
                "adapter_required",
                "retarget_route_unavailable",
                "source_incompatible",
                "source_semantics_uncertain",
            ],
            "declarative_mapping_required_fields": [
                "root_translation_field",
                "root_quaternion_field",
                "dof_field",
                "quaternion_order",
                "runtime_joint_order",
            ],
        },
        "inspector_hints": _planner_retry_hint(profile),
    }
    user = json.dumps(user_payload, indent=2)
    try:
        return validate_source_integration_plan(
            _repair_route_payload_from_profile(planner.complete_json(system, user), profile)
        )
    except (ValueError, TypeError) as first_error:
        repair_payload = dict(user_payload)
        repair_payload["previous_validation_error"] = str(first_error)
        repair_payload["repair_instruction"] = (
            "Return a corrected JSON object that satisfies the route contract exactly. "
            "Do not choose human_retarget unless source_format is explicit. "
            "If evidence is insufficient, return unsupported with both failure_status and reason."
        )
        repair_user = json.dumps(
            repair_payload,
            indent=2,
        )
        return validate_source_integration_plan(
            _repair_route_payload_from_profile(planner.complete_json(system, repair_user), profile)
        )


def _fallback_route_reason(route: str) -> str:
    if route == "registered_adapter":
        return "local matcher selected a registered adapter"
    if route == "direct_g1_qpos":
        return "local inspection confirmed native G1 qpos layout"
    if route == "human_retarget":
        return "local inspection selected a supported human retarget route"
    if route == "declarative_mapping":
        return "local inspection confirmed explicit root, quaternion, dof, and timing fields"
    return ""


def _repair_route_payload_from_profile(payload: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, Any]:
    repaired = dict(payload or {})
    route = str(repaired.get("route") or "").strip()
    if route in {"registered_adapter", "direct_g1_qpos", "declarative_mapping"}:
        source_format = str(repaired.get("source_format") or "").strip()
        if not source_format:
            inferred = str(profile.get("sample_loader") or profile.get("extension") or "").strip()
            if inferred.startswith("."):
                inferred = inferred[1:]
            if inferred:
                repaired["source_format"] = inferred
    if route in {"registered_adapter", "direct_g1_qpos", "human_retarget", "declarative_mapping"}:
        reason = str(repaired.get("reason") or "").strip()
        if not reason:
            fallback = _fallback_route_reason(route)
            if fallback:
                repaired["reason"] = fallback
    return repaired


def _effective_fps(labels_entry: Dict[str, Any], source_fps: Optional[float]) -> float:
    if labels_entry.get("fps") is not None:
        return float(labels_entry["fps"])
    if source_fps is not None and float(source_fps) > 0.0:
        return float(source_fps)
    raise ValueError("timing metadata is required: provide fps/timestamps in source data, sidecar, or labels")


def _timing_overrides(path: Path, labels_entry: Dict[str, Any]) -> Dict[str, Any]:
    embedded = _embedded_timing(path)
    sidecar = _load_sidecar_metadata(path)
    payload: Dict[str, Any] = {}
    if labels_entry.get("fps") is not None:
        payload["fps"] = float(labels_entry["fps"])
    elif sidecar.get("fps") is not None:
        payload["fps"] = float(sidecar["fps"])
    elif embedded.get("fps") is not None:
        payload["fps"] = float(embedded["fps"])
    if labels_entry.get("timestamps") is not None:
        payload["timestamps"] = labels_entry["timestamps"]
    elif sidecar.get("timestamps") is not None:
        payload["timestamps"] = sidecar["timestamps"]
    elif embedded.get("timestamps") is not None:
        payload["timestamps"] = embedded["timestamps"]
    return payload


def _embedded_timing(path: Path) -> Dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=True) as payload:
            out: Dict[str, Any] = {}
            if "fps" in payload:
                out["fps"] = float(np.asarray(payload["fps"]).reshape(()).item())
            if "timestamps" in payload:
                out["timestamps"] = np.asarray(payload["timestamps"], dtype=np.float32).tolist()
            return out
    if suffix == ".json":
        payload = _read_json_or_yaml(path)
        out = {}
        if payload.get("fps") is not None:
            out["fps"] = float(payload["fps"])
        if payload.get("timestamps") is not None:
            out["timestamps"] = payload["timestamps"]
        return out
    return {}


def _embedded_source_metadata(path: Path) -> Dict[str, Any]:
    suffix = path.suffix.lower()
    passthrough_keys = {
        "robot",
        "joint_order",
        "prompt",
        "source_dataset",
        "source_dataset_revision",
        "source_original_file_name",
        "source_clip_id",
        "source_metadata_json",
    }
    if suffix == ".npz":
        with np.load(path, allow_pickle=True) as payload:
            out: Dict[str, Any] = {}
            for key in passthrough_keys:
                if key not in payload:
                    continue
                value = np.asarray(payload[key])
                out[key] = _plain_data(value.reshape(()).item() if value.ndim == 0 else value.tolist())
            return out
    if suffix == ".json":
        payload = _read_json_or_yaml(path)
        return {key: _plain_data(payload[key]) for key in passthrough_keys if key in payload}
    return {}


def _infer_execution_contract(action_id: str, labels_entry: Dict[str, Any]) -> Dict[str, Any]:
    value = labels_entry.get("execution_contract")
    if value not in (None, "", {}):
        return _parse_execution_contract(value)
    # ponytail: default unknown unless labels.yaml states the contract explicitly;
    # if users need automatic contract labeling later, add a reviewed manifest field, not action_id heuristics.
    return {"type": "unknown"}


def _normalizer_overrides_for_contract(contract: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    contract_type = str((contract or {}).get("type") or "unknown").strip().lower()
    if contract_type not in {"floor_contact", "unknown"}:
        return None
    # ponytail: keep the relaxation as small as possible so floor-contact and
    # unknown motions reach contract validation; tighten or split this if real
    # clips need a separate unknown-vs-floor policy.
    return {"min_root_height": 0.0}


def _fall_overrides_for_contract(contract: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    contract_type = str((contract or {}).get("type") or "unknown").strip().lower()
    if contract_type not in {"floor_contact", "unknown"}:
        return None
    # ponytail: relax the runtime fall floor to the reference's own min root height
    # (minus a small margin) so floor-contact/unknown motions are not terminated at
    # frame 0 by the upright 0.20 m fall gate. Admission runs the guardrail: it only
    # lowers the floor, never raises it, so upright clips keep the 0.20 m default.
    return {"floor_from_reference": True, "floor_margin": 0.05}


def _load_mapping_payload(path: Path) -> Dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=True) as payload:
            return {key: payload[key] for key in payload.files}
    if suffix == ".json":
        return _read_json_or_yaml(path)
    if suffix == ".pkl":
        payload = _load_joblib_pickle(path)
        if isinstance(payload, dict) and payload:
            first_key = next(iter(payload))
            first = payload[first_key]
            if isinstance(first, dict):
                return dict(first)
        raise ValueError("joblib mapping sources must contain a single clip mapping")
    raise ValueError(f"unsupported declarative mapping source: {path.suffix}")


def _validate_human_retarget_source_format(source_format: str) -> str:
    resolved = str(source_format or "").strip()
    if resolved not in SUPPORTED_HUMAN_RETARGET_FORMATS:
        raise ValueError(
            f"retarget_route_unavailable: unsupported human retarget source_format {resolved or '<empty>'}"
        )
    return resolved


def _validate_direct_g1_qpos_profile(profile: Dict[str, Any]) -> None:
    if not bool(profile.get("direct_g1_qpos_supported")):
        raise ValueError(
            f"source_incompatible: source is not a validated native G1 qpos clip "
            f"(detected loader={profile.get('sample_loader')!r}, shape={profile.get('field_shapes', {}).get('qpos')!r})"
        )


def _convert_with_registered_adapter(
    *,
    adapter_id: str,
    path: Path,
    output_root: Path,
    action_id: str,
    display_name: str,
    description: str,
    aliases: Sequence[str],
    output_name: str,
) -> Dict[str, Any]:
    if adapter_id == "openhe_g1_joblib_pkl_v1":
        return normalize_openhe_clip(
            path,
            normalized_root=output_root,
            manifest_entry={
                "action_id": action_id,
                "display_name": display_name,
                "aliases": list(aliases),
                "description": description,
            },
            normalized_name=output_name,
        )
    raise ValueError(f"adapter_required: unsupported registered adapter {adapter_id or '<empty>'}")


def _convert_with_mapping(
    *,
    path: Path,
    plan: SourceIntegrationPlan,
    labels_entry: Dict[str, Any],
    output_root: Path,
    output_name: Optional[str] = None,
) -> Dict[str, Any]:
    payload = _load_mapping_payload(path)
    mapping = dict(plan.mapping)
    if not mapping.get("quaternion_order") and "quaternion_order" in payload:
        mapping["quaternion_order"] = str(np.asarray(payload["quaternion_order"]).reshape(()).item())
    if not mapping.get("coordinate_transform") and "coordinate_transform" in payload:
        mapping["coordinate_transform"] = str(np.asarray(payload["coordinate_transform"]).reshape(()).item())
    if not mapping.get("fps_field") and "fps" in payload:
        mapping["fps_field"] = "fps"
    if not mapping.get("timestamps_field") and "timestamps" in payload:
        mapping["timestamps_field"] = "timestamps"
    runtime_joint_order_value = mapping.get("runtime_joint_order")
    if isinstance(runtime_joint_order_value, str) and runtime_joint_order_value in payload:
        mapping.setdefault("joint_order_field", runtime_joint_order_value)
        mapping["runtime_joint_order"] = [str(item) for item in np.asarray(payload[runtime_joint_order_value]).tolist()]
    root_pos = np.asarray(payload[mapping["root_translation_field"]], dtype=np.float32)
    root_quat = np.asarray(payload[mapping["root_quaternion_field"]], dtype=np.float32)
    dof = np.asarray(payload[mapping["dof_field"]], dtype=np.float32)
    if root_pos.ndim != 2 or root_pos.shape[1] != 3:
        raise ValueError("root translation must have shape (T, 3)")
    if root_quat.ndim != 2 or root_quat.shape[1] != 4:
        raise ValueError("root quaternion must have shape (T, 4)")
    if dof.ndim != 2 or dof.shape[1] != 23:
        raise ValueError("dof must have shape (T, 23)")
    if root_pos.shape[0] != root_quat.shape[0] or root_pos.shape[0] != dof.shape[0]:
        raise ValueError("root/dof frame counts must match")
    quat = root_quat.copy()
    if str(mapping["quaternion_order"]).lower() == "wxyz":
        quat = quat[:, [1, 2, 3, 0]]
    elif str(mapping["quaternion_order"]).lower() != "xyzw":
        raise ValueError("quaternion_order must be xyzw or wxyz")
    quat /= np.clip(np.linalg.norm(quat, axis=1, keepdims=True), 1e-6, None)
    source_joint_order = [str(item) for item in (mapping.get("source_joint_order") or payload.get(mapping.get("joint_order_field", ""), []))]
    runtime_joint_order = [str(item) for item in mapping["runtime_joint_order"]]
    if source_joint_order:
        index = {str(name): idx for idx, name in enumerate(source_joint_order)}
        dof = np.stack([dof[:, index[name]] for name in runtime_joint_order], axis=1).astype(np.float32)
    fps = _effective_fps(
        labels_entry,
        float(np.asarray(payload[mapping.get("fps_field", "fps")]).reshape(()).item())
        if mapping.get("fps_field") in payload
        else None,
    )
    qpos = np.concatenate([root_pos, quat.astype(np.float32), dof.astype(np.float32)], axis=1)
    qvel = np.asarray(payload["qvel"], dtype=np.float32) if "qvel" in payload else None
    output_root.mkdir(parents=True, exist_ok=True)
    out_path = output_root / f"{_slug(str(output_name or labels_entry['action_id']))}.npz"
    resolved_plan_payload = plan.to_dict()
    resolved_plan_payload["mapping"] = _plain_data(mapping)
    if not str(resolved_plan_payload.get("source_format") or "").strip():
        resolved_plan_payload["source_format"] = str(path.suffix.lower().lstrip("."))
    save_payload = {
        "qpos": qpos.astype(np.float32),
        "fps": np.float32(fps),
        "source_metadata_json": json.dumps(
            {
                "mapping_plan": resolved_plan_payload,
                "plan_version": plan.plan_version,
                "source_fields": sorted(payload.keys()),
                "source_joint_order": source_joint_order,
                "runtime_joint_order": runtime_joint_order,
            },
            sort_keys=True,
        ),
    }
    if qvel is not None:
        save_payload["qvel"] = qvel.astype(np.float32)
    np.savez(out_path, **save_payload)
    return {
        "normalized_path": str(out_path),
        "fps": float(fps),
        "source_clip_id": None,
        "resolved_mapping": _plain_data(mapping),
        "source_metadata": {
            "source_fields": sorted(payload.keys()),
            "source_joint_order": source_joint_order,
            "runtime_joint_order": runtime_joint_order,
        },
    }


def _convert_with_human_retarget(
    *,
    path: Path,
    labels_entry: Dict[str, Any],
    output_root: Path,
    retargeter_factory: Optional[Callable[[], Any]],
    source_format: str,
    retarget_profile: Optional[str] = None,
    output_name: Optional[str] = None,
) -> Dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    safe_output_name = _slug(str(output_name or labels_entry["action_id"]))
    out_path = output_root / f"{safe_output_name}.npz"
    if source_format == "xsens_bvh":
        adapter = retargeter_factory() if retargeter_factory is not None else GMRRetargetAdapter(repo_root=Path.cwd())
        result = adapter.retarget(
            source_motion=path,
            source_format="xsens_bvh",
            target_robot="g1_23dof",
            output_fps=_effective_fps(labels_entry, 30.0),
            skill_name=safe_output_name,
        )
        if result.get("status") != "ok":
            raise ValueError(result.get("reason") or "retarget_failed")
        np.savez(
            out_path,
            qpos=np.asarray(result["qpos"], dtype=np.float32),
            qvel=np.asarray(result["qvel"], dtype=np.float32),
            fps=np.float32(float(result["target_fps"])),
            source_metadata_json=json.dumps(
                {
                    "retarget_route": "gmr_xsens_bvh",
                    "diagnostics": result.get("diagnostics") or {},
                },
                sort_keys=True,
            ),
        )
        return {
            "normalized_path": str(out_path),
            "fps": float(result["target_fps"]),
            "source_clip_id": None,
            "source_metadata": {
                "retarget_route": "gmr_xsens_bvh",
                "diagnostics": result.get("diagnostics") or {},
            },
        }

    canonical = parse_diffusion_motion(str(path), DiffusionMotionFormatDetector().detect(str(path)), config=None)
    if retargeter_factory is not None:
        retargeted_motion = retargeter_factory().retarget(canonical)  # pragma: no cover
    else:
        config = type(
            "HumanRouteConfig",
            (),
            {
                "retarget_profile": str(retarget_profile or SUPPORTED_PROFILE),
                "skill_type": "upper_body_gesture",
                "base_library_root": "assets/actions/skills",
                "base_pose_skill": "stable_stand_bridge",
                "active_side": "right",
                "controlled_joints": list(RIGHT_ARM_JOINTS),
                "output_fps": _effective_fps(labels_entry, float(getattr(canonical, "fps", 20.0))),
            },
        )()
        retargeted_motion = RetargeterRegistry().convert(
            canonical,
            config=config,
            name=safe_output_name,
            source_asset=str(path),
            source_metadata={
                "retarget_route": "humanml3d_22_upper_body",
                "source_format": source_format,
            },
        )
    np.savez(
        out_path,
        qpos=np.asarray(retargeted_motion.qpos, dtype=np.float32),
        qvel=np.asarray(retargeted_motion.qvel, dtype=np.float32),
        fps=np.float32(float(retargeted_motion.fps)),
        source_metadata_json=json.dumps(
            {
                "retarget_route": "humanml3d_22_upper_body",
                "source_format": source_format,
                "retarget_profile": str(retarget_profile or SUPPORTED_PROFILE),
            },
            sort_keys=True,
        ),
    )
    return {
        "normalized_path": str(out_path),
        "fps": float(retargeted_motion.fps),
        "source_clip_id": None,
        "source_metadata": {
            "retarget_route": "humanml3d_22_upper_body",
            "source_format": source_format,
            "retarget_profile": str(retarget_profile or SUPPORTED_PROFILE),
        },
    }


def _clone_imported_skill(
    *,
    pending_skill_path: str,
    target_asset_id: str,
    skill_root: str | Path,
    overwrite_policy: str,
    raw_path: str,
    source_hash: str,
    normalized_input_hash: Optional[str],
    adapter_id: str,
    route: str,
    source_dataset_type: str,
    source_clip_id: Optional[str],
    source_fingerprint: str,
    plan: Optional[SourceIntegrationPlan],
    runtime_report: Dict[str, Any],
    execution_contract: Dict[str, Any],
    contract_status: str,
    contract_warnings: List[str],
    local_body_pos_payload: Dict[str, Any],
    source_metadata: Dict[str, Any],
    display_name: str,
    user_action_id: str,
    aliases: List[str],
    human_semantic: Optional[Dict[str, Any]] = None,
    resolved_mapping: Optional[Dict[str, Any]] = None,
) -> Path:
    pending_path = Path(pending_skill_path)
    motion = load_skill(str(pending_path.parent), pending_path.name)
    motion.name = target_asset_id
    motion.asset_id = target_asset_id
    motion.action_id = user_action_id
    motion.local_body_pos = np.asarray(local_body_pos_payload["local_body_pos"], dtype=np.float32)
    motion = populate_skill_features(motion)
    motion.source.original_asset = str(raw_path)
    effective_mapping = dict(resolved_mapping or (plan.mapping if plan is not None else {}) or {})
    quaternion_convention = str(
        effective_mapping.get("quaternion_order")
        or source_metadata.get("quaternion_order")
        or source_metadata.get("quaternion_convention")
        or ("xyzw" if route in {"direct_g1_qpos", "registered_adapter", "human_retarget"} else "")
    )
    joint_reorder_map = _plain_data(
        effective_mapping.get("runtime_joint_order")
        or source_metadata.get("reorder_map")
        or source_metadata.get("runtime_joint_order")
        or source_metadata.get("source_joint_order")
        or []
    )
    coordinate_transform = str(
        effective_mapping.get("coordinate_transform")
        or source_metadata.get("coordinate_transform")
        or "identity"
    )
    motion.source.metadata.update(_plain_data(dict(source_metadata)))
    motion.source.metadata.update(
        _plain_data({
            "source_dataset_type": source_dataset_type,
            "original_path": str(raw_path),
            "original_clip_id": source_clip_id,
            "source_hash": source_hash,
            "normalized_input_hash": normalized_input_hash,
            "source_fingerprint": source_fingerprint,
            "user_provided_action_id": user_action_id,
            "adapter_id": adapter_id,
            "route": route,
            "joint_map_version": "runtime_joint_order",
            "execution_contract": dict(execution_contract),
            "body_contact_summary": dict(local_body_pos_payload["body_contact_summary"]),
            "runtime_metrics": dict(runtime_report.get("runtime_metrics") or {}),
            "admission_history": list(runtime_report.get("admission_history") or []),
            "admission_report_path": runtime_report.get("admission_report_path"),
            "named_ingestion_report_path": runtime_report.get("output_report_path"),
            "retarget_route": source_metadata.get("retarget_route"),
            "plan_version": plan.plan_version if plan is not None else None,
            "deepseek_plan_hash": _json_hash(plan.to_dict()) if plan is not None else None,
            "deepseek_confidence": float(plan.confidence) if plan is not None else None,
            "deepseek_unresolved_assumptions": list(plan.unresolved_assumptions) if plan is not None else [],
            "quaternion_convention": quaternion_convention,
            "joint_reorder_map": joint_reorder_map,
            "coordinate_transform": coordinate_transform,
        })
    )
    motion.semantic_metadata.update(
        _plain_data({
            "admission_status": "runtime_valid",
            "display_name": display_name,
            "aliases": list(aliases),
            "user_provided_action_id": user_action_id,
            "semantic_source": "user_provided_label",
            "semantic_review_status": "pending",
            "planner_eligible": False,
            "transition_status": "unverified",
            "execution_contract": dict(execution_contract),
            "contract_validation_status": contract_status,
            "contract_validation_warnings": list(contract_warnings),
        })
    )
    motion.tracking.playability = {
        "status": contract_status,
        "runtime_validated": True,
    }
    motion.tracker_audit = _plain_data({
        "gmt_g1": {
            "status": contract_status,
            "source": "motion_source_onboarding",
            "runtime_metrics": dict(runtime_report.get("runtime_metrics") or {}),
        }
    })
    motion = populate_motion_profile(motion)
    motion = apply_semantic_enrichment(motion, human_semantic=human_semantic)
    target_dir = Path(skill_root) / target_asset_id
    if target_dir.exists() and overwrite_policy == "replace":
        shutil.rmtree(target_dir)
    return save_skill(motion, str(skill_root))


def _generic_named_ingestion_import(
    *,
    normalized_path: str | Path,
    raw_path: Path,
    labels_entry: Dict[str, Any],
    display_name: str,
    description: str,
    skill_root: str | Path,
    work_root: Path,
    report_root: Path,
    apply: bool,
    validate_runtime: bool,
    render: bool,
    overwrite_policy: str,
    runner_factory: Optional[Callable[[bool], Any]],
    local_body_pos_builder: Optional[Callable[[Any], Dict[str, Any]]],
    source_metadata: Dict[str, Any],
    adapter_id: str,
    route: str,
    source_dataset_type: str,
    source_fingerprint: str,
    plan: Optional[SourceIntegrationPlan],
    imported_ids: set[str],
    raw_source_hash: str,
    work_asset_id: str,
    timing_overrides: Optional[Dict[str, Any]] = None,
    resolved_mapping: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    action_id = _slug(str(labels_entry["action_id"]))
    aliases = [str(item) for item in (labels_entry.get("aliases") or [action_id])]
    human_semantic = labels_entry.get("semantic")
    contract = _infer_execution_contract(action_id, labels_entry)
    timing = dict(timing_overrides or {})
    fps = (
        None
        if timing.get("timestamps") is not None and timing.get("fps", source_metadata.get("fps")) is None and labels_entry.get("fps") is None
        else _effective_fps(labels_entry, timing.get("fps", source_metadata.get("fps")))
    )
    named = run_named_g1_qpos_ingestion(
        input_path=normalized_path,
        action_id=action_id,
        display_name=display_name,
        aliases=aliases,
        semantic_type="skill",
        fps=fps,
        timestamps=timing.get("timestamps"),
        description=description,
        pending_root=work_root / "pending_assets",
        approved_root=work_root / "approved_scratch",
        registry_config_path=work_root / "isolated_harness.yaml",
        output_dir=work_root / "named_ingestion",
        admission_output_dir=work_root / "admission",
        apply=False,
        validate_runtime=validate_runtime,
        validate_retrieval=False,
        render=render,
        runner_factory=runner_factory,
        normalizer_config_overrides=_normalizer_overrides_for_contract(contract),
        fall_config_overrides=_fall_overrides_for_contract(contract),
        asset_id_override=work_asset_id,
    ).to_dict()
    normalized_input_hash = str(named.get("source_hash") or "") or None
    history = [str(item.get("status") or "") for item in (named.get("admission_history") or [])]
    if str(named.get("final_status") or "") != "runtime_valid":
        return {
            "source_path": str(raw_path),
            "source_clip_id": source_metadata.get("source_clip_id"),
            "action_id": action_id,
            "asset_id": named.get("asset_id"),
            "work_asset_id": work_asset_id,
            "display_name": display_name,
            "route": route,
            "adapter_id": adapter_id,
            "final_status": "failed",
            "failure_stage": "qpos_validation_failed" if "representation_valid" not in history else "runtime_failed",
            "failure_reason": named.get("failure_reason"),
            "imported_asset_path": None,
            "source_hash": raw_source_hash,
            "normalized_input_hash": normalized_input_hash,
            "runtime_metrics": dict(named.get("runtime_metrics") or {}),
            "admission_report_path": named.get("admission_report_path"),
            "named_ingestion_report_path": named.get("output_report_path"),
        }
    motion = load_skill(str(Path(named["pending_skill_path"]).parent), Path(named["pending_skill_path"]).name)
    builder = local_body_pos_builder or build_g1_local_body_pos
    body_payload = builder(motion)
    verdict = _contract_verdict(
        execution_contract=contract,
        runtime_metrics=dict(named.get("runtime_metrics") or {}),
        body_contact_summary=dict(body_payload["body_contact_summary"]),
    )
    final_status = verdict["status"]
    failure_stage = verdict["failure_stage"]
    failure_reason = verdict["failure_reason"]
    imported_asset_path = None
    asset_id = str(named.get("asset_id") or work_asset_id)
    final_asset_id = asset_id
    if verdict["status"] != "failed":
        try:
            final_asset_id = _resolve_target_id(
                desired_action_id=asset_id,
                skill_root=skill_root,
                overwrite_policy=overwrite_policy,
                imported_ids=imported_ids,
            )
            imported_ids.add(final_asset_id)
            if apply:
                imported_asset_path = str(
                    _clone_imported_skill(
                        pending_skill_path=str(named["pending_skill_path"]),
                        target_asset_id=final_asset_id,
                        skill_root=skill_root,
                        overwrite_policy=overwrite_policy,
                        raw_path=str(raw_path),
                        source_hash=raw_source_hash,
                        normalized_input_hash=normalized_input_hash,
                        adapter_id=adapter_id,
                        route=route,
                        source_dataset_type=source_dataset_type,
                        source_clip_id=source_metadata.get("source_clip_id"),
                        source_fingerprint=source_fingerprint,
                        plan=plan,
                        runtime_report=named,
                        execution_contract=contract,
                        contract_status=final_status,
                        contract_warnings=list(verdict["warnings"]),
                        local_body_pos_payload=body_payload,
                        source_metadata=source_metadata,
                        display_name=display_name,
                        user_action_id=action_id,
                        aliases=aliases,
                        human_semantic=human_semantic,
                        resolved_mapping=resolved_mapping,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            final_status = "failed"
            failure_stage = "import_failed"
            failure_reason = str(exc)
    else:
        final_status = "failed"
    return {
        "source_path": str(raw_path),
        "source_clip_id": source_metadata.get("source_clip_id"),
        "action_id": action_id,
        "asset_id": final_asset_id,
        "work_asset_id": work_asset_id,
        "display_name": display_name,
        "route": route,
        "adapter_id": adapter_id,
        "final_status": final_status,
        "failure_stage": failure_stage,
        "failure_reason": failure_reason,
        "imported_asset_path": imported_asset_path,
        "source_hash": raw_source_hash,
        "normalized_input_hash": normalized_input_hash,
        "runtime_metrics": dict(named.get("runtime_metrics") or {}),
        "contract_warnings": list(verdict["warnings"]),
        "admission_report_path": named.get("admission_report_path"),
        "named_ingestion_report_path": named.get("output_report_path"),
        "source_metadata": source_metadata,
    }


def _write_runtime_config(path: Path) -> Path:
    payload = _load_yaml(Path.cwd() / "configs" / "harness.yaml")
    registry_path = path.parent / "empty_verified_registry.json"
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
    payload["verified_motion_registry"] = {
        "enabled": False,
        "planner_eligible_only": False,
        "registry_path": str(registry_path),
        "action_rules": [],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _persist_generated_adapter(path: Path, adapter: Dict[str, Any]) -> None:
    payload = _load_yaml(path)
    adapters = list(payload.get("adapters") or [])
    adapter_id = str(adapter.get("adapter_id") or "")
    updated = False
    for idx, item in enumerate(adapters):
        if not isinstance(item, dict):
            continue
        if str(item.get("adapter_id") or "") != adapter_id:
            continue
        adapters[idx] = adapter
        updated = True
        break
    if not updated:
        adapters.append(adapter)
    payload["adapters"] = adapters
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _adapter_source_fingerprint(adapter: Dict[str, Any]) -> str:
    matcher = dict(adapter.get("matcher") or {})
    source_profile = dict(adapter.get("source_profile") or {})
    return str(matcher.get("source_fingerprint") or source_profile.get("source_fingerprint") or "")


def _resolve_generated_adapter_id(
    *,
    requested_adapter_id: str,
    source_fingerprint: str,
    existing_adapters: Sequence[Dict[str, Any]],
) -> str:
    for item in existing_adapters:
        if not isinstance(item, dict):
            continue
        if _adapter_source_fingerprint(item) == str(source_fingerprint):
            existing_id = str(item.get("adapter_id") or "").strip()
            if existing_id:
                return existing_id
    base_id = str(requested_adapter_id or f"generated_{source_fingerprint[:12]}").strip()
    if not base_id:
        base_id = f"generated_{source_fingerprint[:12]}"
    candidate = base_id
    suffix = str(source_fingerprint[:8] or "source")
    counter = 1
    while True:
        conflict = None
        for item in existing_adapters:
            if not isinstance(item, dict):
                continue
            if str(item.get("adapter_id") or "") != candidate:
                continue
            conflict = item
            break
        if conflict is None:
            return candidate
        if _adapter_source_fingerprint(conflict) == str(source_fingerprint):
            return candidate
        candidate = f"{base_id}_{suffix}" if counter == 1 else f"{base_id}_{suffix}_{counter}"
        counter += 1


def _cached_generated_adapter(
    *,
    adapter_id: str,
    profile: Dict[str, Any],
    plan: SourceIntegrationPlan,
    resolved_mapping: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    route_payload: Dict[str, Any] = {
        "kind": str(plan.route),
        "source_format": plan.source_format,
        "plan_version": plan.plan_version,
        "confidence": float(plan.confidence),
        "reason": str(plan.reason),
        "unresolved_assumptions": list(plan.unresolved_assumptions),
    }
    if plan.route == "declarative_mapping":
        route_payload["mapping"] = dict(resolved_mapping or plan.mapping)
    elif plan.route == "human_retarget":
        route_payload["retarget_profile"] = str(plan.mapping.get("retarget_profile") or "")
    return {
        "adapter_id": adapter_id or f"generated_{profile['source_fingerprint'][:12]}",
        "matcher": {
            "extension": profile["extension"],
            "source_fingerprint": profile["source_fingerprint"],
        },
        "source_profile": {
            "sample_loader": profile.get("sample_loader"),
            "source_fingerprint": profile.get("source_fingerprint"),
            "candidate_fields": dict(profile.get("candidate_fields") or {}),
            "timing_candidates": dict(profile.get("timing_candidates") or {}),
            "field_shapes": dict(profile.get("field_shapes") or {}),
        },
        "route": route_payload,
    }


def run_motion_source_onboarding(
    *,
    source_root: str | Path,
    labels_path: str | Path,
    skill_root: str | Path,
    report_root: str | Path,
    apply: bool = False,
    validate_runtime: bool = True,
    render: bool = False,
    overwrite_policy: str = "reject",
    planner: Optional[Any] = None,
    runner_factory: Optional[Callable[[bool], Any]] = None,
    local_body_pos_builder: Optional[Callable[[Any], Dict[str, Any]]] = None,
    retargeter_factory: Optional[Callable[[], Any]] = None,
    builtin_adapter_registry_path: str | Path = DEFAULT_ADAPTER_CONFIG,
    generated_adapter_registry_path: str | Path = DEFAULT_GENERATED_ADAPTER_CONFIG,
    include: Optional[str] = None,
    exclude: Optional[str] = None,
) -> MotionSourceOnboardingRunResult:
    report_root = Path(report_root)
    work_root = report_root / "work"
    if work_root.exists():
        shutil.rmtree(work_root)
    labels = _load_labels(labels_path)
    source_root_path = Path(source_root)
    readme_excerpt = _readme_excerpt(source_root_path)
    per_clip_root = report_root / "per_clip_reports"
    source_profiles: List[Dict[str, Any]] = []
    adapter_decisions: List[Dict[str, Any]] = []
    deepseek_plans: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    imported_ids: set[str] = set()
    _write_runtime_config(work_root / "isolated_harness.yaml")
    builtin_adapters = _load_adapter_config(Path(builtin_adapter_registry_path))
    generated_adapters = _load_adapter_config(Path(generated_adapter_registry_path))
    include_patterns = _split_patterns(include)
    exclude_patterns = _split_patterns(exclude)

    for clip_path in _discover_clips(source_root):
        if include_patterns and not _matches_any(clip_path, include_patterns):
            continue
        if exclude_patterns and _matches_any(clip_path, exclude_patterns):
            continue
        profile = _inspect_file(clip_path, readme_excerpt=readme_excerpt)
        report_path = _report_file_path(
            per_clip_root,
            clip_path=clip_path,
            source_hash=str(profile["source_hash"]),
        )
        source_profiles.append(profile)
        try:
            labels_entry = _label_entry(labels, clip_path, source_root=source_root_path)
        except Exception as exc:  # noqa: BLE001
            row = _failure_row(
                clip_path=clip_path,
                source_clip_id=profile.get("source_clip_id"),
                action_id=None,
                display_name=None,
                route=None,
                adapter_id=None,
                failure_stage="import_failed",
                failure_reason=str(exc),
                source_hash=str(profile["source_hash"]),
                per_clip_report_path=report_path,
            )
            rows.append(row)
            _write_json(report_path, row)
            continue
        if labels_entry is None:
            row = {
                "source_path": str(clip_path),
                "source_clip_id": profile.get("source_clip_id"),
                "action_id": None,
                "display_name": None,
                "route": None,
                "adapter_id": None,
                "final_status": "unlabeled_clip",
                "failure_stage": "unlabeled_clip",
                "failure_reason": "clip missing from labels.yaml",
                "imported_asset_path": None,
                "source_hash": profile["source_hash"],
                "runtime_metrics": {},
                "per_clip_report_path": str(report_path),
            }
            rows.append(row)
            _write_json(report_path, row)
            continue
        if not labels_entry.get("action_id"):
            row = _failure_row(
                clip_path=clip_path,
                source_clip_id=profile.get("source_clip_id"),
                action_id=None,
                display_name=None,
                route=None,
                adapter_id=None,
                failure_stage="import_failed",
                failure_reason=f"{clip_path.name}: labels entry must contain action_id",
                source_hash=str(profile["source_hash"]),
                per_clip_report_path=report_path,
            )
            rows.append(row)
            _write_json(report_path, row)
            continue
        try:
            action_id = _slug(str(labels_entry["action_id"]))
        except Exception as exc:  # noqa: BLE001
            row = _failure_row(
                clip_path=clip_path,
                source_clip_id=profile.get("source_clip_id"),
                action_id=None,
                display_name=None,
                route=None,
                adapter_id=None,
                failure_stage="import_failed",
                failure_reason=f"{clip_path.name}: invalid action_id: {exc}",
                source_hash=str(profile["source_hash"]),
                per_clip_report_path=report_path,
            )
            rows.append(row)
            _write_json(report_path, row)
            continue
        work_asset_id = _work_asset_id(
            action_id,
            clip_path=clip_path,
            source_hash=str(profile["source_hash"]),
        )
        report_path = _report_file_path(
            per_clip_root,
            clip_path=clip_path,
            source_hash=str(profile["source_hash"]),
            action_id=action_id,
        )
        display_name = str(labels_entry.get("display_name") or _display_name(action_id))
        description = str(labels_entry.get("description") or display_name)

        plan: Optional[SourceIntegrationPlan] = None
        route = None
        adapter_id = None
        used_deepseek = False
        matched = _match_adapter(profile, generated_adapters) or _match_adapter(profile, builtin_adapters)
        matched_route = dict((matched or {}).get("route") or {})
        if profile.get("direct_g1_qpos_supported"):
            route = "direct_g1_qpos"
            adapter_id = "direct_g1_qpos_v1"
        elif matched is not None:
            route = str(matched_route.get("kind") or "")
            adapter_id = str(matched.get("adapter_id") or "")
            if route in {"declarative_mapping", "human_retarget"}:
                repaired_route = _repair_route_payload_from_profile(
                    {
                        "route": route,
                        "adapter_id": adapter_id,
                        "source_format": matched_route.get("source_format"),
                        "confidence": matched_route.get("confidence"),
                        "reason": matched_route.get("reason"),
                        "mapping": dict(matched_route.get("mapping") or {}),
                        "unresolved_assumptions": list(matched_route.get("unresolved_assumptions") or []),
                        "plan_version": matched_route.get("plan_version"),
                    },
                    profile,
                )
                plan = SourceIntegrationPlan(
                    route=route,
                    adapter_id=adapter_id,
                    source_format=str(repaired_route.get("source_format") or ""),
                    confidence=float(repaired_route.get("confidence") or 1.0),
                    reason=str(repaired_route.get("reason") or "matched generated adapter registry"),
                    mapping=dict(repaired_route.get("mapping") or {}),
                    unresolved_assumptions=[str(item) for item in (repaired_route.get("unresolved_assumptions") or [])],
                    plan_version=str(repaired_route.get("plan_version") or "source_integration_plan_v1"),
                )
        else:
            active_planner = planner or _default_planner()
            used_deepseek = True
            try:
                plan = _deepseek_plan(planner=active_planner, profile=profile, labels_entry=labels_entry)
            except (PlannerError, ValueError, TypeError) as exc:
                plan = SourceIntegrationPlan(
                    route="unsupported",
                    adapter_id="",
                    source_format=str(profile.get("sample_loader") or profile.get("extension") or ""),
                    confidence=0.0,
                    reason=str(exc),
                    mapping={},
                    failure_status="source_semantics_uncertain",
                    unresolved_assumptions=["planner output invalid or unavailable"],
                )
            route = str(plan.route)
            adapter_id = str(plan.adapter_id or "")
            if route in {"declarative_mapping", "human_retarget"}:
                adapter_id = _resolve_generated_adapter_id(
                    requested_adapter_id=adapter_id,
                    source_fingerprint=str(profile["source_fingerprint"]),
                    existing_adapters=[*builtin_adapters, *generated_adapters],
                )
                plan.adapter_id = adapter_id
            deepseek_plans.append(
                {
                    "source_path": str(clip_path),
                    "action_id": action_id,
                    "plan": plan.to_dict(),
                }
            )

        adapter_decision = {
            "source_path": str(clip_path),
            "action_id": action_id,
            "adapter_id": adapter_id,
            "route": route,
            "source_fingerprint": profile["source_fingerprint"],
            "used_deepseek": used_deepseek,
        }
        adapter_decisions.append(adapter_decision)

        try:
            if route == "registered_adapter":
                normalized = _convert_with_registered_adapter(
                    adapter_id=adapter_id,
                    path=clip_path,
                    output_root=work_root / "normalized_qpos",
                    action_id=action_id,
                    display_name=display_name,
                    description=description,
                    aliases=labels_entry.get("aliases") or [action_id],
                    output_name=work_asset_id,
                )
                if normalized.get("status") != "normalized":
                    raise ValueError(str(normalized.get("failure_reason") or "openhe normalization failed"))
            elif route == "direct_g1_qpos":
                _validate_direct_g1_qpos_profile(profile)
                timing = _timing_overrides(clip_path, labels_entry)
                normalized = {
                    "normalized_path": str(clip_path),
                    "fps": timing.get("fps"),
                    "timestamps": timing.get("timestamps"),
                    "source_clip_id": profile.get("source_clip_id"),
                    "source_metadata": {
                        "direct_g1_qpos": True,
                        "source_clip_id": profile.get("source_clip_id"),
                        "sidecar_fields": list(profile.get("sidecar_fields") or []),
                        **_embedded_source_metadata(clip_path),
                    },
                }
            elif route == "human_retarget":
                source_format = _validate_human_retarget_source_format(
                    str(
                        matched_route.get("source_format")
                        or (plan.source_format if plan is not None else "")
                        or "xsens_bvh"
                    )
                )
                normalized = _convert_with_human_retarget(
                    path=clip_path,
                    labels_entry=labels_entry,
                    output_root=work_root / "retargeted_qpos",
                    retargeter_factory=retargeter_factory,
                    source_format=source_format,
                    retarget_profile=str(
                        matched_route.get("retarget_profile")
                        or (plan.mapping.get("retarget_profile") if plan is not None else "")
                        or SUPPORTED_PROFILE
                    ),
                    output_name=work_asset_id,
                )
            elif route == "declarative_mapping":
                normalized = _convert_with_mapping(
                    path=clip_path,
                    plan=plan,
                    labels_entry=labels_entry,
                    output_root=work_root / "mapped_qpos",
                    output_name=work_asset_id,
                )
            elif route == "unsupported":
                row = {
                    "source_path": str(clip_path),
                    "source_clip_id": profile.get("source_clip_id"),
                    "action_id": action_id,
                    "work_asset_id": work_asset_id,
                    "display_name": display_name,
                    "route": route,
                    "adapter_id": adapter_id,
                    "final_status": "failed",
                    "failure_stage": str(plan.failure_status or "adapter_required"),
                    "failure_reason": str(plan.reason or "unsupported source"),
                    "imported_asset_path": None,
                    "source_hash": profile["source_hash"],
                    "runtime_metrics": {},
                    "source_metadata": {},
                    "per_clip_report_path": str(report_path),
                }
                rows.append(row)
                _write_json(report_path, row)
                continue
            else:
                raise ValueError(f"unsupported resolved route: {route}")
            source_metadata = dict(normalized.get("source_metadata") or {})
            source_metadata.update(
                {
                    "fps": float(normalized.get("fps")) if normalized.get("fps") is not None else None,
                    "source_clip_id": normalized.get("source_clip_id") or profile.get("source_clip_id"),
                    "source_fingerprint": profile["source_fingerprint"],
                }
            )
            resolved_mapping = (
                dict(normalized.get("resolved_mapping") or {})
                if route == "declarative_mapping"
                else None
            )
            row = _generic_named_ingestion_import(
                normalized_path=normalized["normalized_path"],
                raw_path=clip_path,
                labels_entry=labels_entry,
                display_name=display_name,
                description=description,
                skill_root=skill_root,
                work_root=work_root,
                report_root=report_root,
                apply=apply,
                validate_runtime=validate_runtime,
                render=render,
                overwrite_policy=overwrite_policy,
                runner_factory=runner_factory,
                local_body_pos_builder=local_body_pos_builder,
                source_metadata=source_metadata,
                adapter_id=adapter_id,
                route=route,
                source_dataset_type=str(profile.get("sample_loader") or profile.get("extension")),
                source_fingerprint=profile["source_fingerprint"],
                plan=plan,
                imported_ids=imported_ids,
                raw_source_hash=str(profile["source_hash"]),
                work_asset_id=work_asset_id,
                timing_overrides=_timing_overrides(clip_path, labels_entry),
                resolved_mapping=resolved_mapping,
            )
            if plan is not None and route in {"declarative_mapping", "human_retarget"} and row["final_status"] in {
                "imported",
                "manual_contract_review_required",
            }:
                adapter_payload = _cached_generated_adapter(
                    adapter_id=adapter_id,
                    profile=profile,
                    plan=plan,
                    resolved_mapping=resolved_mapping,
                )
                _persist_generated_adapter(Path(generated_adapter_registry_path), adapter_payload)
                generated_adapters.append(adapter_payload)
            row["per_clip_report_path"] = str(report_path)
            rows.append(row)
            _write_json(report_path, row)
        except Exception as exc:  # noqa: BLE001
            failure_reason = str(exc)
            lower_reason = failure_reason.lower()
            if "timing metadata is required" in lower_reason:
                failure_stage = "source_incompatible"
            elif "source_incompatible:" in lower_reason:
                failure_stage = "source_incompatible"
            elif "adapter_required:" in lower_reason:
                failure_stage = "adapter_required"
            elif "retarget_route_unavailable:" in lower_reason:
                failure_stage = "retarget_route_unavailable"
            else:
                failure_stage = "import_failed"
            row = {
                "source_path": str(clip_path),
                "source_clip_id": profile.get("source_clip_id"),
                "action_id": action_id,
                "work_asset_id": work_asset_id,
                "display_name": display_name,
                "route": route,
                "adapter_id": adapter_id,
                "final_status": "failed",
                "failure_stage": failure_stage,
                "failure_reason": failure_reason,
                "imported_asset_path": None,
                "source_hash": profile["source_hash"],
                "runtime_metrics": {},
                "source_metadata": {},
                "per_clip_report_path": str(report_path),
            }
            rows.append(row)
            _write_json(report_path, row)

    summary_path = report_root / "summary.json"
    summary_csv_path = report_root / "summary.csv"
    summary_md_path = report_root / "summary.md"
    failed_clips_path = report_root / "failed_clips.csv"
    source_profile_path = report_root / "source_profile.json"
    adapter_decision_path = report_root / "adapter_decision.json"
    deepseek_plan_path = report_root / "deepseek_plan.json"
    failure_counts = {stage: 0 for stage in FAILURE_STAGES}
    imported_clips = 0
    manual_contract_review_clips = 0
    unlabeled_clips = 0
    failed_clips = 0
    for row in rows:
        stage = row.get("failure_stage")
        if stage in failure_counts:
            failure_counts[stage] += 1
        status = str(row.get("final_status") or "")
        if status in {"imported", "manual_contract_review_required"}:
            imported_clips += 1
        if status == "manual_contract_review_required":
            manual_contract_review_clips += 1
        if status == "unlabeled_clip":
            unlabeled_clips += 1
        if status == "failed":
            failed_clips += 1
    summary = {
        "source_root": str(source_root_path),
        "labels_path": str(labels_path),
        "skill_root": str(Path(skill_root)),
        "report_root": str(report_root),
        "apply": bool(apply),
        "validate_runtime": bool(validate_runtime),
        "totals": {
            "discovered_clips": len(rows),
            "imported_clips": imported_clips,
            "manual_contract_review_clips": manual_contract_review_clips,
            "unlabeled_clips": unlabeled_clips,
            "failed_clips": failed_clips,
        },
        "failure_counts": failure_counts,
        "clips": rows,
        "adapter_decisions": adapter_decisions,
        "deepseek_plans": deepseek_plans,
        "source_profiles": source_profiles,
        "summary_path": str(summary_path),
        "summary_csv_path": str(summary_csv_path),
        "summary_md_path": str(summary_md_path),
        "failed_clips_path": str(failed_clips_path),
        "per_clip_root": str(per_clip_root),
    }
    _write_json(summary_path, summary)
    _write_csv(summary_csv_path, rows)
    _write_summary_md(summary_md_path, summary)
    _write_csv(failed_clips_path, [row for row in rows if row.get("final_status") == "failed"])
    _write_json(source_profile_path, source_profiles)
    _write_json(adapter_decision_path, adapter_decisions)
    _write_json(deepseek_plan_path, deepseek_plans)
    return MotionSourceOnboardingRunResult(
        summary_path=str(summary_path),
        summary_csv_path=str(summary_csv_path),
        summary_md_path=str(summary_md_path),
        failed_clips_path=str(failed_clips_path),
        per_clip_root=str(per_clip_root),
        source_profile_path=str(source_profile_path),
        adapter_decision_path=str(adapter_decision_path),
        deepseek_plan_path=str(deepseek_plan_path),
        skill_root=str(Path(skill_root)),
    )


def load_motion_source_onboarding_summary(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
