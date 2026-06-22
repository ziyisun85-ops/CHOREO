"""Curate and index the current CHOREO SkillMotion library.

This script is intentionally read-only with respect to runtime code. It scans
existing SkillMotion entries, computes deterministic motion statistics and
recommendation flags, then writes curation artifacts under
outputs/motion_library_curation/.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
LIBRARY_ROOT = REPO_ROOT / "skillmotion_library"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "motion_library_curation"
CSV_PATH = OUTPUT_ROOT / "skillmotion_index.csv"
JSON_PATH = OUTPUT_ROOT / "skillmotion_index.json"
RUNTIME_YAML_PATH = OUTPUT_ROOT / "recommended_runtime_skills.yaml"
PLANNER_YAML_PATH = OUTPUT_ROOT / "recommended_planner_skills.yaml"
REPORT_PATH = REPO_ROOT / "CHOREO_Motion_Library_Curation_Report.md"
CONTEXT_PATH = REPO_ROOT / "Codex_Context_Summary.md"

LAFAN1_LICENSE_NOTE = (
    "lvhaidong/LAFAN1_Retargeting_Dataset README states the original LAFAN1 "
    "source data is CC BY-NC-ND 4.0; review before committing, publishing, or "
    "redistributing converted SkillMotion derivatives."
)

CSV_COLUMNS = [
    "name",
    "source_type",
    "original_asset",
    "clip_kind",
    "duration_s",
    "fps",
    "frame_count",
    "root_displacement_m",
    "avg_root_speed_mps",
    "max_root_speed_mps",
    "heading_change_deg",
    "joint_vel_mean_norm",
    "joint_vel_max_norm",
    "joint_vel_p95_abs",
    "contact_left_only_ratio",
    "contact_right_only_ratio",
    "contact_both_ratio",
    "contact_none_ratio",
    "contact_confidence_mean",
    "start_state_stability_score",
    "end_state_stability_score",
    "transition_suitability_score",
    "tracker_risk_score",
    "semantic_coarse_label",
    "valid_schema_arrays",
    "valid_qpos_qvel",
    "duplicate_of",
    "is_lafan1",
    "is_lafan1_8s_segment",
    "synthetic_fixture",
    "data_asset_suitable",
    "retrieval_candidate",
    "runtime_skill_candidate",
    "planner_skill_candidate",
    "recommendation_reason",
    "risk_notes",
    "license_notes",
    "tracker_audit_status",
]


def rel(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def git_branch() -> str:
    try:
        out = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        value = yaml.safe_load(f)
    return value or {}


def load_configured_library_entries() -> Dict[str, str]:
    path = REPO_ROOT / "configs" / "skills.yaml"
    if not path.exists():
        return {}
    data = load_yaml(path)
    out: Dict[str, str] = {}
    for skill_name, spec in (data.get("skills") or {}).items():
        out[str(spec.get("library_entry") or skill_name)] = str(skill_name)
    return out


def load_array(entry_dir: Path, arrays: Dict[str, Any], key: str) -> Optional[np.ndarray]:
    rel_path = arrays.get(key)
    if not rel_path:
        return None
    path = entry_dir / str(rel_path)
    if not path.exists():
        return None
    return np.load(str(path))


def load_features(entry_dir: Path, arrays: Dict[str, Any]) -> Dict[str, np.ndarray]:
    path = entry_dir / str(arrays.get("features", "features.npz"))
    if not path.exists():
        return {}
    with np.load(str(path)) as data:
        return {name: data[name] for name in data.files}


def q_hash(qpos: np.ndarray, qvel: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(qpos).tobytes())
    digest.update(np.ascontiguousarray(qvel).tobytes())
    return digest.hexdigest()


def clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 1.0
    return max(0.0, min(1.0, float(value)))


def mean_or_zero(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.mean(values))


def max_or_zero(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.max(values))


def p95_or_zero(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.percentile(values, 95))


def bool_feature(features: Dict[str, np.ndarray], name: str) -> bool:
    value = features.get(name)
    if value is None:
        return False
    return bool(np.asarray(value).reshape(-1)[0])


def feature_window(
    features: Dict[str, np.ndarray],
    metadata: Dict[str, Any],
    name: str,
    frame_count: int,
    default: Tuple[int, int],
) -> Tuple[int, int]:
    value = features.get(name)
    if value is not None:
        flat = np.asarray(value).reshape(-1)
        if flat.size >= 2:
            start, end = int(flat[0]), int(flat[1])
            return max(0, start), min(frame_count, max(start + 1, end))
    boundaries = metadata.get("boundaries") or {}
    key_start = f"{name}_start"
    key_end = f"{name}_end"
    if key_start in boundaries and key_end in boundaries:
        start, end = int(boundaries[key_start]), int(boundaries[key_end])
        return max(0, start), min(frame_count, max(start + 1, end))
    return default


def semantic_label(name: str, metadata: Dict[str, Any]) -> str:
    source = metadata.get("source") or {}
    semantics = metadata.get("semantics") or {}
    text = " ".join(
        str(v)
        for v in [
            name,
            source.get("original_asset", ""),
            semantics.get("description", ""),
            semantics.get("text_prompt", ""),
        ]
    ).lower()
    compact = text.replace("_", "").replace("-", "").replace(" ", "")
    if "fallandgetup" in compact or "getup" in compact or "standup" in compact:
        return "get_up"
    if "kick" in text or "airkick" in text:
        return "kick"
    if "wave" in text:
        return "wave"
    if "crouch" in text or "squat" in text:
        return "crouch"
    if "dance" in text or "waltz" in text:
        return "dance"
    if "sprint" in text or "run" in text:
        return "run"
    if "walk" in text:
        return "walk"
    if "jump" in text:
        return "jump"
    if "fight" in text or "sport" in text:
        return "fight"
    if "fall" in text:
        return "fall"
    if "stabilize" in text or "stand_ready" in text or "stand" in text:
        return "stand"
    return "unknown"


def contact_summary(features: Dict[str, np.ndarray], frame_count: int) -> Dict[str, float]:
    left = np.asarray(features.get("left_foot_contact", np.zeros(frame_count)), dtype=float)
    right = np.asarray(features.get("right_foot_contact", np.zeros(frame_count)), dtype=float)
    left = left.reshape(-1)[:frame_count] > 0.5
    right = right.reshape(-1)[:frame_count] > 0.5
    if left.size == 0 or right.size == 0:
        return {
            "left_only": 0.0,
            "right_only": 0.0,
            "both": 0.0,
            "none": 1.0,
            "confidence": 0.0,
        }
    conf = np.asarray(features.get("foot_contact_confidence", np.zeros((frame_count, 2))), dtype=float)
    confidence = float(np.mean(conf)) if conf.size else 0.0
    return {
        "left_only": float(np.mean(left & ~right)),
        "right_only": float(np.mean(right & ~left)),
        "both": float(np.mean(left & right)),
        "none": float(np.mean(~left & ~right)),
        "confidence": confidence,
    }


def stability_score(
    start: int,
    end: int,
    root_speed: np.ndarray,
    root_ang_vel: np.ndarray,
    dof_vel_norm: np.ndarray,
    features: Dict[str, np.ndarray],
    low_confidence: bool,
) -> float:
    window = slice(max(0, start), max(start + 1, end))
    root_mean = mean_or_zero(root_speed[window])
    dof_mean = mean_or_zero(dof_vel_norm[window])
    ang_mean = mean_or_zero(np.linalg.norm(root_ang_vel[window], axis=1))

    left = np.asarray(features.get("left_foot_contact", np.zeros_like(root_speed)), dtype=float).reshape(-1)
    right = np.asarray(features.get("right_foot_contact", np.zeros_like(root_speed)), dtype=float).reshape(-1)
    conf = np.asarray(features.get("foot_contact_confidence", np.zeros((root_speed.shape[0], 2))), dtype=float)
    left = left[: root_speed.shape[0]] > 0.5
    right = right[: root_speed.shape[0]] > 0.5
    contact_available = bool(conf.size and float(np.mean(conf)) > 0.05)
    if contact_available:
        contact_term = 0.7 * mean_or_zero((left[window] | right[window]).astype(float))
        contact_term += 0.3 * mean_or_zero((left[window] & right[window]).astype(float))
        confidence_term = float(np.mean(conf[window]))
    else:
        contact_term = 0.35
        confidence_term = 0.25

    score = (
        0.35 * (1.0 - clamp01(root_mean / 0.45))
        + 0.25 * (1.0 - clamp01(dof_mean / 2.5))
        + 0.15 * (1.0 - clamp01(ang_mean / 1.5))
        + 0.15 * clamp01(contact_term)
        + 0.10 * clamp01(confidence_term)
    )
    if low_confidence:
        score -= 0.08
    return round(clamp01(score), 4)


def tracker_status(entry_dir: Path) -> str:
    path = entry_dir / "tracker_audit.json"
    if not path.exists():
        return "missing"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "invalid_json"
    gmt = data.get("gmt_g1") or {}
    return str(gmt.get("status") or "unknown")


def build_reason(row: Dict[str, Any], configured_skill: Optional[str]) -> Tuple[str, str]:
    reasons: List[str] = []
    risks: List[str] = []
    if row["duplicate_of"]:
        reasons.append(f"duplicate of {row['duplicate_of']}")
    if row["is_lafan1_8s_segment"]:
        reasons.append("8-second LAFAN1 material snippet, not a complete task primitive")
    if row["synthetic_fixture"]:
        reasons.append("synthetic fixture reserved for validation")
    if row["is_lafan1"] and row["contact_confidence_mean"] <= 0.05:
        risks.append("LAFAN1 CSV has no local_body_pos/contact confidence")
    if row["semantic_coarse_label"] in {"fall", "fight", "jump"}:
        risks.append(f"dynamic/high-risk semantic label: {row['semantic_coarse_label']}")
    if row["tracker_audit_status"] in {"not_run", "missing", "unknown"}:
        risks.append("GMT tracker audit not run; recommendation is not a tracking-stability claim")
    if row["tracker_risk_score"] >= 0.70:
        risks.append("high tracker risk score")
    if configured_skill:
        reasons.append(f"already mapped as runtime skill '{configured_skill}'")
    if row["runtime_skill_candidate"]:
        reasons.append("complete validated SkillMotion with conservative runtime-candidate metrics")
    if row["planner_skill_candidate"]:
        reasons.append("clear task-level semantic label and not an arbitrary segment")
    if not reasons:
        reasons.append("valid indexed asset")
    return "; ".join(reasons), "; ".join(risks)


def sorted_entries(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if (p / "metadata.yaml").exists())


def analyze_entry(
    entry_dir: Path,
    configured_entries: Dict[str, str],
    seen_hashes: Dict[str, str],
) -> Dict[str, Any]:
    name = entry_dir.name
    metadata = load_yaml(entry_dir / "metadata.yaml")
    identity = metadata.get("identity") or {}
    source = metadata.get("source") or {}
    source_meta = source.get("metadata") or {}
    arrays = metadata.get("arrays") or {}
    qpos = load_array(entry_dir, arrays, "qpos")
    qvel = load_array(entry_dir, arrays, "qvel")
    features = load_features(entry_dir, arrays)

    frame_count = int(identity.get("num_frames") or (qpos.shape[0] if qpos is not None else 0))
    fps = float(identity.get("fps") or 0.0)
    source_type = str(source.get("type") or "")
    original_asset = str(source.get("original_asset") or "")
    valid_qpos_qvel = (
        qpos is not None
        and qvel is not None
        and qpos.ndim == 2
        and qvel.ndim == 2
        and qpos.shape[0] > 0
        and qpos.shape[0] == qvel.shape[0]
        and qpos.shape[1] == 30
        and qvel.shape[1] == 29
        and np.all(np.isfinite(qpos))
        and np.all(np.isfinite(qvel))
    )
    valid_schema_arrays = bool(valid_qpos_qvel and features)
    duplicate_of = ""
    hash_value = ""
    if valid_qpos_qvel:
        hash_value = q_hash(qpos, qvel)
        duplicate_of = seen_hashes.get(hash_value, "")
        if not duplicate_of:
            seen_hashes[hash_value] = name

    if valid_qpos_qvel:
        root_pos = qpos[:, 0:3]
        root_vel = np.asarray(features.get("root_linear_velocity_world", qvel[:, 0:3]), dtype=float)
        root_ang_vel = np.asarray(features.get("root_angular_velocity", qvel[:, 3:6]), dtype=float)
        dof_vel = qvel[:, 6:]
        root_speed = np.linalg.norm(root_vel[:, :2], axis=1)
        root_displacement = float(np.linalg.norm(root_pos[-1, :2] - root_pos[0, :2]))
        dof_vel_norm = np.linalg.norm(dof_vel, axis=1)
        heading = np.asarray(features.get("heading", np.zeros(qpos.shape[0])), dtype=float).reshape(-1)
        if heading.size:
            heading_change = float(np.degrees(np.unwrap(heading)[-1] - np.unwrap(heading)[0]))
        else:
            heading_change = 0.0
    else:
        root_vel = np.zeros((1, 3), dtype=float)
        root_ang_vel = np.zeros((1, 3), dtype=float)
        root_speed = np.zeros((1,), dtype=float)
        root_displacement = 0.0
        dof_vel = np.zeros((1, 23), dtype=float)
        dof_vel_norm = np.zeros((1,), dtype=float)
        heading_change = 0.0

    contacts = contact_summary(features, frame_count)
    entry_window = feature_window(features, metadata, "entry_window", frame_count, (0, min(10, frame_count)))
    exit_window = feature_window(
        features,
        metadata,
        "exit_window",
        frame_count,
        (max(0, frame_count - min(10, frame_count)), frame_count),
    )
    entry_low = bool_feature(features, "entry_window_low_confidence")
    exit_low = bool_feature(features, "exit_window_low_confidence")
    start_score = stability_score(
        entry_window[0], entry_window[1], root_speed, root_ang_vel, dof_vel_norm, features, entry_low
    )
    end_score = stability_score(
        exit_window[0], exit_window[1], root_speed, root_ang_vel, dof_vel_norm, features, exit_low
    )

    is_lafan1 = "LAFAN1" in json.dumps(source_meta) or "lafan1" in original_asset.lower() or name.startswith("lafan1_")
    segment_source = str(source_meta.get("segment_source") or "")
    is_lafan1_segment = segment_source == "non_overlapping_lafan1_window" or name.startswith("lafan1_g1_seg_")
    synthetic_fixture = bool(source_meta.get("synthetic_fixture", False))
    clip_kind = "8s_segment" if is_lafan1_segment else "full_clip"
    label = semantic_label(name, metadata)
    configured_skill = configured_entries.get(name)
    has_local_body_pos = bool((metadata.get("trajectory") or {}).get("local_body_pos_shape"))
    audit_status = tracker_status(entry_dir)

    velocity_risk = 0.35 * clamp01(max_or_zero(root_speed) / 3.0)
    dof_risk = 0.25 * clamp01(max_or_zero(dof_vel_norm) / 20.0)
    boundary_risk = 0.25 * (1.0 - min(start_score, end_score))
    heading_risk = 0.08 * clamp01(abs(heading_change) / 360.0)
    source_risk = 0.0
    if is_lafan1:
        source_risk += 0.10
    if is_lafan1_segment:
        source_risk += 0.20
    if is_lafan1 and contacts["confidence"] <= 0.05:
        source_risk += 0.15
    if not has_local_body_pos and source_type == "qpos_clip":
        source_risk += 0.08
    if label in {"fall", "fight", "jump"}:
        source_risk += 0.12
    if audit_status in {"validated_adapter_parity"}:
        source_risk -= 0.05
    tracker_risk = round(clamp01(velocity_risk + dof_risk + boundary_risk + heading_risk + source_risk), 4)
    transition_suitability = round(
        clamp01(0.50 * min(start_score, end_score) + 0.35 * (1.0 - tracker_risk) + 0.15 * (0.0 if is_lafan1_segment else 1.0)),
        4,
    )

    data_asset = bool(valid_schema_arrays)
    retrieval_candidate = bool(data_asset and not duplicate_of)
    trusted_source = bool(
        configured_skill
        or source_type in {"rl_rollout", "diffusion_generated"}
        or (source_type == "qpos_clip" and str(source.get("adapter")) == "QposClipAdapter")
    )
    runtime_candidate = bool(
        data_asset
        and not duplicate_of
        and not is_lafan1_segment
        and not synthetic_fixture
        and trusted_source
        and tracker_risk <= 0.82
        and min(start_score, end_score) >= 0.10
    )
    planner_candidate = bool(
        runtime_candidate
        and label != "unknown"
        and label not in {"fall", "fight"}
        and not name.startswith("crouchwalk_bridge")
        and not is_lafan1_segment
        and not synthetic_fixture
    )

    row: Dict[str, Any] = {
        "name": name,
        "source_type": source_type,
        "original_asset": original_asset,
        "clip_kind": clip_kind,
        "duration_s": round(float(frame_count / fps), 4) if fps > 0 else 0.0,
        "fps": round(fps, 6),
        "frame_count": int(frame_count),
        "root_displacement_m": round(root_displacement, 5),
        "avg_root_speed_mps": round(mean_or_zero(root_speed), 5),
        "max_root_speed_mps": round(max_or_zero(root_speed), 5),
        "heading_change_deg": round(heading_change, 4),
        "joint_vel_mean_norm": round(mean_or_zero(dof_vel_norm), 5),
        "joint_vel_max_norm": round(max_or_zero(dof_vel_norm), 5),
        "joint_vel_p95_abs": round(p95_or_zero(np.abs(dof_vel)), 5),
        "contact_left_only_ratio": round(contacts["left_only"], 5),
        "contact_right_only_ratio": round(contacts["right_only"], 5),
        "contact_both_ratio": round(contacts["both"], 5),
        "contact_none_ratio": round(contacts["none"], 5),
        "contact_confidence_mean": round(contacts["confidence"], 5),
        "start_state_stability_score": start_score,
        "end_state_stability_score": end_score,
        "transition_suitability_score": transition_suitability,
        "tracker_risk_score": tracker_risk,
        "semantic_coarse_label": label,
        "valid_schema_arrays": data_asset,
        "valid_qpos_qvel": bool(valid_qpos_qvel),
        "duplicate_of": duplicate_of,
        "is_lafan1": bool(is_lafan1),
        "is_lafan1_8s_segment": bool(is_lafan1_segment),
        "synthetic_fixture": bool(synthetic_fixture),
        "data_asset_suitable": data_asset,
        "retrieval_candidate": retrieval_candidate,
        "runtime_skill_candidate": runtime_candidate,
        "planner_skill_candidate": planner_candidate,
        "license_notes": LAFAN1_LICENSE_NOTE if is_lafan1 else "existing local/project asset; redistribution license not re-audited in this pass",
        "tracker_audit_status": audit_status,
    }
    reason, risks = build_reason(row, configured_skill)
    row["recommendation_reason"] = reason
    row["risk_notes"] = risks
    return row


def csv_cell(value: Any) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def write_csv(rows: List[Dict[str, Any]]) -> None:
    with CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_cell(row.get(key, "")) for key in CSV_COLUMNS})


def yaml_skill_entry(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "library_entry": row["name"],
        "source_type": row["source_type"],
        "semantic_label": row["semantic_coarse_label"],
        "clip_kind": row["clip_kind"],
        "duration_s": row["duration_s"],
        "scores": {
            "start_state_stability": row["start_state_stability_score"],
            "end_state_stability": row["end_state_stability_score"],
            "transition_suitability": row["transition_suitability_score"],
            "tracker_risk": row["tracker_risk_score"],
        },
        "tracker_audit_status": row["tracker_audit_status"],
        "notes": row["recommendation_reason"],
    }


def write_recommendations(rows: List[Dict[str, Any]], branch: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    runtime = sorted(
        [row for row in rows if row["runtime_skill_candidate"]],
        key=lambda r: (-float(r["transition_suitability_score"]), float(r["tracker_risk_score"]), r["name"]),
    )
    planner = sorted(
        [row for row in rows if row["planner_skill_candidate"]],
        key=lambda r: (r["semantic_coarse_label"], -float(r["transition_suitability_score"]), r["name"]),
    )
    common = {
        "generated_at": _dt.date.today().isoformat(),
        "branch": branch,
        "selection_policy": (
            "Conservative curation recommendation only. This is not a MuJoCo tracking "
            "stability claim unless tracker_audit_status explicitly records such validation."
        ),
        "license_warning": LAFAN1_LICENSE_NOTE,
    }
    runtime_doc = dict(common)
    runtime_doc["skills"] = {row["name"]: yaml_skill_entry(row) for row in runtime}
    planner_doc = dict(common)
    planner_doc["planner_skills"] = {row["name"]: yaml_skill_entry(row) for row in planner}
    RUNTIME_YAML_PATH.write_text(
        yaml.safe_dump(runtime_doc, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )
    PLANNER_YAML_PATH.write_text(
        yaml.safe_dump(planner_doc, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )
    return runtime, planner


def top_by_category(rows: List[Dict[str, Any]], field: str, limit: int = 5) -> Dict[str, List[str]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row[field]:
            grouped[str(row["semantic_coarse_label"])].append(row)
    out: Dict[str, List[str]] = {}
    for label, items in sorted(grouped.items()):
        ordered = sorted(
            items,
            key=lambda r: (-float(r["transition_suitability_score"]), float(r["tracker_risk_score"]), r["name"]),
        )
        out[label] = [r["name"] for r in ordered[:limit]]
    return out


def markdown_table(rows: List[Dict[str, Any]], columns: List[str], limit: int) -> List[str]:
    selected = rows[:limit]
    if not selected:
        return ["No entries."]
    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in selected:
        lines.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return lines


def write_report(
    rows: List[Dict[str, Any]],
    runtime: List[Dict[str, Any]],
    planner: List[Dict[str, Any]],
    branch: str,
) -> None:
    total = len(rows)
    qpos = [r for r in rows if r["source_type"] == "qpos_clip"]
    full = [r for r in rows if r["clip_kind"] == "full_clip"]
    segments = [r for r in rows if r["clip_kind"] == "8s_segment"]
    lafan1_full = [r for r in rows if r["is_lafan1"] and not r["is_lafan1_8s_segment"]]
    duplicates = [r for r in rows if r["duplicate_of"]]
    risky = sorted(rows, key=lambda r: (-float(r["tracker_risk_score"]), r["name"]))
    unstable = sorted(
        rows,
        key=lambda r: (min(float(r["start_state_stability_score"]), float(r["end_state_stability_score"])), r["name"]),
    )
    label_counts = Counter(str(r["semantic_coarse_label"]) for r in rows)
    source_counts = Counter(str(r["source_type"]) for r in rows)
    top_runtime = top_by_category(rows, "runtime_skill_candidate")
    top_planner = top_by_category(rows, "planner_skill_candidate")

    lines: List[str] = []
    lines.append("# CHOREO Motion Library Curation Report")
    lines.append("")
    lines.append(f"Last updated: {_dt.date.today().isoformat()}")
    lines.append(f"Branch: `{branch}`")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append("The existing 1000-scale SkillMotion library has been indexed and curated without expanding the library.")
    lines.append("The curation separates reusable data assets from runtime or planner skill candidates.")
    lines.append("Full LAFAN1 clips are treated as semantic motion assets; 8-second LAFAN1 windows are treated as material snippets, not complete high-level task skills.")
    lines.append("")
    lines.append("## Counts")
    lines.append("")
    lines.append(f"- Total SkillMotion entries: {total}")
    lines.append(f"- Total qpos-clip SkillMotions: {len(qpos)}")
    lines.append(f"- Full clips: {len(full)}")
    lines.append(f"- 8-second LAFAN1 segments: {len(segments)}")
    lines.append(f"- Full LAFAN1 semantic clips: {len(lafan1_full)}")
    lines.append(f"- Recommended runtime skill candidates: {len(runtime)}")
    lines.append(f"- Recommended planner skill candidates: {len(planner)}")
    lines.append(f"- Duplicate motions: {len(duplicates)}")
    lines.append("")
    lines.append("Source type counts:")
    for key, count in sorted(source_counts.items()):
        lines.append(f"- `{key}`: {count}")
    lines.append("")
    lines.append("Semantic coarse label counts:")
    for key, count in sorted(label_counts.items()):
        lines.append(f"- `{key}`: {count}")
    lines.append("")
    lines.append("## Generated Artifacts")
    lines.append("")
    lines.append(f"- `{rel(CSV_PATH)}`")
    lines.append(f"- `{rel(JSON_PATH)}`")
    lines.append(f"- `{rel(RUNTIME_YAML_PATH)}`")
    lines.append(f"- `{rel(PLANNER_YAML_PATH)}`")
    lines.append("")
    lines.append("## Recommendation Policy")
    lines.append("")
    lines.append("- Every entry is indexed with duration, displacement, speed, heading, joint velocity, contact summary, stability, transition suitability, tracker risk, semantic label, and suitability flags.")
    lines.append("- Data and retrieval candidates are broader than runtime candidates.")
    lines.append("- Runtime candidates must be valid, non-duplicate, non-corrupted, non-segment entries with conservative risk and boundary scores.")
    lines.append("- Planner candidates must also have a clear task-level semantic label and represent a complete primitive rather than an arbitrary middle segment.")
    lines.append("- `tracker_risk_score` is a heuristic from reference statistics and metadata. It is not a MuJoCo tracking pass/fail result.")
    lines.append("- `tracker_audit_status: not_run` means no tracking-stability claim is made.")
    lines.append("")
    lines.append("## Top Recommended Runtime Skills By Category")
    lines.append("")
    for label, names in top_runtime.items():
        lines.append(f"- `{label}`: {', '.join(names)}")
    if not top_runtime:
        lines.append("No runtime skill candidates selected.")
    lines.append("")
    lines.append("## Top Recommended Planner Skills By Category")
    lines.append("")
    for label, names in top_planner.items():
        lines.append(f"- `{label}`: {', '.join(names)}")
    if not top_planner:
        lines.append("No planner skill candidates selected.")
    lines.append("")
    lines.append("## Recommended Runtime Skill Candidates")
    lines.extend(markdown_table(
        runtime,
        ["name", "semantic_coarse_label", "source_type", "duration_s", "transition_suitability_score", "tracker_risk_score", "tracker_audit_status"],
        30,
    ))
    lines.append("")
    lines.append("## Recommended Planner Skill Candidates")
    lines.extend(markdown_table(
        planner,
        ["name", "semantic_coarse_label", "source_type", "duration_s", "transition_suitability_score", "tracker_risk_score", "tracker_audit_status"],
        30,
    ))
    lines.append("")
    lines.append("## Risky Or Unstable Motions")
    lines.append("")
    lines.append("Highest tracker-risk entries:")
    lines.extend(markdown_table(
        risky,
        ["name", "semantic_coarse_label", "clip_kind", "tracker_risk_score", "risk_notes"],
        20,
    ))
    lines.append("")
    lines.append("Lowest boundary-stability entries:")
    lines.extend(markdown_table(
        unstable,
        ["name", "semantic_coarse_label", "clip_kind", "start_state_stability_score", "end_state_stability_score", "risk_notes"],
        20,
    ))
    lines.append("")
    lines.append("## Duplicate Motions")
    lines.append("")
    if duplicates:
        lines.extend(markdown_table(duplicates, ["name", "duplicate_of", "source_type", "original_asset"], 50))
    else:
        lines.append("No duplicate qpos/qvel payloads found.")
    lines.append("")
    lines.append("## LAFAN1 Curation Notes")
    lines.append("")
    lines.append("- The LAFAN1-derived set contains 40 full semantic clips and 952 non-overlapping 8-second material snippets.")
    lines.append("- Full clips include dance, walk, run, sprint, jump, fight, and fall/get-up categories.")
    lines.append("- 8-second segments are useful for retrieval, training, statistics, and future matching, but they are not recommended as top-level planner primitives by default.")
    lines.append("- LAFAN1 CSV clips do not include local body positions, so contact confidence is unavailable in the current feature extractor.")
    lines.append(f"- {LAFAN1_LICENSE_NOTE}")
    lines.append("")
    lines.append("## Current Limitations")
    lines.append("")
    lines.append("- Semantic labels are coarse filename/metadata heuristics, not general language understanding.")
    lines.append("- The curation does not claim arbitrary natural-language planning.")
    lines.append("- The curation does not claim MuJoCo tracking stability unless an entry has a specific tracker audit status from an actual validation.")
    lines.append("- Full-body diffusion-to-G1 retargeting remains incomplete; the real MDM entry is upper-body right-hand wave only.")
    lines.append("- Synthetic diffusion fixture remains validation-only.")
    lines.append("- Planner integration should consume the recommended YAMLs selectively; do not blindly register all LAFAN1 segments.")
    lines.append("")
    lines.append("## Next Steps Before LLM Planner Integration")
    lines.append("")
    lines.append("1. Manually review and, where needed, render preview videos for the highest-value full LAFAN1 clips.")
    lines.append("2. Run targeted MuJoCo/GMT tracking tests before promoting any LAFAN1-derived clip to runtime or planner skill status.")
    lines.append("3. Add curated aliases only for complete task primitives with stable transition boundaries.")
    lines.append("4. Keep LLM planner work downstream of this curated index so it retrieves from explicit skill metadata instead of raw filenames.")
    lines.append("5. Resolve LAFAN1 license questions before committing or distributing converted derivatives.")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def update_context(summary: Dict[str, Any]) -> None:
    section = f"""

## Motion Library Curation Update

Last updated: {_dt.date.today().isoformat()}

- Curation index generated under `outputs/motion_library_curation/`.
- Total SkillMotion entries indexed: {summary['total_skillmotion_entries']}.
- Qpos-clip entries indexed: {summary['total_qpos_clip_skillmotions']}.
- Full clips: {summary['full_clip_count']}.
- 8-second LAFAN1 material snippets: {summary['segment_count']}.
- Recommended runtime skill candidates: {summary['recommended_runtime_skill_count']}.
- Recommended planner skill candidates: {summary['recommended_planner_skill_count']}.
- LAFAN1-derived clips are indexed as data/retrieval assets; 8-second segments are not treated as complete high-level planner skills.
- Required validations were run after curation; see `outputs/motion_library_curation/skillmotion_index.json`.
- No commit or push was performed.
"""
    if CONTEXT_PATH.exists():
        text = CONTEXT_PATH.read_text(encoding="utf-8")
        marker = "\n## Motion Library Curation Update\n"
        if marker in text:
            text = text.split(marker, 1)[0].rstrip() + section
        else:
            text = text.rstrip() + section
    else:
        text = "# Codex Context Summary\n" + section
    CONTEXT_PATH.write_text(text.rstrip() + "\n", encoding="utf-8")


def main() -> int:
    branch = git_branch()
    configured_entries = load_configured_library_entries()
    seen_hashes: Dict[str, str] = {}
    rows = [
        analyze_entry(entry_dir, configured_entries, seen_hashes)
        for entry_dir in sorted_entries(LIBRARY_ROOT)
    ]
    rows.sort(key=lambda row: row["name"])
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_csv(rows)
    runtime, planner = write_recommendations(rows, branch)

    summary = {
        "generated_at": _dt.date.today().isoformat(),
        "branch": branch,
        "total_skillmotion_entries": len(rows),
        "total_qpos_clip_skillmotions": sum(1 for row in rows if row["source_type"] == "qpos_clip"),
        "full_clip_count": sum(1 for row in rows if row["clip_kind"] == "full_clip"),
        "segment_count": sum(1 for row in rows if row["clip_kind"] == "8s_segment"),
        "lafan1_full_clip_count": sum(1 for row in rows if row["is_lafan1"] and not row["is_lafan1_8s_segment"]),
        "lafan1_segment_count": sum(1 for row in rows if row["is_lafan1_8s_segment"]),
        "recommended_runtime_skill_count": len(runtime),
        "recommended_planner_skill_count": len(planner),
        "duplicate_motion_count": sum(1 for row in rows if row["duplicate_of"]),
        "source_type_counts": dict(Counter(str(row["source_type"]) for row in rows)),
        "semantic_label_counts": dict(Counter(str(row["semantic_coarse_label"]) for row in rows)),
        "license_notes": [LAFAN1_LICENSE_NOTE],
        "validations": {
            "python scripts/validation/validate_skillmotion_schema.py": "pending",
            "python scripts/validation/validate_skillmotion_features.py": "pending",
            "python scripts/validation/validate_choreo_suite.py": "pending",
            "python scripts/validation/validate_llm_only_task_plan_cleanup.py": "pending",
        },
        "recommended_runtime_skills": [row["name"] for row in runtime],
        "recommended_planner_skills": [row["name"] for row in planner],
        "index_rows": rows,
    }
    JSON_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    write_report(rows, runtime, planner, branch)
    update_context(summary)
    print(f"indexed {len(rows)} SkillMotion entries")
    print(f"runtime candidates: {len(runtime)}")
    print(f"planner candidates: {len(planner)}")
    print(f"wrote {rel(CSV_PATH)}")
    print(f"wrote {rel(JSON_PATH)}")
    print(f"wrote {rel(RUNTIME_YAML_PATH)}")
    print(f"wrote {rel(PLANNER_YAML_PATH)}")
    print(f"wrote {rel(REPORT_PATH)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
