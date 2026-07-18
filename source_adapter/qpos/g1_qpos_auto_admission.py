"""Auto planner admission gate for native G1 qpos clips."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import yaml

from source_adapter.skill import load_skill
from source_adapter.qpos.g1_qpos_admission import (
    AdmissionStatus,
    G1QposAdmissionReport,
    run_g1_qpos_admission,
)
from source_adapter.qpos.g1_qpos_promotion import promote_g1_qpos_asset
from source_adapter.diffusion.humanml3d_retarget import G1_DOF_INDICES


CLASSIFIER_VERSION = "g1_qpos_threshold_classifier_v1"
REQUIRED_TAXONOMY = (
    "stable_stand",
    "walk_forward",
    "crouch_down",
    "hold_pose",
    "unknown",
)


class AutoPlannerAdmissionOutcome(str, Enum):
    AUTO_ADMIT = "auto_admit"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"
    QUARANTINED = "quarantined"


@dataclass
class G1QposAutoAdmissionReport:
    asset_id: str
    input_path: str
    policy_path: str
    policy_version: str
    classifier_version: str
    admission_report_path: str
    pending_skill_path: Optional[str]
    outcome: AutoPlannerAdmissionOutcome
    predicted_class: str
    confidence: float
    second_best_class: str
    second_best_confidence: float
    confidence_margin: float
    suggested_action_id: str
    current_admission_status: str
    dry_run: bool
    motion_profile: Dict[str, Any] = field(default_factory=dict)
    feature_evidence: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    failure_reason: Optional[str] = None
    review_packet_path: Optional[str] = None
    suggested_review_spec_path: Optional[str] = None
    promotion_report_path: Optional[str] = None
    registry_path: Optional[str] = None
    retrieval_validation: Optional[Dict[str, Any]] = None
    output_report_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["outcome"] = self.outcome.value
        return payload

    def write(self, output_dir: str | Path) -> Path:
        target_dir = Path(output_dir) / self.asset_id
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / "auto_admission_report.json"
        self.output_report_path = str(target)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


def _slug(value: str) -> str:
    lowered = str(value or "").strip().lower()
    keep = [ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in lowered]
    out = "".join(keep).strip("_")
    while "__" in out:
        out = out.replace("__", "_")
    return out or "g1_qpos_asset"


def _load_policy(path: str | Path) -> Dict[str, Any]:
    target = Path(path)
    payload = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"{target}: policy must be a mapping")
    taxonomy = tuple(str(item) for item in (payload.get("taxonomy") or []))
    if set(taxonomy) != set(REQUIRED_TAXONOMY):
        raise ValueError(f"{target}: taxonomy must be exactly {list(REQUIRED_TAXONOMY)}")
    auto_admit = dict(payload.get("auto_admit") or {})
    allowed = [str(item) for item in (auto_admit.get("allowed_classes") or [])]
    for item in allowed:
        if item not in REQUIRED_TAXONOMY:
            raise ValueError(f"{target}: invalid allowed auto-admit class {item!r}")
    return payload


def _write_yaml(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _quat_roll_pitch_xyzw(quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(quat, dtype=np.float32)
    norm = np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-9, None)
    q = q / norm
    x = q[:, 0]
    y = q[:, 1]
    z = q[:, 2]
    w = q[:, 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll.astype(np.float32), pitch.astype(np.float32)


def _score_le(value: float, limit: float) -> float:
    value = float(value)
    limit = float(limit)
    if value <= limit:
        return 1.0
    return max(0.0, 1.0 - ((value - limit) / max(abs(limit), 1e-6)))


def _score_ge(value: float, floor: float) -> float:
    value = float(value)
    floor = float(floor)
    if value >= floor:
        return 1.0
    return max(0.0, value / max(abs(floor), 1e-6))


def _score_abs_le(value: float, limit: float) -> float:
    return _score_le(abs(float(value)), limit)


def extract_motion_profile(motion, report: G1QposAdmissionReport) -> Dict[str, Any]:
    qvel = np.asarray(motion.qvel, dtype=np.float32)
    root_pos = np.asarray(motion.root_pos, dtype=np.float32)
    dof_pos = np.asarray(motion.dof_pos, dtype=np.float32)
    features = dict(motion.features or {})
    heading = np.asarray(features.get("heading"), dtype=np.float32) if "heading" in features else np.zeros((motion.num_frames,), dtype=np.float32)
    start_heading = float(heading[0]) if heading.size else 0.0
    c = float(np.cos(-start_heading))
    s = float(np.sin(-start_heading))
    root_delta = root_pos[-1] - root_pos[0]
    forward_displacement = c * float(root_delta[0]) - s * float(root_delta[1])
    lateral_displacement = s * float(root_delta[0]) + c * float(root_delta[1])
    roll, pitch = _quat_roll_pitch_xyzw(motion.root_rot)
    root_speed = np.linalg.norm(qvel[:, 0:3], axis=1)
    joint_ranges = np.ptp(dof_pos, axis=0)
    joint_excursions = np.max(np.abs(dof_pos - dof_pos[0:1]), axis=0)
    knee_indices = [G1_DOF_INDICES["left_knee_joint"], G1_DOF_INDICES["right_knee_joint"]]
    hip_indices = [G1_DOF_INDICES["left_hip_pitch_joint"], G1_DOF_INDICES["right_hip_pitch_joint"]]
    knee_excursions = joint_excursions[knee_indices]
    hip_excursions = joint_excursions[hip_indices]
    contact_available = bool(motion.local_body_pos is not None)
    left_contact = np.asarray(features.get("left_foot_contact"), dtype=np.float32) if "left_foot_contact" in features else np.zeros((motion.num_frames,), dtype=np.float32)
    right_contact = np.asarray(features.get("right_foot_contact"), dtype=np.float32) if "right_foot_contact" in features else np.zeros((motion.num_frames,), dtype=np.float32)
    if contact_available:
        left = left_contact > 0.5
        right = right_contact > 0.5
        double_support = float(np.mean(left & right))
        single_support = float(np.mean(left ^ right))
        no_support = float(np.mean(~(left | right)))
    else:
        double_support = None
        single_support = None
        no_support = None
    foot_slip = dict((report.validation_metrics or {}).get("foot_slip") or {})
    motion_energy = float(
        np.mean(np.linalg.norm(qvel[:, 6:], axis=1))
        + np.mean(np.linalg.norm(qvel[:, 0:3], axis=1))
    )
    return {
        "duration_s": float(report.duration_s),
        "num_frames": int(motion.num_frames),
        "root_displacement_m": float(np.linalg.norm(root_delta)),
        "root_forward_displacement_m": float(forward_displacement),
        "root_lateral_displacement_m": float(lateral_displacement),
        "heading_change_rad": float(abs(float(heading[-1] - heading[0])) if heading.size else 0.0),
        "root_speed_mean_mps": float(np.mean(root_speed)),
        "root_speed_max_mps": float(np.max(root_speed)),
        "root_height_start_m": float(root_pos[0, 2]),
        "root_height_end_m": float(root_pos[-1, 2]),
        "root_height_min_m": float(np.min(root_pos[:, 2])),
        "root_height_max_m": float(np.max(root_pos[:, 2])),
        "root_height_range_m": float(np.max(root_pos[:, 2]) - np.min(root_pos[:, 2])),
        "root_height_change_m": float(root_pos[-1, 2] - root_pos[0, 2]),
        "root_height_drop_m": float(root_pos[0, 2] - np.min(root_pos[:, 2])),
        "max_roll_rad": float(np.max(np.abs(roll))),
        "max_pitch_rad": float(np.max(np.abs(pitch))),
        "joint_range_mean_rad": float(np.mean(joint_ranges)),
        "joint_range_max_rad": float(np.max(joint_ranges)),
        "joint_excursion_mean_rad": float(np.mean(joint_excursions)),
        "joint_excursion_max_rad": float(np.max(joint_excursions)),
        "knee_bend_excursion_rad": float(np.mean(knee_excursions)),
        "hip_pitch_excursion_rad": float(np.mean(hip_excursions)),
        "support_contact_available": contact_available,
        "double_support_ratio": double_support,
        "single_support_ratio": single_support,
        "no_support_ratio": no_support,
        "foot_slip_total": foot_slip.get("total"),
        "foot_slip_mean_step": foot_slip.get("mean_step"),
        "foot_slip_max_step": foot_slip.get("max_step"),
        "motion_energy_proxy": motion_energy,
    }


def _class_scores(profile: Dict[str, Any], policy: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    classes = dict(policy.get("classes") or {})
    scores: Dict[str, Dict[str, Any]] = {}
    stable = classes.get("stable_stand") or {}
    stable_evidence = {
        "root_displacement_m": _score_le(profile["root_displacement_m"], stable["max_root_displacement_m"]),
        "heading_change_rad": _score_le(profile["heading_change_rad"], stable["max_heading_change_rad"]),
        "root_speed_mean_mps": _score_le(profile["root_speed_mean_mps"], stable["max_root_speed_mean_mps"]),
        "root_height_range_m": _score_le(profile["root_height_range_m"], stable["max_root_height_range_m"]),
        "motion_energy_proxy": _score_le(profile["motion_energy_proxy"], stable["max_motion_energy"]),
        "joint_excursion_mean_rad": _score_le(profile["joint_excursion_mean_rad"], stable["max_joint_excursion_mean_rad"]),
    }
    scores["stable_stand"] = {
        "score": float(np.mean(list(stable_evidence.values()))),
        "evidence": stable_evidence,
    }

    walk = classes.get("walk_forward") or {}
    walk_evidence = {
        "root_forward_displacement_m": _score_ge(profile["root_forward_displacement_m"], walk["min_root_forward_displacement_m"]),
        "root_lateral_displacement_m": _score_abs_le(profile["root_lateral_displacement_m"], walk["max_root_lateral_displacement_m"]),
        "heading_change_rad": _score_le(profile["heading_change_rad"], walk["max_heading_change_rad"]),
        "root_speed_mean_mps": _score_ge(profile["root_speed_mean_mps"], walk["min_root_speed_mean_mps"]),
        "motion_energy_proxy": _score_ge(profile["motion_energy_proxy"], walk["min_motion_energy"]),
        "root_height_range_m": _score_le(profile["root_height_range_m"], walk["max_root_height_range_m"]),
    }
    scores["walk_forward"] = {
        "score": float(np.mean(list(walk_evidence.values()))),
        "evidence": walk_evidence,
    }

    crouch = classes.get("crouch_down") or {}
    crouch_evidence = {
        "root_displacement_m": _score_le(profile["root_displacement_m"], crouch["max_root_displacement_m"]),
        "heading_change_rad": _score_le(profile["heading_change_rad"], crouch["max_heading_change_rad"]),
        "root_height_drop_m": _score_ge(profile["root_height_drop_m"], crouch["min_root_height_drop_m"]),
        "knee_bend_excursion_rad": _score_ge(profile["knee_bend_excursion_rad"], crouch["min_knee_bend_excursion_rad"]),
        "hip_pitch_excursion_rad": _score_ge(profile["hip_pitch_excursion_rad"], crouch["min_hip_pitch_excursion_rad"]),
        "motion_energy_proxy": _score_ge(profile["motion_energy_proxy"], crouch["min_motion_energy"]),
    }
    scores["crouch_down"] = {
        "score": float(np.mean(list(crouch_evidence.values()))),
        "evidence": crouch_evidence,
    }

    hold = classes.get("hold_pose") or {}
    hold_evidence = {
        "root_displacement_m": _score_le(profile["root_displacement_m"], hold["max_root_displacement_m"]),
        "heading_change_rad": _score_le(profile["heading_change_rad"], hold["max_heading_change_rad"]),
        "root_speed_mean_mps": _score_le(profile["root_speed_mean_mps"], hold["max_root_speed_mean_mps"]),
        "root_height_range_m": _score_le(profile["root_height_range_m"], hold["max_root_height_range_m"]),
        "motion_energy_proxy": _score_le(profile["motion_energy_proxy"], hold["max_motion_energy"]),
        "joint_excursion_max_rad": _score_ge(profile["joint_excursion_max_rad"], hold["min_joint_excursion_max_rad"]),
    }
    scores["hold_pose"] = {
        "score": float(np.mean(list(hold_evidence.values()))),
        "evidence": hold_evidence,
    }

    min_known = float((policy.get("classification") or {}).get("min_known_class_score", 0.55))
    best_known = max(item["score"] for item in scores.values())
    scores["unknown"] = {
        "score": 1.0 if best_known < min_known else max(0.0, 1.0 - best_known),
        "evidence": {"best_known_score": best_known, "min_known_class_score": min_known},
    }
    return scores


def classify_motion_profile(
    *,
    asset_id: str,
    profile: Dict[str, Any],
    policy: Dict[str, Any],
) -> Dict[str, Any]:
    scores = _class_scores(profile, policy)
    ranked = sorted(
        ((name, float(data["score"])) for name, data in scores.items()),
        key=lambda item: (-item[1], item[0]),
    )
    predicted_class, confidence = ranked[0]
    second_best_class, second_best_confidence = ranked[1]
    margin = float(confidence - second_best_confidence)
    suggested_action_id = _slug(f"{predicted_class}_{asset_id}")
    return {
        "predicted_class": predicted_class,
        "confidence": float(confidence),
        "second_best_class": second_best_class,
        "second_best_confidence": float(second_best_confidence),
        "confidence_margin": margin,
        "suggested_action_id": suggested_action_id,
        "feature_evidence": dict(scores[predicted_class]["evidence"]),
        "class_scores": {
            name: {"score": float(data["score"]), "evidence": dict(data["evidence"])}
            for name, data in scores.items()
        },
    }


def _auto_review_spec(
    *,
    asset_id: str,
    report: G1QposAdmissionReport,
    classification: Dict[str, Any],
    policy: Dict[str, Any],
) -> Dict[str, Any]:
    predicted_class = str(classification["predicted_class"])
    confidence = float(classification["confidence"])
    return {
        "asset_id": asset_id,
        "action_id": str(classification["suggested_action_id"]),
        "display_name": predicted_class.replace("_", " ").title(),
        "semantic_type": "skill",
        "aliases": [predicted_class.replace("_", " "), asset_id.replace("_", " ")],
        "description": (
            f"Auto-admitted native G1 qpos clip classified as {predicted_class} "
            f"(confidence {confidence:.3f}). Single-asset runtime valid; transition compatibility remains unverified."
        ),
        "reviewer_note": (
            f"Auto planner admission gate v1; policy={policy.get('version', 'unknown')} "
            f"classifier={policy.get('classifier_version', CLASSIFIER_VERSION)}."
        ),
        "source_hash": report.source_hash,
        "source_reference": report.source_path,
        "entry_metadata": {"planner_eligible": True, "transition_status": "unverified"},
        "exit_metadata": {"planner_eligible": True, "transition_status": "unverified"},
    }


def _manual_review_packet(
    *,
    asset_id: str,
    report: G1QposAdmissionReport,
    classification: Dict[str, Any],
    policy: Dict[str, Any],
    warnings: List[str],
) -> Dict[str, Any]:
    return {
        "asset_id": asset_id,
        "source_path": report.source_path,
        "source_hash": report.source_hash,
        "predicted_class": classification["predicted_class"],
        "confidence": classification["confidence"],
        "second_best_class": classification["second_best_class"],
        "confidence_margin": classification["confidence_margin"],
        "feature_evidence": classification["feature_evidence"],
        "class_scores": classification["class_scores"],
        "warnings": list(warnings),
        "suggested_metadata": _auto_review_spec(
            asset_id=asset_id,
            report=report,
            classification=classification,
            policy=policy,
        ),
    }


def _persist_admission_enrichment(report: G1QposAdmissionReport) -> None:
    if not report.report_path:
        return
    Path(report.report_path).write_text(
        json.dumps(report.to_dict(), indent=2),
        encoding="utf-8",
    )


def run_auto_planner_admission(
    *,
    input_path: str | Path,
    fps: Optional[float],
    asset_id: str,
    policy_path: str | Path,
    pending_root: str | Path = "assets/actions/candidates/generated/pending",
    approved_root: str | Path = "assets/actions/candidates/generated/approved",
    registry_config_path: str | Path = "configs/harness.yaml",
    output_dir: str | Path = "outputs/g1_qpos_auto_admission",
    admission_output_dir: str | Path = "outputs/g1_qpos_validation",
    apply: bool = False,
    dry_run: bool = False,
    validate_retrieval: bool = False,
    runner_factory: Optional[Callable[[bool], Any]] = None,
    render: bool = False,
    callable_config_path: str | Path = "configs/skills.yaml",
    planner_config_path: str | Path = "configs/skills.yaml",
) -> G1QposAutoAdmissionReport:
    if apply and dry_run:
        raise ValueError("choose apply or dry_run, not both")
    policy = _load_policy(policy_path)
    target_asset_id = _slug(asset_id)
    admission = run_g1_qpos_admission(
        input_path=input_path,
        output_dir=admission_output_dir,
        pending_root=pending_root,
        runtime_config_path=registry_config_path,
        fps=fps,
        asset_id=target_asset_id,
        render=render,
        run_runtime_validation=True,
        runner_factory=runner_factory,
    )
    warnings = list(admission.conversion_warnings or [])
    motion_profile: Dict[str, Any] = {}
    classification = {
        "predicted_class": "unknown",
        "confidence": 0.0,
        "second_best_class": "unknown",
        "second_best_confidence": 0.0,
        "confidence_margin": 0.0,
        "suggested_action_id": _slug(f"unknown_{target_asset_id}"),
        "feature_evidence": {},
        "class_scores": {},
    }
    failure_reason = admission.failure_reason

    if admission.pending_skill_path and Path(admission.pending_skill_path).exists():
        motion = load_skill(str(Path(admission.pending_skill_path).parent), Path(admission.pending_skill_path).name)
        motion_profile = extract_motion_profile(motion, admission)
        classification = classify_motion_profile(
            asset_id=target_asset_id,
            profile=motion_profile,
            policy=policy,
        )
    admission.motion_profile = motion_profile
    admission.auto_planner_gate = {
        "policy_version": str(policy.get("version", "unknown")),
        "classifier_version": str(policy.get("classifier_version", CLASSIFIER_VERSION)),
        **classification,
    }
    _persist_admission_enrichment(admission)

    outcome = AutoPlannerAdmissionOutcome.QUARANTINED
    if admission.current_status == AdmissionStatus.RUNTIME_VALID:
        auto_admit = dict(policy.get("auto_admit") or {})
        allowed = {str(item) for item in (auto_admit.get("allowed_classes") or [])}
        min_confidence = float(auto_admit.get("min_confidence", 1.0))
        min_margin = float(auto_admit.get("min_margin", 1.0))
        predicted_class = str(classification["predicted_class"])
        confidence = float(classification["confidence"])
        margin = float(classification["confidence_margin"])
        if predicted_class in allowed and confidence >= min_confidence and margin >= min_margin:
            outcome = AutoPlannerAdmissionOutcome.AUTO_ADMIT
        else:
            outcome = AutoPlannerAdmissionOutcome.MANUAL_REVIEW_REQUIRED
    else:
        failure_reason = failure_reason or admission.quarantine_reason or "admission_not_runtime_valid"

    result = G1QposAutoAdmissionReport(
        asset_id=target_asset_id,
        input_path=str(input_path),
        policy_path=str(policy_path),
        policy_version=str(policy.get("version", "unknown")),
        classifier_version=str(policy.get("classifier_version", CLASSIFIER_VERSION)),
        admission_report_path=str(admission.report_path),
        pending_skill_path=admission.pending_skill_path,
        outcome=outcome,
        predicted_class=str(classification["predicted_class"]),
        confidence=float(classification["confidence"]),
        second_best_class=str(classification["second_best_class"]),
        second_best_confidence=float(classification["second_best_confidence"]),
        confidence_margin=float(classification["confidence_margin"]),
        suggested_action_id=str(classification["suggested_action_id"]),
        current_admission_status=admission.current_status.value,
        dry_run=bool(dry_run or not apply),
        motion_profile=motion_profile,
        feature_evidence={
            "predicted": dict(classification["feature_evidence"]),
            "class_scores": dict(classification["class_scores"]),
        },
        warnings=warnings,
        failure_reason=failure_reason,
    )

    asset_output_dir = Path(output_dir) / target_asset_id
    if outcome == AutoPlannerAdmissionOutcome.AUTO_ADMIT:
        review_spec = _auto_review_spec(
            asset_id=target_asset_id,
            report=admission,
            classification=classification,
            policy=policy,
        )
        review_path = _write_yaml(asset_output_dir / "auto_review_spec.yaml", review_spec)
        result.suggested_review_spec_path = str(review_path)
        if apply and not dry_run:
            auto_meta = {
                "planner_eligible": True,
                "transition_status": "unverified",
                "auto_admission": {
                    "outcome": outcome.value,
                    "predicted_class": classification["predicted_class"],
                    "confidence": classification["confidence"],
                    "confidence_margin": classification["confidence_margin"],
                    "second_best_class": classification["second_best_class"],
                    "second_best_confidence": classification["second_best_confidence"],
                    "classifier_version": result.classifier_version,
                    "policy_version": result.policy_version,
                    "policy_path": str(policy_path),
                    "admission_report_path": str(admission.report_path),
                },
            }
            try:
                promotion = promote_g1_qpos_asset(
                    pending_asset_dir=Path(admission.pending_skill_path).parent / Path(admission.pending_skill_path).name,
                    review_spec_path=review_path,
                    approved_root=approved_root,
                    registry_config_path=registry_config_path,
                    output_dir=output_dir,
                    report_path=admission.report_path,
                    callable_config_path=callable_config_path,
                    planner_config_path=planner_config_path,
                    allow_action_id_reuse=False,
                    validate_retrieval=validate_retrieval,
                    planner_visible=False,
                    extra_semantic_metadata=auto_meta,
                    extra_source_metadata={"auto_admission": auto_meta["auto_admission"]},
                    registry_entry_overrides={
                        "planner_eligible": True,
                        "transition_status": "unverified",
                        "classifier_version": result.classifier_version,
                        "policy_version": result.policy_version,
                        "predicted_class": classification["predicted_class"],
                        "confidence": classification["confidence"],
                        "confidence_margin": classification["confidence_margin"],
                        "second_best_class": classification["second_best_class"],
                        "second_best_confidence": classification["second_best_confidence"],
                    },
                )
                result.promotion_report_path = promotion.promotion_report_path
                result.registry_path = promotion.registry_path
                result.retrieval_validation = promotion.retrieval_validation
                result.current_admission_status = promotion.current_status.value
                result.dry_run = False
            except ValueError as exc:
                # ponytail: duplicate action ids and other registry-side conflicts
                # become manual review instead of inventing auto-retry logic.
                result.outcome = AutoPlannerAdmissionOutcome.MANUAL_REVIEW_REQUIRED
                result.failure_reason = str(exc)
                result.warnings.append(f"automatic promotion skipped: {exc}")
    elif outcome == AutoPlannerAdmissionOutcome.MANUAL_REVIEW_REQUIRED:
        packet = _manual_review_packet(
            asset_id=target_asset_id,
            report=admission,
            classification=classification,
            policy=policy,
            warnings=warnings,
        )
        review_packet_path = _write_json(asset_output_dir / "review_packet.json", packet)
        review_spec_path = _write_yaml(asset_output_dir / "suggested_review_spec.yaml", packet["suggested_metadata"])
        result.review_packet_path = str(review_packet_path)
        result.suggested_review_spec_path = str(review_spec_path)

    result.write(output_dir)
    return result


def load_auto_admission_report(report_path: str | Path) -> G1QposAutoAdmissionReport:
    payload = json.loads(Path(report_path).read_text(encoding="utf-8"))
    return G1QposAutoAdmissionReport(
        asset_id=str(payload["asset_id"]),
        input_path=str(payload["input_path"]),
        policy_path=str(payload["policy_path"]),
        policy_version=str(payload["policy_version"]),
        classifier_version=str(payload["classifier_version"]),
        admission_report_path=str(payload["admission_report_path"]),
        pending_skill_path=payload.get("pending_skill_path"),
        outcome=AutoPlannerAdmissionOutcome(str(payload["outcome"])),
        predicted_class=str(payload["predicted_class"]),
        confidence=float(payload["confidence"]),
        second_best_class=str(payload["second_best_class"]),
        second_best_confidence=float(payload["second_best_confidence"]),
        confidence_margin=float(payload["confidence_margin"]),
        suggested_action_id=str(payload["suggested_action_id"]),
        current_admission_status=str(payload["current_admission_status"]),
        dry_run=bool(payload["dry_run"]),
        motion_profile=dict(payload.get("motion_profile") or {}),
        feature_evidence=dict(payload.get("feature_evidence") or {}),
        warnings=list(payload.get("warnings") or []),
        failure_reason=payload.get("failure_reason"),
        review_packet_path=payload.get("review_packet_path"),
        suggested_review_spec_path=payload.get("suggested_review_spec_path"),
        promotion_report_path=payload.get("promotion_report_path"),
        registry_path=payload.get("registry_path"),
        retrieval_validation=payload.get("retrieval_validation"),
        output_report_path=str(report_path),
    )
