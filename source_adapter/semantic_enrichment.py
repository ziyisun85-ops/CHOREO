"""Human semantic labels + deterministic motion-profile suggestions."""
from __future__ import annotations

from typing import Any, Dict, List, Optional


SEMANTIC_REVIEW_STATUSES = {"unreviewed", "human_verified"}
SEMANTIC_SUGGESTION_RULES_VERSION = "motion_profile_semantic_suggestions_v1"
# ponytail: explicit rule thresholds live in code because there is one caller
# family today; move to YAML only if multiple policy variants appear.
SEMANTIC_SUGGESTION_THRESHOLDS = {
    "slow_max_forward_speed_mps": 0.35,
    "fast_min_forward_speed_mps": 0.9,
    "turn_min_abs_yaw_deg": 20.0,
    "hold_pose_max_forward_speed_mps": 0.08,
    "hold_pose_max_yaw_deg": 8.0,
    "hold_pose_max_root_height_delta_m": 0.05,
}


def _parse_variant_tags(value: Any) -> List[str]:
    if value in (None, "", []):
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    raise ValueError("semantic.variant_tags must be a list or comma-separated string")


def normalize_human_semantic(value: Any) -> Dict[str, Any]:
    if value in (None, "", {}):
        return {
            "display_name": None,
            "variant_tags": [],
            "review_status": "unreviewed",
        }
    if not isinstance(value, dict):
        raise ValueError("semantic must be a mapping")
    display_name_raw = value.get("display_name")
    display_name = None if display_name_raw in (None, "") else str(display_name_raw)
    variant_tags = _parse_variant_tags(value.get("variant_tags"))
    review_status = str(
        value.get("review_status")
        or ("human_verified" if display_name is not None or variant_tags else "unreviewed")
    )
    if review_status not in SEMANTIC_REVIEW_STATUSES:
        raise ValueError(
            f"semantic.review_status must be one of {sorted(SEMANTIC_REVIEW_STATUSES)}"
        )
    return {
        "display_name": display_name,
        "variant_tags": variant_tags,
        "review_status": review_status,
    }


def build_semantic_suggestions(motion_profile: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    profile = dict(motion_profile or {})
    speed = profile.get("mean_forward_speed_mps")
    yaw_deg = profile.get("yaw_delta_deg")
    root_height_min = profile.get("root_height_min_m")
    root_height_max = profile.get("root_height_max_m")
    first_swing = profile.get("first_swing_foot")
    entry_mode = str(profile.get("entry_contact_mode") or "")
    exit_mode = str(profile.get("exit_contact_mode") or "")
    start_mode = str(profile.get("start_mode") or "")
    end_mode = str(profile.get("end_mode") or "")
    tags: List[str] = []

    if isinstance(speed, (int, float)):
        if abs(float(speed)) <= float(SEMANTIC_SUGGESTION_THRESHOLDS["hold_pose_max_forward_speed_mps"]):
            if (
                isinstance(yaw_deg, (int, float))
                and abs(float(yaw_deg)) <= float(SEMANTIC_SUGGESTION_THRESHOLDS["hold_pose_max_yaw_deg"])
                and isinstance(root_height_min, (int, float))
                and isinstance(root_height_max, (int, float))
                and abs(float(root_height_max) - float(root_height_min))
                <= float(SEMANTIC_SUGGESTION_THRESHOLDS["hold_pose_max_root_height_delta_m"])
            ):
                tags.append("hold_pose")
        elif abs(float(speed)) <= float(SEMANTIC_SUGGESTION_THRESHOLDS["slow_max_forward_speed_mps"]):
            tags.append("slow")
        elif abs(float(speed)) >= float(SEMANTIC_SUGGESTION_THRESHOLDS["fast_min_forward_speed_mps"]):
            tags.append("fast")

    if first_swing == "left":
        tags.append("left_lead")
    elif first_swing == "right":
        tags.append("right_lead")

    if entry_mode == "double_support":
        tags.append("double_support_start")
    elif entry_mode == "single_support":
        tags.append("single_support_start")

    if exit_mode == "double_support":
        tags.append("double_support_end")
    elif exit_mode == "single_support":
        tags.append("single_support_end")

    if start_mode == "floor_contact":
        tags.append("floor_start")
    elif start_mode == "low_upright":
        tags.append("low_start")

    if end_mode == "floor_contact":
        tags.append("floor_end")
    elif end_mode == "low_upright":
        tags.append("low_end")

    if isinstance(yaw_deg, (int, float)):
        if float(yaw_deg) >= float(SEMANTIC_SUGGESTION_THRESHOLDS["turn_min_abs_yaw_deg"]):
            tags.append("turn_left")
        elif float(yaw_deg) <= -float(SEMANTIC_SUGGESTION_THRESHOLDS["turn_min_abs_yaw_deg"]):
            tags.append("turn_right")

    deduped_tags = list(dict.fromkeys(tags))
    return {
        "source": "motion_profile",
        "status": "unreviewed",
        "rules_version": SEMANTIC_SUGGESTION_RULES_VERSION,
        "thresholds": dict(SEMANTIC_SUGGESTION_THRESHOLDS),
        "suggested_variant_tags": deduped_tags,
        "evidence": {
            "mean_forward_speed_mps": speed,
            "entry_support_foot": profile.get("entry_support_foot"),
            "exit_support_foot": profile.get("exit_support_foot"),
            "entry_contact_mode": profile.get("entry_contact_mode"),
            "exit_contact_mode": profile.get("exit_contact_mode"),
            "first_swing_foot": first_swing,
            "start_mode": profile.get("start_mode"),
            "end_mode": profile.get("end_mode"),
            "yaw_delta_deg": yaw_deg,
        },
    }


def apply_semantic_enrichment(motion, *, human_semantic: Any = None):
    semantic = normalize_human_semantic(human_semantic)
    suggestions = build_semantic_suggestions(getattr(motion, "motion_profile", {}) or {})
    motion.semantic_metadata = {
        **dict(motion.semantic_metadata or {}),
        "semantic": semantic,
        "semantic_suggestions": suggestions,
    }
    return motion
