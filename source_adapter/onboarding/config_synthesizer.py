"""Author a Skill config (metadata fields) for an inspected asset.

A deterministic draft is always produced from the inspection. When an LLM planner
is supplied (the same client the top-level TaskPlan uses), it refines the semantic
fields; the result is validated against the Skill enums and merged over the
deterministic draft, so the agent is usable offline and LLM-enriched live.

The LLM authors metadata only — never qpos/qvel arrays.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Dict, List, Optional

from source_adapter.onboarding.asset_inspector import AssetInspection
from source_adapter.skill import RECOVERY_TAGS, SKILL_TYPES

ACTION_CATEGORIES = {
    "locomotion",
    "upper_body_gesture",
    "upper_body_strike",
    "full_body_expressive",
    "high_dynamics_contact",
}

_SYSTEM = (
    "You are the CHOREO motion asset cataloguer. Given inspected facts about a "
    "robot motion clip, return ONLY a JSON object describing its catalog metadata. "
    "Do not invent motion data; only describe the clip."
)


@dataclass
class MotionConfigDraft:
    canonical_name: str
    description: str
    skill_type: str
    action_category: str
    recovery_tag: str
    recommended_tracker: str
    aliases: List[str] = field(default_factory=list)
    semantic_label: str = ""
    authored_by: str = "deterministic"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _deterministic_draft(inspection: AssetInspection) -> MotionConfigDraft:
    label = inspection.coarse_label
    return MotionConfigDraft(
        canonical_name=inspection.name,
        description=(
            f"{label} motion imported from {inspection.suffix or 'file'} asset "
            f"{inspection.name} ({inspection.source_type})."
        ),
        skill_type=inspection.skill_type_guess,
        action_category=inspection.action_category_guess,
        recovery_tag=inspection.recovery_tag_guess,
        recommended_tracker="gmt_g1",
        aliases=[label] if label and label != "unknown" else [],
        semantic_label=label if label != "unknown" else inspection.name,
        authored_by="deterministic",
    )


def _user_prompt(inspection: AssetInspection) -> str:
    facts = {
        "file_name": inspection.name,
        "format": inspection.suffix,
        "source_type": inspection.source_type,
        "num_frames": inspection.num_frames,
        "dof": inspection.dof,
        "fps": inspection.fps_hint,
        "coarse_label": inspection.coarse_label,
        "coarse_confidence": inspection.coarse_confidence,
        "kinematics": inspection.kinematics,
    }
    return (
        "Inspected facts:\n"
        f"{json.dumps(facts, indent=2)}\n\n"
        "Return a JSON object with exactly these keys:\n"
        '- canonical_name: snake_case skill id\n'
        f"- skill_type: one of {sorted(SKILL_TYPES)}\n"
        f"- action_category: one of {sorted(ACTION_CATEGORIES)}\n"
        f"- recovery_tag: one of {sorted(RECOVERY_TAGS)}\n"
        "- recommended_tracker: tracker id (use \"gmt_g1\" unless clearly otherwise)\n"
        "- description: one concise sentence\n"
        "- aliases: list of short alternate names\n"
        "- semantic_label: a few descriptive words\n"
        "Return only the JSON object."
    )


def _merge_llm(draft: MotionConfigDraft, raw: Dict[str, Any]) -> MotionConfigDraft:
    def _str(key, default):
        val = raw.get(key)
        return str(val).strip() if isinstance(val, str) and val.strip() else default

    skill_type = _str("skill_type", draft.skill_type)
    if skill_type not in SKILL_TYPES:
        skill_type = draft.skill_type
    action_category = _str("action_category", draft.action_category)
    if action_category not in ACTION_CATEGORIES:
        action_category = draft.action_category
    recovery_tag = _str("recovery_tag", draft.recovery_tag)
    if recovery_tag not in RECOVERY_TAGS:
        recovery_tag = draft.recovery_tag
    aliases = raw.get("aliases")
    aliases = [str(a) for a in aliases] if isinstance(aliases, list) else draft.aliases
    return MotionConfigDraft(
        canonical_name=_str("canonical_name", draft.canonical_name),
        description=_str("description", draft.description),
        skill_type=skill_type,
        action_category=action_category,
        recovery_tag=recovery_tag,
        recommended_tracker=_str("recommended_tracker", draft.recommended_tracker),
        aliases=aliases,
        semantic_label=_str("semantic_label", draft.semantic_label),
        authored_by="llm",
    )


def synthesize_config(inspection: AssetInspection, planner: Optional[Any] = None) -> MotionConfigDraft:
    draft = _deterministic_draft(inspection)
    if planner is None:
        return draft
    try:
        raw = planner.complete_json(_SYSTEM, _user_prompt(inspection))
    except Exception:  # noqa: BLE001 — LLM failure must degrade to deterministic draft
        return draft
    if not isinstance(raw, dict):
        return draft
    return _merge_llm(draft, raw)
