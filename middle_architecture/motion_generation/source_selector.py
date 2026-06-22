"""Rule-based motion source selector for missing CHOREO skills."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
import re
from typing import Dict, List, Optional, Set

import yaml

from middle_architecture.motion_generation.missing_skill import MissingSkillRequest


class MotionSource(str, Enum):
    EXISTING_LIBRARY = "existing_library"
    QPOS_CLIP = "qpos_clip"
    DIFFUSION_UPPER_BODY = "diffusion_upper_body"
    DIFFUSION_FULL_BODY = "diffusion_full_body"
    MANUAL_RETARGET = "manual_retarget"
    FUTURE_RL = "future_rl"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class SourceDecision:
    source_type: MotionSource
    confidence: float
    risk_level: str
    reason: str
    required_pipeline: List[str]
    fallback_source: MotionSource

    def to_dict(self) -> Dict[str, object]:
        raw = asdict(self)
        raw["source_type"] = self.source_type.value
        raw["fallback_source"] = self.fallback_source.value
        return raw


class RuleBasedSourceSelector:
    """Conservative source routing for missing skills.

    It never auto-selects RL. RL remains the `future_rl` enum and blocked backend
    until policy selection/rollout is explicitly implemented.
    """

    def __init__(
        self,
        source_config_dir: str | Path = "configs/sources",
        planner_skills_config: str | Path = "configs/final_planner_skills.yaml",
    ) -> None:
        self.source_config_dir = Path(source_config_dir)
        self.planner_skills_config = Path(planner_skills_config)
        self.qpos_skills = self._load_qpos_source_skills()

    def select(self, request: MissingSkillRequest) -> SourceDecision:
        text = self._norm(" ".join([request.intent, request.canonical_skill]))
        if request.library_matches:
            return SourceDecision(
                source_type=MotionSource.EXISTING_LIBRARY,
                confidence=0.98,
                risk_level="low",
                reason="retriever reported an existing library match",
                required_pipeline=["skillmotion_lookup"],
                fallback_source=MotionSource.UNSUPPORTED,
            )

        if self._is_high_dynamics(text):
            return SourceDecision(
                source_type=MotionSource.UNSUPPORTED,
                confidence=0.85,
                risk_level="high",
                reason="high-dynamics contact motion is unsupported in this MVP",
                required_pipeline=["human_review", "manual_retarget"],
                fallback_source=MotionSource.MANUAL_RETARGET,
            )

        if self._is_upper_body_gesture(text) and not request.task_context.requires_locomotion and not request.task_context.requires_contact_change:
            return SourceDecision(
                source_type=MotionSource.DIFFUSION_UPPER_BODY,
                confidence=0.78,
                risk_level="medium",
                reason="upper-body gesture can reuse upper_body_wave_v1 diffusion retargeting",
                required_pipeline=[
                    "text_to_human_motion",
                    "upper_body_wave_v1_retarget",
                    "validation_gate",
                ],
                fallback_source=MotionSource.MANUAL_RETARGET,
            )

        expressive_generated = (
            self._is_expressive_full_body(text)
            and (
                request.task_context.requires_locomotion
                or request.task_context.requires_contact_change
                or "generated" in text
                or "freestyle" in text
            )
        )
        if expressive_generated:
            return SourceDecision(
                source_type=MotionSource.DIFFUSION_FULL_BODY,
                confidence=0.62,
                risk_level="high",
                reason="expressive or full-body motion with no exact library match",
                required_pipeline=[
                    "text_to_human_motion",
                    "full_body_retarget_dryrun",
                    "validation_gate",
                ],
                fallback_source=MotionSource.MANUAL_RETARGET,
            )

        if self._has_qpos_source(text):
            return SourceDecision(
                source_type=MotionSource.QPOS_CLIP,
                confidence=0.86,
                risk_level="low",
                reason="legacy qpos clip source descriptor can import this skill",
                required_pipeline=["qpos_clip_adapter", "validation_gate"],
                fallback_source=MotionSource.MANUAL_RETARGET,
            )

        if self._is_expressive_full_body(text) or request.task_context.requires_locomotion or request.task_context.requires_contact_change:
            return SourceDecision(
                source_type=MotionSource.DIFFUSION_FULL_BODY,
                confidence=0.62,
                risk_level="high",
                reason="expressive or full-body motion with no exact library match",
                required_pipeline=[
                    "text_to_human_motion",
                    "full_body_retarget_dryrun",
                    "validation_gate",
                ],
                fallback_source=MotionSource.MANUAL_RETARGET,
            )

        return SourceDecision(
            source_type=MotionSource.UNSUPPORTED,
            confidence=0.30,
            risk_level="high",
            reason="no safe source rule matched this missing skill",
            required_pipeline=["manual_review"],
            fallback_source=MotionSource.MANUAL_RETARGET,
        )

    def _load_qpos_source_skills(self) -> Set[str]:
        skills: Set[str] = set()
        root = self.source_config_dir
        if not root.is_absolute():
            root = Path.cwd() / root
        if not root.exists():
            return skills
        for path in root.glob("*.yaml"):
            try:
                raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            if not isinstance(raw.get("skills"), dict):
                continue
            for name, spec in raw["skills"].items():
                skills.add(self._norm(str(name)))
                if isinstance(spec, dict):
                    skills.add(self._norm(str(spec.get("library_entry") or name)))
                    desc = str(spec.get("description") or "")
                    if desc:
                        skills.update(self._tokens(desc))
        return skills

    def _has_qpos_source(self, text: str) -> bool:
        tokens = set(text.split())
        if text in self.qpos_skills:
            return True
        return any(skill in text for skill in self.qpos_skills if len(skill) > 3) or bool(tokens & self.qpos_skills)

    @staticmethod
    def _is_upper_body_gesture(text: str) -> bool:
        return any(word in text for word in ["wave", "point", "salute", "gesture", "hand"])

    @staticmethod
    def _is_expressive_full_body(text: str) -> bool:
        return any(word in text for word in ["dance", "turn", "spin", "crouch", "walk", "run"])

    @staticmethod
    def _is_high_dynamics(text: str) -> bool:
        return any(word in text for word in ["backflip", "flip", "jump", "cartwheel"])

    @staticmethod
    def _norm(value: str) -> str:
        text = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
        return re.sub(r"\s+", " ", text)

    @classmethod
    def _tokens(cls, value: str) -> Set[str]:
        return {tok for tok in re.split(r"[^a-z0-9]+", cls._norm(value)) if tok}


class LearnedSourceSelector:
    """Future learned selector interface."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = model_path

    def select(self, request: MissingSkillRequest) -> SourceDecision:
        raise NotImplementedError("learned source selection is future work")
