"""Rule-based motion source selector for missing CHOREO skills."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set

import yaml

from source_adapter.generation.missing_skill import MissingSkillRequest
from source_adapter.generation.profiles import GeneratorProfile, GeneratorRegistry


class MotionSource(str, Enum):
    EXISTING_LIBRARY = "existing_library"
    QPOS_CLIP = "qpos_clip"
    DIFFUSION_UPPER_BODY = "diffusion_upper_body"
    DIFFUSION_FULL_BODY = "diffusion_full_body"
    TEXT_MOTION = "text_motion"
    MANUAL_RETARGET = "manual_retarget"
    RL_COMMAND = "rl_command"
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
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        raw = asdict(self)
        raw["source_type"] = self.source_type.value
        raw["fallback_source"] = self.fallback_source.value
        return raw


# Stable motion-capability categories the LLM emits as action_category. These map
# the requested capability onto a motion source independently of free-text intent.
CATEGORY_SOURCE_MAP: Dict[str, MotionSource] = {
    "locomotion": MotionSource.QPOS_CLIP,
    "upper_body_gesture": MotionSource.DIFFUSION_UPPER_BODY,
    "upper_body_strike": MotionSource.DIFFUSION_FULL_BODY,
    "full_body_expressive": MotionSource.DIFFUSION_FULL_BODY,
    "high_dynamics_contact": MotionSource.UNSUPPORTED,
}


class RuleBasedSourceSelector:
    """Conservative source routing for missing skills.

    Verified command policies may be selected from GeneratorRegistry. Legacy
    speculative RL routes remain blocked as ``future_rl``.
    """

    def __init__(
        self,
        source_config_dir: str | Path = "configs/sources",
        planner_skills_config: str | Path = "configs/skills.yaml",
        generator_registry_path: str | Path = "configs/generators.yaml",
        generator_registry: Optional[GeneratorRegistry] = None,
    ) -> None:
        self.source_config_dir = Path(source_config_dir)
        self.planner_skills_config = Path(planner_skills_config)
        self.qpos_skills = self._load_qpos_source_skills()
        self.diffusion_sources = self._load_diffusion_sources()
        registry_path = Path(generator_registry_path)
        self.generator_registry = generator_registry
        if self.generator_registry is None and registry_path.exists():
            self.generator_registry = GeneratorRegistry.from_yaml(registry_path)

    def select(self, request: MissingSkillRequest) -> SourceDecision:
        profile = self._generator_profile(request)
        decision = self._profile_decision(profile) if profile is not None else self._route(request)
        ctx = request.task_context
        context_meta: Dict[str, Any] = {
            "action_category": str(getattr(request, "action_category", "") or ""),
            "previous_skill": ctx.previous_skill,
            "next_skill": ctx.next_skill,
            "requires_locomotion": ctx.requires_locomotion,
            "requires_contact_change": ctx.requires_contact_change,
        }
        merged = dict(decision.metadata or {})
        merged.update(context_meta)
        if decision.source_type in {
            MotionSource.DIFFUSION_UPPER_BODY,
            MotionSource.DIFFUSION_FULL_BODY,
        }:
            source = self._select_diffusion_source(
                context_meta["action_category"],
                request_text=self._norm(" ".join([request.intent, request.canonical_skill])),
            )
            if source is not None and not merged.get("source_config"):
                merged.update(
                    {
                        "source_config": source["path"],
                        "source_config_name": source["name"],
                        "source_config_supported_categories": sorted(source["categories"]),
                    }
                )
        return replace(decision, metadata=merged)

    def _generator_profile(self, request: MissingSkillRequest) -> Optional[GeneratorProfile]:
        if request.library_matches or self.generator_registry is None:
            return None
        candidates = self.generator_registry.candidates(request)
        if not candidates:
            return None
        # Prefer a verified diffusion generator for novel missing skills. RL
        # command policies remain a fallback when no compatible diffusion
        # profile is available for the request contract.
        generative = [profile for profile in candidates if profile.kind in {"diffusion", "text_motion"}]
        return (generative or candidates)[0]

    @staticmethod
    def _profile_decision(profile: GeneratorProfile) -> SourceDecision:
        if profile.kind == "rl_command":
            source = MotionSource.RL_COMMAND
        elif profile.kind == "text_motion":
            source = MotionSource.TEXT_MOTION
        elif profile.output_representation.asset_type == "human_motion":
            source = MotionSource.DIFFUSION_FULL_BODY
        else:
            source = MotionSource.DIFFUSION_FULL_BODY
        return SourceDecision(
            source_type=source,
            confidence=0.95,
            risk_level="medium",
            reason=f"verified generator profile {profile.generator_id} matches the request contract",
            required_pipeline=["generate_motion", "retarget_to_g1", "gmt_tracker_audit", "skill_registration"],
            fallback_source=MotionSource.UNSUPPORTED,
            metadata={
                "generator_id": profile.generator_id,
                "generator_kind": profile.kind,
                "generator_profile": profile.to_dict(),
                "source_config": profile.source_config,
            },
        )

    def _route(self, request: MissingSkillRequest) -> SourceDecision:
        text = self._norm(" ".join([request.intent, request.canonical_skill]))
        if request.library_matches:
            return SourceDecision(
                source_type=MotionSource.EXISTING_LIBRARY,
                confidence=0.98,
                risk_level="low",
                reason="retriever reported an existing library match",
                required_pipeline=["skill_lookup"],
                fallback_source=MotionSource.UNSUPPORTED,
            )

        category = self._norm(getattr(request, "action_category", "")).replace(" ", "_")
        category_decision = self._category_decision(category, text)
        if category_decision is not None:
            return category_decision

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

    def _category_decision(self, category: str, text: str) -> Optional[SourceDecision]:
        """Capability-type routing keyed on the LLM action_category.

        Returns None when no category was provided so the legacy keyword rules
        run. The synthesis backends themselves stay honest: full-body/strike
        routes here, but the generator returns a structured blocked result
        offline (no full-body retarget profile exists yet).
        """
        source = CATEGORY_SOURCE_MAP.get(category)
        if source is None:
            return None
        if source == MotionSource.QPOS_CLIP and not self._has_qpos_source(text):
            # No qpos descriptor for this locomotion skill; let it fall to the
            # expressive/full-body diffusion route instead of a dead qpos hint.
            source = MotionSource.DIFFUSION_FULL_BODY
        if source == MotionSource.DIFFUSION_UPPER_BODY:
            return SourceDecision(
                source_type=source,
                confidence=0.78,
                risk_level="medium",
                reason=f"action_category={category!r} -> upper-body retarget (upper_body_wave_v1)",
                required_pipeline=[
                    "humanml3d_retrieval",
                    "text_to_human_motion",
                    "upper_body_wave_v1_retarget",
                    "tracker_audit",
                    "validation_gate",
                ],
                fallback_source=MotionSource.MANUAL_RETARGET,
            )
        if source == MotionSource.DIFFUSION_FULL_BODY:
            return SourceDecision(
                source_type=source,
                confidence=0.62,
                risk_level="high",
                reason=f"action_category={category!r} -> full-body diffusion + G1 retarget",
                required_pipeline=[
                    "humanml3d_retrieval",
                    "text_to_human_motion",
                    "full_body_retarget",
                    "tracker_audit",
                    "validation_gate",
                ],
                fallback_source=MotionSource.MANUAL_RETARGET,
            )
        if source == MotionSource.QPOS_CLIP:
            return SourceDecision(
                source_type=source,
                confidence=0.86,
                risk_level="low",
                reason=f"action_category={category!r} -> qpos clip source import",
                required_pipeline=["qpos_clip_adapter", "tracker_audit", "validation_gate"],
                fallback_source=MotionSource.MANUAL_RETARGET,
            )
        if source == MotionSource.UNSUPPORTED:
            return SourceDecision(
                source_type=source,
                confidence=0.85,
                risk_level="high",
                reason=f"action_category={category!r} -> high-dynamics contact unsupported in this round",
                required_pipeline=["human_review", "manual_retarget"],
                fallback_source=MotionSource.MANUAL_RETARGET,
            )
        return None

    def _load_diffusion_sources(self) -> List[Dict[str, Any]]:
        """Index configs/sources/*.yaml diffusion sources by action_category.

        Legacy configs without `supported_action_categories` (e.g. the MDM source)
        fall back to their `role.skill_type` so existing routing keeps working.
        """
        sources: List[Dict[str, Any]] = []
        root = self.source_config_dir
        if not root.is_absolute():
            root = Path.cwd() / root
        if not root.exists():
            return sources
        for path in sorted(root.glob("*.yaml")):
            try:
                raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            if not isinstance(raw, dict) or raw.get("source_type") != "diffusion_generated":
                continue
            categories = raw.get("supported_action_categories")
            if not categories:
                role = raw.get("role") or {}
                skill_type = role.get("skill_type") if isinstance(role, dict) else None
                categories = [skill_type] if skill_type else []
            norm_categories = {
                self._norm(c).replace(" ", "_") for c in categories if c
            }
            output = raw.get("output") or {}
            retargeting = raw.get("retargeting") or {}
            retarget_profile = (
                retargeting.get("retarget_profile")
                if isinstance(retargeting, dict)
                else str(retargeting)
            )
            sources.append(
                {
                    "path": str(path),
                    "name": str(raw.get("source_name") or path.stem),
                    "categories": norm_categories,
                    "selector_text": self._norm(
                        " ".join(
                            [
                                str(raw.get("source_name") or path.stem),
                                str((raw.get("generation") or {}).get("prompt") or ""),
                            ]
                        )
                    ),
                    "retarget_profile": str(retarget_profile or ""),
                    "raw_output_format": str(output.get("raw_output_format", "")),
                    "representation": str(output.get("representation", "")),
                }
            )
        return sources

    def _select_diffusion_source(
        self,
        action_category: str,
        *,
        request_text: str = "",
    ) -> Optional[Dict[str, Any]]:
        category = self._norm(action_category).replace(" ", "_")
        if not category:
            return None
        candidates = [
            source for source in self.diffusion_sources
            if category in source["categories"]
        ]
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        tokens = self._tokens(request_text)
        if not tokens:
            return None
        ranked = []
        for source in candidates:
            overlap = len(tokens & self._tokens(str(source.get("selector_text") or "")))
            ranked.append((overlap, source["name"], source))
        best_overlap, _name, best_source = max(ranked, key=lambda item: (item[0], item[1]))
        # ponytail: require at least one shared token when several full-body configs
        # share a category; add explicit intent tags only if prompt-text scoring stops
        # being good enough.
        return best_source if best_overlap > 0 else None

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
