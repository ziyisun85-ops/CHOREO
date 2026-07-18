"""Planner-only semantic action retrieval; no asset files are opened here."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from task_plan.planner_interface import LLMSkillStep
from task_plan.skill_registry import SkillRegistry, SkillSpec


@dataclass(frozen=True)
class PlannerSkillEntry:
    action_id: str
    description: str
    aliases: List[str]
    spec: SkillSpec

    @property
    def name(self) -> str:
        return self.action_id

    @property
    def asset_id(self) -> Optional[str]:
        return self.spec.asset_id


@dataclass(frozen=True)
class SkillRetrievalRecord:
    intent: str
    canonical_skill: str
    matched_skill: Optional[str]
    asset_id: Optional[str]
    match_stage: str
    status: str
    score: float
    message: str
    source_type: Optional[str] = None
    generator_hint: Optional[str] = None

    @property
    def action_id(self) -> Optional[str]:
        return self.matched_skill

    @property
    def library_entry(self) -> Optional[str]:
        return self.asset_id

    def to_dict(self) -> Dict[str, object]:
        return {
            "intent": self.intent,
            "canonical_skill": self.canonical_skill,
            "action_id": self.matched_skill,
            "asset_id": self.asset_id,
            "match_stage": self.match_stage,
            "status": self.status,
            "score": self.score,
            "message": self.message,
            "source_type": self.source_type,
            "generator_hint": self.generator_hint,
        }


class SkillRetriever:
    def __init__(
        self,
        planner_skills_config: str | Path = "configs/skills.yaml",
        aliases: Optional[Dict[str, str]] = None,
        **_ignored,
    ) -> None:
        self.registry = SkillRegistry.from_yaml(planner_skills_config)
        self.entries = {
            action_id: PlannerSkillEntry(
                action_id=action_id,
                description=spec.description,
                aliases=list(spec.aliases),
                spec=spec,
            )
            for action_id, spec in self.registry.planner_actions().items()
        }
        self.aliases = self._build_aliases(aliases or {})

    def resolve(self, step: LLMSkillStep) -> SkillRetrievalRecord:
        canonical = str(step.canonical_skill or "").strip()
        intent = str(step.intent or "").strip()
        if canonical in self.entries:
            return self._record(step, canonical, "exact", 1.0)
        alias = self.aliases.get(self._norm(canonical or intent))
        if alias:
            return self._record(step, alias, "alias", 0.9)
        action_id, score = self._semantic_match(intent, canonical)
        if action_id:
            return self._record(step, action_id, "semantic", score)
        return SkillRetrievalRecord(
            intent=intent,
            canonical_skill=canonical,
            matched_skill=None,
            asset_id=None,
            match_stage="missing",
            status="missing",
            score=0.0,
            message=f"missing action for intent={intent!r} canonical={canonical!r}",
        )

    def spec_for(self, action_id: str) -> SkillSpec:
        return self.entries[action_id].spec

    def _record(self, step: LLMSkillStep, action_id: str, stage: str, score: float) -> SkillRetrievalRecord:
        spec = self.entries[action_id].spec
        primary = spec.source_candidates()[0]
        source_type = str(primary.get("source_type") or "skill")
        source_config = primary.get("source_config")
        return SkillRetrievalRecord(
            intent=step.intent,
            canonical_skill=step.canonical_skill,
            matched_skill=action_id,
            asset_id=None,
            match_stage=stage,
            status="available",
            score=score,
            message="validated planner action available",
            source_type=source_type,
            generator_hint=(f"runtime generation from {source_config}" if source_config else None),
        )

    def _build_aliases(self, overrides: Dict[str, str]) -> Dict[str, str]:
        aliases: Dict[str, str] = {}
        for action_id, entry in self.entries.items():
            aliases[self._norm(action_id)] = action_id
            for alias in entry.aliases:
                aliases[self._norm(alias)] = action_id
        for alias, action_id in overrides.items():
            if action_id in self.entries:
                aliases[self._norm(alias)] = action_id
        return aliases

    def _semantic_match(self, intent: str, canonical: str) -> Tuple[Optional[str], float]:
        query = self._tokens(f"{intent} {canonical}")
        best: Tuple[Optional[str], float] = (None, 0.0)
        for action_id, entry in self.entries.items():
            candidate = self._tokens(f"{action_id} {entry.description} {' '.join(entry.aliases)}")
            overlap = query & candidate
            if not overlap:
                continue
            score = len(overlap) / float(len(query | candidate))
            if score > best[1]:
                best = (action_id, score)
        return best

    @staticmethod
    def _norm(value: str) -> str:
        text = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
        return re.sub(r"\s+", " ", text)

    @classmethod
    def _tokens(cls, value: str) -> set[str]:
        return {token for token in re.split(r"[^a-z0-9]+", cls._norm(value)) if token}
