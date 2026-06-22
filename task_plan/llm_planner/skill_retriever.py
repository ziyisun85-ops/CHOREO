"""SkillMotion retrieval boundary for structured planner output."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

from middle_architecture.motion_resolver import SkillMotionResolver
from task_plan.llm_planner.planner_interface import LLMSkillStep
from task_plan.skill_registry import SkillRegistry, SkillSpec


@dataclass(frozen=True)
class PlannerSkillEntry:
    name: str
    library_entry: str
    library_root: str
    fps: float = 30.0
    semantic_label: str = ""
    aliases: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SkillRetrievalRecord:
    intent: str
    canonical_skill: str
    matched_skill: Optional[str]
    library_entry: Optional[str]
    match_stage: str
    status: str
    score: float
    message: str
    source_type: Optional[str] = None
    generator_hint: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "canonical_skill": self.canonical_skill,
            "matched_skill": self.matched_skill,
            "library_entry": self.library_entry,
            "match_stage": self.match_stage,
            "status": self.status,
            "score": self.score,
            "message": self.message,
            "source_type": self.source_type,
            "generator_hint": self.generator_hint,
        }


class SkillRetriever:
    """Resolve LLM skill steps against the approved SkillMotion library."""

    def __init__(
        self,
        planner_skills_config: str | Path = "configs/final_planner_skills.yaml",
        library_root: str | Path = "skillmotion_library",
        aliases: Optional[Dict[str, str]] = None,
    ) -> None:
        self.planner_skills_config = Path(planner_skills_config)
        self.library_root = Path(library_root)
        self.entries = self._load_entries()
        self.aliases = self._build_aliases(aliases or {})

    def resolve(self, step: LLMSkillStep) -> SkillRetrievalRecord:
        canonical = str(step.canonical_skill or "").strip()
        intent = str(step.intent or "").strip()

        if canonical in self.entries:
            return self._availability_record(step, canonical, "exact", 1.0)

        alias_key = self._norm(canonical or intent)
        if alias_key in self.aliases:
            return self._availability_record(step, self.aliases[alias_key], "alias", 0.9)

        semantic_name, score = self._semantic_match(intent, canonical)
        if semantic_name is not None:
            return self._availability_record(step, semantic_name, "semantic", score)

        return SkillRetrievalRecord(
            intent=intent,
            canonical_skill=canonical,
            matched_skill=None,
            library_entry=None,
            match_stage="missing",
            status="missing",
            score=0.0,
            message=f"missing SkillMotion for intent={intent!r} canonical={canonical!r}",
        )

    def spec_for(self, skill_name: str) -> SkillSpec:
        entry = self.entries[skill_name]
        return SkillSpec(
            name=entry.name,
            library_entry=entry.library_entry,
            library_root=entry.library_root,
            default_start_frame=int(entry.raw.get("default_start_frame", 0) or 0),
            default_end_frame=entry.raw.get("default_end_frame"),
            fps=float(entry.fps),
            description=str(entry.raw.get("description", "")),
            matching_mode=entry.raw.get("matching_mode"),
        )

    def _availability_record(
        self,
        step: LLMSkillStep,
        skill_name: str,
        stage: str,
        score: float,
    ) -> SkillRetrievalRecord:
        entry = self.entries[skill_name]
        registry = SkillRegistry({skill_name: self.spec_for(skill_name)})
        resolver = SkillMotionResolver(library_root=entry.library_root)
        record = resolver.resolve_skill(registry, skill_name)
        if record.status != "available":
            return SkillRetrievalRecord(
                intent=step.intent,
                canonical_skill=step.canonical_skill,
                matched_skill=skill_name,
                library_entry=entry.library_entry,
                match_stage=stage,
                status="missing",
                score=score,
                message=record.message,
                generator_hint=record.generator_hint,
            )
        return SkillRetrievalRecord(
            intent=step.intent,
            canonical_skill=step.canonical_skill,
            matched_skill=skill_name,
            library_entry=entry.library_entry,
            match_stage=stage,
            status="available",
            score=score,
            message="available SkillMotion loaded successfully",
            source_type=record.source_type,
            generator_hint=record.generator_hint,
        )

    def _load_entries(self) -> Dict[str, PlannerSkillEntry]:
        path = self.planner_skills_config
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            return {}
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        default_root = str(data.get("library_root") or self.library_root)
        entries: Dict[str, PlannerSkillEntry] = {}
        for section in ["core_planner_skills", "semantic_planner_skills", "skills"]:
            raw_items = data.get(section) or {}
            if not isinstance(raw_items, dict):
                continue
            for name, raw in raw_items.items():
                raw = raw or {}
                entries[str(name)] = PlannerSkillEntry(
                    name=str(name),
                    library_entry=str(raw.get("library_entry") or name),
                    library_root=str(raw.get("library_root") or default_root),
                    fps=float(raw.get("fps", 30.0) or 30.0),
                    semantic_label=str(raw.get("semantic_label") or ""),
                    aliases=[str(v) for v in raw.get("aliases") or []],
                    raw=dict(raw),
                )
        return entries

    def _build_aliases(self, overrides: Dict[str, str]) -> Dict[str, str]:
        aliases: Dict[str, str] = {}
        for name, entry in self.entries.items():
            aliases.setdefault(self._norm(name), name)
            if entry.raw.get("alias_of"):
                aliases[self._norm(name)] = name
            for alias in entry.aliases:
                aliases[self._norm(alias)] = name
        for alias, target in overrides.items():
            if target in self.entries:
                aliases[self._norm(alias)] = target
        return aliases

    def _semantic_match(self, intent: str, canonical: str) -> Tuple[Optional[str], float]:
        query_tokens = self._tokens(" ".join([intent, canonical]))
        if not query_tokens:
            return None, 0.0
        best: Tuple[Optional[str], float] = (None, 0.0)
        for name, entry in self.entries.items():
            if not entry.semantic_label:
                continue
            label_tokens = self._tokens(entry.semantic_label)
            if not label_tokens:
                continue
            overlap = query_tokens & label_tokens
            if not overlap:
                continue
            score = len(overlap) / float(len(query_tokens | label_tokens))
            if score > best[1]:
                best = (name, score)
        return best

    @staticmethod
    def _norm(value: str) -> str:
        text = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
        return re.sub(r"\s+", " ", text)

    @classmethod
    def _tokens(cls, value: str) -> set:
        return {tok for tok in re.split(r"[^a-z0-9]+", cls._norm(value)) if tok}
