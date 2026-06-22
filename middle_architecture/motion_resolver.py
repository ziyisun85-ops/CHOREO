"""SkillMotion resolver for the CHOREO runtime.

The runtime consumes only SkillMotion entries. This resolver is the boundary
where a requested skill is checked against the library before the tracker starts.
If an entry is missing, it reports the offline generator/import command that can
produce it instead of falling back to a legacy runtime path.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

from middle_architecture.skill_motion import load_skillmotion


@dataclass
class MotionResolveRecord:
    skill_name: str
    library_entry: str
    status: str
    source_type: Optional[str] = None
    source_asset: Optional[str] = None
    source_config: Optional[str] = None
    generator_hint: Optional[str] = None
    message: str = ""


class MissingSkillMotionError(RuntimeError):
    def __init__(self, records: List[MotionResolveRecord]) -> None:
        self.records = records
        lines = ["Missing SkillMotion entries:"]
        for record in records:
            lines.append(
                f"- {record.skill_name} -> {record.library_entry}: {record.message}"
            )
            if record.generator_hint:
                lines.append(f"  generator: {record.generator_hint}")
        super().__init__("\n".join(lines))


class SkillMotionResolver:
    def __init__(
        self,
        library_root: str = "skillmotion_library",
        source_config_dir: str = "configs/sources",
    ) -> None:
        self.library_root = Path(library_root)
        self.source_config_dir = Path(source_config_dir)
        self._source_index = self._build_source_index()

    def ensure_available(
        self,
        skill_registry,
        skill_plan,
        transition_registry=None,
        config: Optional[Dict[str, Any]] = None,
    ) -> List[MotionResolveRecord]:
        records = []
        missing = []
        for skill_name in self.required_skill_names(
            skill_plan, transition_registry=transition_registry, config=config
        ):
            record = self.resolve_skill(skill_registry, skill_name)
            records.append(record)
            if record.status != "available":
                missing.append(record)
        if missing:
            raise MissingSkillMotionError(missing)
        return records

    def resolve_skill(self, skill_registry, skill_name: str) -> MotionResolveRecord:
        spec = skill_registry.get(skill_name)
        library_entry = str(getattr(spec, "library_entry", "") or skill_name)
        library_root = Path(getattr(spec, "library_root", None) or self.library_root)
        source_hint = self._source_index.get(library_entry) or self._source_index.get(skill_name)
        try:
            motion = load_skillmotion(str(library_root), library_entry)
        except Exception as exc:
            hint = source_hint or {}
            return MotionResolveRecord(
                skill_name=skill_name,
                library_entry=library_entry,
                status="missing",
                source_config=hint.get("source_config"),
                generator_hint=hint.get("generator_hint"),
                message=str(exc),
            )
        return MotionResolveRecord(
            skill_name=skill_name,
            library_entry=library_entry,
            status="available",
            source_type=motion.source.type,
            source_asset=motion.source.original_asset,
            source_config=(source_hint or {}).get("source_config"),
            generator_hint=(source_hint or {}).get("generator_hint"),
        )

    def required_skill_names(
        self,
        skill_plan,
        transition_registry=None,
        config: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        names: List[str] = []

        def add(value: Optional[str]) -> None:
            if value and value not in names:
                names.append(str(value))

        cfg = config or {}
        initial = cfg.get("initial_stabilization") or {}
        if initial.get("enabled"):
            add(initial.get("stand_ready_skill", "stable_stand_bridge"))

        planner = cfg.get("transition_planner") or {}
        if planner.get("enabled"):
            add(planner.get("stand_ready_skill", "stable_stand_bridge"))

        sequence = list(getattr(skill_plan, "sequence", []) or [])
        for item in sequence:
            add(item.skill)

        if transition_registry is not None:
            for prev_item, next_item in zip(sequence, sequence[1:]):
                try:
                    spec = transition_registry.get(prev_item.skill, next_item.skill)
                except Exception:
                    continue
                if spec.mode == "bridge":
                    add(spec.bridge_skill)

        monitor = cfg.get("execution_monitor") or {}
        recovery = monitor.get("recovery") or {}
        if recovery.get("executable"):
            for skill_name in recovery.get("preferred_skills") or []:
                add(skill_name)
            add(recovery.get("default_reentry_skill"))

        return names

    def _build_source_index(self) -> Dict[str, Dict[str, str]]:
        index: Dict[str, Dict[str, str]] = {}
        if not self.source_config_dir.exists():
            return index
        for path in sorted(self.source_config_dir.glob("*.yaml")):
            try:
                raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            for entry, hint in self._source_hints(path, raw):
                index.setdefault(entry, hint)
        return index

    def _source_hints(self, path: Path, raw: Dict[str, Any]) -> Iterable[tuple]:
        if isinstance(raw.get("skills"), dict):
            for skill_name, spec in raw["skills"].items():
                if not isinstance(spec, dict):
                    continue
                entry = str(spec.get("library_entry") or skill_name)
                yield entry, {
                    "source_config": str(path),
                    "generator_hint": (
                        f"python scripts/convert_qpos_clips_to_skillmotion.py "
                        f"--skills {path.as_posix()} --output {self.library_root.as_posix()}"
                    ),
                }
            return

        output = raw.get("output") or {}
        if not isinstance(output, dict):
            return
        skill_name = output.get("skill_name")
        if not skill_name:
            return
        entry = Path(str(output.get("skillmotion_export_path") or skill_name)).name
        mode = raw.get("mode")
        source_type = raw.get("source_type")
        if source_type == "diffusion_generated":
            hint = (
                f"python scripts/diffusion/generate_mdm_motion.py via {path.as_posix()}, "
                "then export with DiffusionMotionAdapter"
            )
        elif mode in {"placeholder", "real"}:
            hint = f"python scripts/rollout_rl_policy_to_skillmotion.py --config {path.as_posix()}"
        else:
            hint = f"source config available at {path.as_posix()}"
        yield str(entry), {"source_config": str(path), "generator_hint": hint}
