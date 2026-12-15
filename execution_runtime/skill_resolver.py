"""Resolve planner action_id values to validated concrete or generative sources."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from source_adapter.skill import load_skill


DEFAULT_SKILLS_ROOT = Path("assets/actions/skills")


def _passed(source: Dict[str, Any], check: str) -> bool:
    result = dict(source.get("validation") or {}).get(check) or {}
    return str(result.get("status") or "").lower() == "passed"


@dataclass
class SkillResolveRecord:
    action_id: str
    status: str
    source_type: str
    asset_id: Optional[str] = None
    source_config: Optional[str] = None
    resolved_library_root: Optional[str] = None
    selection_reason: str = ""
    message: str = ""
    selection_strategy: str = "priority"
    selection_elapsed_ns: int = 0
    candidates: List[Dict[str, Any]] = field(default_factory=list)

    # ponytail: read-only aliases keep older experiment scripts running while
    # the primary contract is action_id/asset_id.
    @property
    def skill_name(self) -> str:
        return self.action_id

    @property
    def library_entry(self) -> str:
        return self.asset_id or self.action_id

    @property
    def library_root(self) -> str:
        return str(self.resolved_library_root or DEFAULT_SKILLS_ROOT)

    @property
    def source_asset(self) -> Optional[str]:
        return self.asset_id

    @property
    def generator_hint(self) -> Optional[str]:
        if not self.source_config:
            return None
        return f"runtime trajectory generation from {self.source_config}"


class MissingSkillError(RuntimeError):
    def __init__(self, records: List[SkillResolveRecord]) -> None:
        self.records = records
        details = "; ".join(f"{item.action_id}: {item.message}" for item in records)
        super().__init__(f"Unavailable actions: {details}")


class SkillResolver:
    def __init__(
        self,
        skills_root: str | Path = DEFAULT_SKILLS_ROOT,
        source_config_dir: str | Path = "configs/sources",
        **legacy: Any,
    ) -> None:
        # Older callers used library_root; accepting it costs one line and
        # prevents data-path breakage during the repository migration.
        self.skills_root = Path(legacy.get("library_root") or skills_root)
        self.source_config_dir = Path(source_config_dir)

    def ensure_available(
        self,
        skill_registry,
        skill_plan,
        transition_registry=None,
        config: Optional[Dict[str, Any]] = None,
    ) -> List[SkillResolveRecord]:
        records = [
            self.resolve_skill(skill_registry, action_id)
            for action_id in self.required_skill_names(
                skill_plan, transition_registry=transition_registry, config=config
            )
        ]
        missing = [item for item in records if item.status not in {"available", "generatable"}]
        if missing:
            raise MissingSkillError(missing)
        return records

    def resolve_skill(
        self,
        skill_registry,
        action_id: str,
        *,
        entry_state: Optional[Dict[str, Any]] = None,
        strategy: str = "priority",
        fixed_asset_id: Optional[str] = None,
    ) -> SkillResolveRecord:
        started_ns = time.perf_counter_ns()
        if strategy not in {"fixed", "priority", "state_match", "full"}:
            raise ValueError(f"unsupported asset selection strategy: {strategy}")
        spec = skill_registry.get(action_id)
        if strategy == "priority" and getattr(spec, "default_asset_id", None):
            strategy, fixed_asset_id = "fixed", spec.default_asset_id
        failures: List[str] = []
        available: List[Dict[str, Any]] = []
        for source in spec.source_candidates():
            source_type = str(source.get("source_type") or "skill")
            priority = int(source.get("priority", 0) or 0)
            if not _passed(source, "single_skill"):
                failures.append(f"{source_type}: single_skill validation not passed")
                continue

            if source_type == "skill":
                asset_id = str(source.get("asset_id") or "")
                source_root = Path(source.get("skills_root") or self.skills_root)
                path = source_root / asset_id
                if not asset_id or not (path / "metadata.yaml").exists():
                    failures.append(f"asset {asset_id or '<missing>'} not found under {source_root}")
                    continue
                try:
                    skill = load_skill(str(source_root), asset_id)
                except Exception as exc:
                    failures.append(f"asset {asset_id}: {exc}")
                    continue
                identity = getattr(skill, "asset_id", None)
                if identity and str(identity) != asset_id:
                    failures.append(f"asset identity mismatch: directory={asset_id}, metadata={identity}")
                    continue
                if not spec.alias_of and str(skill.action_id or "") != action_id:
                    failures.append(
                        f"asset {asset_id} belongs to action {skill.action_id!r}, not {action_id!r}"
                    )
                    continue
                metadata = yaml.safe_load((path / "metadata.yaml").read_text(encoding="utf-8")) or {}
                quality = dict(metadata.get("quality") or {})
                state_score = self._entry_state_score(skill, entry_state)
                quality_score = (
                    2.0 * float(quality.get("tracking_error_mean") or 0.0)
                    + float(quality.get("foot_slip_score") or 0.0)
                )
                available.append({
                    "priority": priority,
                    "state_score": state_score,
                    "quality_score": quality_score,
                    "record": SkillResolveRecord(
                        action_id=action_id,
                        status="available",
                        source_type="skill",
                        asset_id=asset_id,
                        resolved_library_root=str(source_root),
                        selection_strategy=strategy,
                    ),
                })
                continue

            if source_type in {"rl", "diffusion"}:
                config_value = source.get("source_config")
                config_path = Path(str(config_value or ""))
                if not config_value or not config_path.exists():
                    failures.append(f"{source_type}: source config missing: {config_value or '<unset>'}")
                    continue
                if source_type == "rl" and not _passed(source, "runtime_generation"):
                    failures.append("rl: runtime_generation validation not passed")
                    continue
                available.append({
                    "priority": priority,
                    "state_score": 0.0,
                    "quality_score": 0.0,
                    "record": SkillResolveRecord(
                        action_id=action_id,
                        status="generatable",
                        source_type=source_type,
                        source_config=str(config_value),
                        selection_strategy=strategy,
                    ),
                })
                continue

            failures.append(f"unsupported source_type={source_type}")

        if available:
            self._score_candidates(available)
            if strategy == "fixed":
                selected = next(
                    (
                        item for item in available
                        if item["record"].asset_id == str(fixed_asset_id or "")
                    ),
                    None,
                )
                if selected is None:
                    return SkillResolveRecord(
                        action_id=action_id,
                        status="missing",
                        source_type="none",
                        message=f"fixed asset unavailable: {fixed_asset_id or '<unset>'}",
                        selection_strategy=strategy,
                        selection_elapsed_ns=time.perf_counter_ns() - started_ns,
                        candidates=self._candidate_summaries(available),
                    )
            elif strategy == "state_match":
                selected = min(
                    available,
                    key=lambda item: (
                        item["state_score"], -item["priority"],
                        item["record"].asset_id or item["record"].source_config or "",
                    ),
                )
            elif strategy == "full":
                selected = min(
                    available,
                    key=lambda item: (
                        item["full_score"],
                        item["record"].asset_id or item["record"].source_config or "",
                    ),
                )
            else:
                selected = min(
                    available,
                    key=lambda item: (
                        -item["priority"],
                        item["record"].asset_id or item["record"].source_config or "",
                    ),
                )
            record = selected["record"]
            record.selection_reason = (
                f"strategy={strategy} priority={selected['priority']} "
                f"state_score={selected['state_score']:.6f} "
                f"quality_score={selected['quality_score']:.6f} "
                f"full_score={selected['full_score']:.6f}"
            )
            record.selection_elapsed_ns = time.perf_counter_ns() - started_ns
            record.candidates = self._candidate_summaries(available)
            return record
        return SkillResolveRecord(
            action_id=action_id,
            status="missing",
            source_type="none",
            message="; ".join(failures) or "no registered sources",
            selection_strategy=strategy,
            selection_elapsed_ns=time.perf_counter_ns() - started_ns,
        )

    @staticmethod
    def _entry_state_score(skill, entry_state: Optional[Dict[str, Any]]) -> float:
        if not entry_state:
            return 0.0
        qpos = np.asarray(skill.qpos[0], dtype=np.float64)
        qvel = np.asarray(skill.qvel[0], dtype=np.float64)
        score = 0.0
        current_dof = entry_state.get("dof_pos")
        if current_dof is not None:
            from execution_runtime.g1_joints import convert_g1_joints, joint_order_for_width
            current = np.asarray(current_dof, dtype=np.float32)
            target = convert_g1_joints(qpos[7:], skill.dof_order, joint_order_for_width(current.size))
            score += float(np.mean(np.abs(target - current)))
        current_quat = entry_state.get("root_quat")
        if current_quat is not None:
            current = np.asarray(current_quat, dtype=np.float64)
            current_xyzw = np.array([current[1], current[2], current[3], current[0]])
            target = qpos[3:7]
            current_xyzw /= max(float(np.linalg.norm(current_xyzw)), 1e-12)
            target /= max(float(np.linalg.norm(target)), 1e-12)
            score += 0.3 * 2.0 * float(
                np.arccos(np.clip(abs(float(np.dot(current_xyzw, target))), 0.0, 1.0))
            )
        current_velocity = entry_state.get("root_lin_vel")
        if current_velocity is not None:
            score += 0.2 * float(
                np.linalg.norm(qvel[:3] - np.asarray(current_velocity, dtype=np.float64))
            )
        elif entry_state.get("root_lin_vel_norm") is not None:
            score += 0.2 * abs(
                float(np.linalg.norm(qvel[:3])) - float(entry_state["root_lin_vel_norm"])
            )
        height = entry_state.get("root_height")
        if height is not None:
            score += 0.8 * abs(float(qpos[2]) - float(height))
        return score

    @staticmethod
    def _score_candidates(candidates: List[Dict[str, Any]]) -> None:
        def normalized(key: str, *, reverse: bool = False) -> List[float]:
            values = np.asarray([float(item[key]) for item in candidates], dtype=np.float64)
            lo, hi = float(np.min(values)), float(np.max(values))
            out = np.zeros_like(values) if hi <= lo else (values - lo) / (hi - lo)
            return (1.0 - out if reverse and hi > lo else out).tolist()

        priority_cost = normalized("priority", reverse=True)
        state_cost = normalized("state_score")
        quality_cost = normalized("quality_score")
        for item, p_cost, s_cost, q_cost in zip(
            candidates, priority_cost, state_cost, quality_cost
        ):
            item["priority_cost"] = p_cost
            item["state_cost"] = s_cost
            item["quality_cost"] = q_cost
            item["full_score"] = 0.2 * p_cost + 0.5 * s_cost + 0.3 * q_cost

    @staticmethod
    def _candidate_summaries(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "asset_id": item["record"].asset_id,
                "source_type": item["record"].source_type,
                "source_config": item["record"].source_config,
                "priority": item["priority"],
                "state_score": item["state_score"],
                "quality_score": item["quality_score"],
                "full_score": item["full_score"],
            }
            for item in candidates
        ]

    def required_skill_names(
        self,
        skill_plan,
        transition_registry=None,
        config: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        names: List[str] = []

        def add(value: Optional[str]) -> None:
            if value and str(value) not in names:
                names.append(str(value))

        cfg = config or {}
        initial = cfg.get("initial_stabilization") or {}
        if initial.get("enabled"):
            add(initial.get("stand_ready_skill", "stable_stand_bridge"))
        planner = cfg.get("transition_planner") or {}
        if planner.get("enabled"):
            add(planner.get("stand_ready_skill", "stable_stand_bridge"))

        sequence = list(getattr(skill_plan, "sequence", []) or [])
        executable_sequence = [
            item
            for item in sequence
            if str(getattr(item, "status", "ready")) in {"ready", "generated"}
        ]
        for item in executable_sequence:
            add(item.skill)
        if transition_registry is not None:
            for previous, following in zip(executable_sequence, executable_sequence[1:]):
                try:
                    transition = transition_registry.get(previous.skill, following.skill)
                except Exception:
                    continue
                if transition.mode == "bridge":
                    add(transition.bridge_skill)

        recovery = (cfg.get("execution_monitor") or {}).get("recovery") or {}
        if recovery.get("executable"):
            for action_id in recovery.get("preferred_skills") or []:
                add(action_id)
            add(recovery.get("default_reentry_skill"))
        return names
