"""Lower validated LLM skill plans into CHOREO runtime YAML bundles."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Optional

import yaml


@dataclass(frozen=True)
class PlannedSkillSpec:
    skill: str
    library_entry: str
    source_type: str
    role: str
    fps: float
    description: str
    matching_mode: Optional[str] = None
    default_start_frame: int = 0
    default_end_frame: Optional[int] = None

    def to_registry_yaml(self) -> Dict[str, object]:
        data: Dict[str, object] = {
            "library_entry": self.library_entry,
            "default_start_frame": self.default_start_frame,
            "default_end_frame": self.default_end_frame,
            "fps": self.fps,
            "description": self.description,
        }
        if self.matching_mode:
            data["matching_mode"] = self.matching_mode
        return data


@dataclass(frozen=True)
class PlannedSkillStep:
    skill: str
    intent: str
    duration: Optional[float] = None


@dataclass(frozen=True)
class StructuredTaskPlan:
    task_id: str
    original_task: str
    normalized_task: str
    sequence: List[PlannedSkillStep]
    skill_specs: Dict[str, PlannedSkillSpec]
    sources_required: List[str]
    limitations: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class TaskPlanBundle:
    structured_plan_yaml: Path
    sequence_yaml: Path
    skills_yaml: Path
    transitions_yaml: Path
    harness_yaml: Path
    command: List[str]

    @property
    def command_text(self) -> str:
        return subprocess.list2cmdline([str(part) for part in self.command])


def write_task_plan_bundle(
    plan: StructuredTaskPlan,
    output_dir: Path,
    repo_root: Optional[Path] = None,
    python_executable: Optional[str] = None,
    base_config: Optional[Path] = None,
    planner_name: str = "real_llm",
    planner_kind: str = "real_llm",
    external_llm_api: bool = True,
) -> TaskPlanBundle:
    repo = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    structured_plan_yaml = output / "structured_plan.yaml"
    sequence_yaml = output / "sequence.yaml"
    skills_yaml = output / "skills.yaml"
    transitions_yaml = output / "transitions.yaml"
    harness_yaml = output / "harness.yaml"

    command = _runtime_command(
        repo=repo,
        python_executable=python_executable or sys.executable,
        config_path=harness_yaml,
        sequence_path=sequence_yaml,
        skills_path=skills_yaml,
        transitions_path=transitions_yaml,
    )

    _write_yaml(
        structured_plan_yaml,
        _structured_plan_yaml(
            plan,
            command,
            planner_name=planner_name,
            planner_kind=planner_kind,
            external_llm_api=external_llm_api,
        ),
    )
    _write_yaml(sequence_yaml, _sequence_yaml(plan))
    _write_yaml(skills_yaml, _skills_yaml(plan))
    _write_yaml(transitions_yaml, _transitions_yaml(plan))
    _write_yaml(
        harness_yaml,
        _harness_yaml(
            repo=repo,
            output_dir=output,
            sequence_path=sequence_yaml,
            base_config=base_config or repo / "configs" / "harness.yaml",
        ),
    )
    return TaskPlanBundle(
        structured_plan_yaml=structured_plan_yaml,
        sequence_yaml=sequence_yaml,
        skills_yaml=skills_yaml,
        transitions_yaml=transitions_yaml,
        harness_yaml=harness_yaml,
        command=command,
    )


def _write_yaml(path: Path, data: Dict[str, object]) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _structured_plan_yaml(
    plan: StructuredTaskPlan,
    command: List[str],
    planner_name: str,
    planner_kind: str,
    external_llm_api: bool,
) -> Dict[str, object]:
    return {
        "schema_version": 1,
        "planner": {
            "name": planner_name,
            "kind": planner_kind,
            "external_llm_api": external_llm_api,
        },
        "task": {
            "task_id": plan.task_id,
            "input": plan.original_task,
            "normalized": plan.normalized_task,
        },
        "skill_spec_schema": {
            "required_fields": [
                "skill",
                "library_entry",
                "source_type",
                "role",
                "fps",
                "description",
            ]
        },
        "sources_required": plan.sources_required,
        "sequence": [
            {
                "order": index,
                "skill": step.skill,
                "intent": step.intent,
                "library_entry": plan.skill_specs[step.skill].library_entry,
                "source_type": plan.skill_specs[step.skill].source_type,
                "role": plan.skill_specs[step.skill].role,
                **({"duration": step.duration} if step.duration is not None else {}),
            }
            for index, step in enumerate(plan.sequence, start=1)
        ],
        "limitations": {
            "runtime_output": "skill_level_sequence_not_qpos",
            "items": plan.limitations,
        },
        "run_command": subprocess.list2cmdline([str(part) for part in command]),
    }


def _sequence_yaml(plan: StructuredTaskPlan) -> Dict[str, object]:
    sequence = []
    for step in plan.sequence:
        item: Dict[str, object] = {"skill": step.skill}
        if step.duration is not None:
            item["duration"] = step.duration
        sequence.append(item)
    return {"task_id": plan.task_id, "sequence": sequence}


def _skills_yaml(plan: StructuredTaskPlan) -> Dict[str, object]:
    return {
        "skills": {
            name: spec.to_registry_yaml()
            for name, spec in plan.skill_specs.items()
        }
    }


def _transitions_yaml(plan: StructuredTaskPlan) -> Dict[str, object]:
    transitions = [
        _transition_yaml(previous.skill, current.skill)
        for previous, current in zip(plan.sequence, plan.sequence[1:])
    ]
    return {"task_id": plan.task_id, "transitions": transitions}


def _transition_yaml(from_skill: str, to_skill: str) -> Dict[str, object]:
    if from_skill == "walk_forward" and to_skill in {"rl_stabilize_stand", "stand_ready"}:
        return {
            "from_skill": from_skill,
            "to_skill": to_skill,
            "mode": "bridge",
            "bridge_skill": "stable_stand_bridge",
            "pre_bridge_interp_frames": 20,
            "post_bridge_interp_frames": 24,
            "reason": f"{from_skill}_to_{to_skill}_uses_stable_stand_bridge",
        }
    return {
        "from_skill": from_skill,
        "to_skill": to_skill,
        "mode": "interpolation",
        "num_frames": 24,
        "interpolation_mode": "hermite",
        "hermite_tension": 1.0,
        "reason": f"{from_skill}_to_{to_skill}_short_hermite_transition",
    }


def _harness_yaml(
    repo: Path,
    output_dir: Path,
    sequence_path: Path,
    base_config: Path,
) -> Dict[str, object]:
    with open(base_config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config.setdefault("runtime", {})
    config["runtime"]["output_root"] = str((output_dir / "runtime").resolve())
    config.setdefault("sequence", {})
    config["sequence"]["default_task"] = _display_path(sequence_path, repo)
    config.setdefault("skillmotion", {})
    config["skillmotion"]["enabled"] = True
    config["skillmotion"].setdefault("library_root", "skillmotion_library")
    return config


def _runtime_command(
    repo: Path,
    python_executable: str,
    config_path: Path,
    sequence_path: Path,
    skills_path: Path,
    transitions_path: Path,
) -> List[str]:
    return [
        python_executable,
        "scripts/run_harness_sequence.py",
        "--config",
        _display_path(config_path, repo),
        "--sequence",
        _display_path(sequence_path, repo),
        "--skills",
        _display_path(skills_path, repo),
        "--transitions",
        _display_path(transitions_path, repo),
        "--motion-source",
        "skillmotion",
    ]


def _display_path(path: Path, repo: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(repo).as_posix()
    except ValueError:
        return str(resolved)
