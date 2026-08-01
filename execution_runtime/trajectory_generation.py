from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, Optional

import yaml

from source_adapter.rl.rl_policy_rollout import RLRolloutSourceConfig


@dataclass(frozen=True)
class PreparedSkillSource:
    library_entry: str
    library_root: str
    source_type: str
    source_config: Optional[str]
    generation: Dict[str, Any]


class TrajectoryGenerationError(RuntimeError):
    pass


def _as_repo_path(repo_root: Path, raw: Optional[str]) -> Optional[Path]:
    if not raw:
        return None
    path = Path(str(raw))
    return path if path.is_absolute() else (repo_root / path)


def _output_entry_name(config: RLRolloutSourceConfig) -> str:
    return (
        f"{config.skill_name}_placeholder"
        if str(config.mode).strip().lower() == "placeholder"
        else config.skill_name
    )


def _check_required_paths(repo_root: Path, config: RLRolloutSourceConfig) -> list[str]:
    missing: list[str] = []
    for label, raw in [
        ("policy.path", config.policy_path),
        ("rollout.model_path", config.model_path),
    ]:
        path = _as_repo_path(repo_root, raw)
        if path is None or not path.exists():
            missing.append(f"{label}={raw}")
    return missing


def _format_command(command: list[Any], context: Dict[str, str]) -> list[str]:
    formatted: list[str] = []
    unresolved: list[str] = []
    for raw in command:
        value = str(raw).format(**context)
        formatted.append(value)
        if "${" in value or "%HUMASKILL_" in value:
            unresolved.append(value)
    if unresolved:
        raise TrajectoryGenerationError(
            "unresolved environment placeholders in rollout command: "
            + ", ".join(unresolved)
        )
    return formatted


def _run_subprocess(command: list[str], *, cwd: Path, env: Optional[Dict[str, str]] = None) -> str:
    result = subprocess.run(
        command,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode != 0:
        raise TrajectoryGenerationError(result.stdout.strip() or "trajectory generation failed")
    return result.stdout.strip()


def prepare_skill_source(
    *,
    repo_root: Path,
    skill_name: str,
    source_type: str,
    source_config: Optional[str],
    library_entry: str,
    library_root: str,
    runtime_output_root: Optional[Path],
    generation_label: str,
) -> PreparedSkillSource:
    if str(source_type or "skill") != "rl":
        return PreparedSkillSource(
            library_entry=library_entry,
            library_root=library_root,
            source_type=str(source_type or "skill"),
            source_config=source_config,
            generation={
                "strategy": "identity",
                "generated": False,
            },
        )

    if not source_config:
        raise TrajectoryGenerationError(
            f"{skill_name}: rl skill is missing source_config"
        )

    config_path = _as_repo_path(repo_root, source_config)
    if config_path is None or not config_path.exists():
        raise TrajectoryGenerationError(
            f"{skill_name}: rl source config does not exist: {source_config}"
        )
    config = RLRolloutSourceConfig.from_yaml(str(config_path))
    entry_name = _output_entry_name(config)
    if runtime_output_root is None:
        runtime_output_root = Path(
            tempfile.mkdtemp(prefix=f"humaskill_{skill_name}_", dir=None)
        )
    runtime_root = runtime_output_root / generation_label
    runtime_root.mkdir(parents=True, exist_ok=True)

    if config.method == "gmt_reference_tracking":
        missing = _check_required_paths(repo_root, config)
        if missing:
            raise TrajectoryGenerationError(
                f"{skill_name}: missing RL rollout assets: {', '.join(missing)}"
            )
        output = _run_subprocess(
            [
                sys.executable,
                str(repo_root / "scripts" / "rollout_rl_policy_to_skill.py"),
                "--config",
                str(config_path),
                "--output",
                str(runtime_root),
            ],
            cwd=repo_root,
        )
    elif config.method == "external_command":
        rollout = dict(config.raw.get("rollout") or {})
        command_raw = rollout.get("command")
        if not isinstance(command_raw, list) or not command_raw:
            raise TrajectoryGenerationError(
                f"{skill_name}: rollout.command must be a non-empty list for method=external_command"
            )
        context = {
            "entry_name": entry_name,
            "output_root": str(runtime_root),
            "repo_root": str(repo_root),
            "skill_name": skill_name,
            "source_config": str(config_path),
        }
        command = _format_command(command_raw, context)
        env = os.environ.copy()
        for key, value in dict(rollout.get("environment") or {}).items():
            env[str(key)] = str(value).format(**context)
        output = _run_subprocess(command, cwd=repo_root, env=env)
    else:
        raise TrajectoryGenerationError(
            f"{skill_name}: unsupported rollout method {config.method}"
        )

    generated = sorted(path.parent for path in runtime_root.glob("*/metadata.yaml"))
    matching = []
    for entry in generated:
        metadata = yaml.safe_load((entry / "metadata.yaml").read_text(encoding="utf-8")) or {}
        identity = dict(metadata.get("identity") or {})
        if str(identity.get("action_id") or identity.get("name") or "") == skill_name:
            matching.append(entry)
    if not matching:
        raise TrajectoryGenerationError(
            f"{skill_name}: rollout exported no matching Skill under {runtime_root}"
        )
    # ponytail: newest matching metadata is enough for a process-local runtime
    # directory; switch to an explicit output manifest if concurrent writers are added.
    entry_dir = max(matching, key=lambda path: (path / "metadata.yaml").stat().st_mtime_ns)
    metadata = yaml.safe_load((entry_dir / "metadata.yaml").read_text(encoding="utf-8")) or {}
    identity = dict(metadata.get("identity") or {})
    asset_id = str(identity.get("asset_id") or entry_dir.name)
    action_id = str(identity.get("action_id") or skill_name)
    if asset_id != entry_dir.name:
        raise TrajectoryGenerationError(
            f"{skill_name}: generated asset_id {asset_id} does not match directory {entry_dir.name}"
        )

    return PreparedSkillSource(
        library_entry=asset_id,
        library_root=str(runtime_root),
        source_type="rl",
        source_config=str(config_path),
        generation={
            "strategy": "rl",
            "generated": True,
            "method": config.method,
            "mode": config.mode,
            "action_id": action_id,
            "asset_id": asset_id,
            "library_root": str(runtime_root),
            "source_config": str(config_path),
            "output": output,
        },
    )
