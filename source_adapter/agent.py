"""Single Source Adapt Agent entry point."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from source_adapter.onboarding.onboarding_agent import OnboardingAgent
from source_adapter.onboarding.diffusion_onboarding import run_diffusion_source_onboarding
from source_adapter.rl.rl_policy_rollout import RLRolloutSourceConfig


class SourceAdapterAgent:
    def __init__(self, *, repo_root: str | Path, **qpos_options: Any) -> None:
        self.repo_root = Path(repo_root)
        self.qpos = OnboardingAgent(repo_root=self.repo_root, **qpos_options)

    def adapt(
        self,
        source_type: str,
        *,
        path: str | Path | None = None,
        source_config: str | Path | None = None,
        execute: bool = False,
        sample_output: str | Path | None = None,
    ) -> Any:
        kind = str(source_type or "").strip().lower()
        if kind == "qpos":
            if path is None:
                raise ValueError("qpos adaptation requires path")
            return self.qpos.onboard(path, execute=execute)
        if kind == "diffusion":
            if source_config is None:
                raise ValueError("diffusion adaptation requires source_config")
            return run_diffusion_source_onboarding(
                source_config,
                sample_output_path=sample_output,
                run_tracker_audit=execute,
            )
        if kind == "rl":
            if source_config is None:
                raise ValueError("rl adaptation requires source_config")
            return RLRolloutSourceConfig.from_yaml(str(source_config))
        raise ValueError(f"unsupported source_type: {source_type}; expected qpos, rl, or diffusion")
