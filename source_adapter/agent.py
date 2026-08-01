"""Single Source Adapt Agent entry point."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from typing import Any

from source_adapter.onboarding.onboarding_agent import OnboardingAgent
from source_adapter.onboarding.onboarding_agent import OnboardingResult
from source_adapter.onboarding.asset_inspector import inspect_asset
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
        force: bool = False,
        preserve_source: bool = True,
        start_after: str | Path | None = None,
    ) -> Any:
        kind = str(source_type or "").strip().lower()
        if kind == "auto":
            if path is None:
                raise ValueError("auto adaptation requires path")
            resource = Path(path)
            if resource.is_dir() and (resource / "metadata.yaml").is_file():
                return self.qpos.reprocess_skill(resource, execute=execute)
            if resource.is_dir():
                return self.adapt_tree(
                    resource,
                    execute=execute,
                    force=force,
                    start_after=start_after,
                )
            inspection = inspect_asset(resource, motions_root=self.repo_root)
            return self.qpos.onboard(
                resource,
                execute=execute,
                force=force,
                preserve_source=preserve_source,
            )
        if kind == "skill":
            if path is None:
                raise ValueError("skill reprocessing requires an asset directory")
            return self.qpos.reprocess_skill(path, execute=execute)
        if kind == "history":
            if path is None:
                raise ValueError("history reprocessing requires a checkpoint directory")
            return self.reprocess_history(path, execute=execute)
        if kind == "rejected_history":
            if path is None:
                raise ValueError("rejected_history requires a checkpoint directory")
            return self.reprocess_rejected_history(path, execute=execute)
        if kind == "qpos":
            if path is None:
                raise ValueError("qpos adaptation requires path")
            return self.qpos.onboard(
                path,
                execute=execute,
                force=force,
                preserve_source=preserve_source,
            )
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
        raise ValueError(
            f"unsupported source_type: {source_type}; expected auto, skill, qpos, rl, or diffusion"
        )

    def adapt_tree(
        self,
        root: str | Path,
        *,
        execute: bool = False,
        force: bool = False,
        start_after: str | Path | None = None,
    ) -> list[Any]:
        """Submit every motion resource under a directory through this agent."""
        root = Path(root)
        skill_dirs = sorted(
            metadata.parent for metadata in root.rglob("metadata.yaml")
        )
        if skill_dirs:
            return [
                self.adapt("skill", path=resource, execute=execute)
                for resource in skill_dirs
            ]
        resources = self._discover_resources(root)
        if start_after is not None:
            completed = Path(start_after).resolve()
            try:
                index = next(
                    index
                    for index, resource in enumerate(resources)
                    if resource.resolve() == completed
                )
                resources = resources[index + 1 :]
            except StopIteration as exc:
                raise ValueError(f"start_after is not under source tree: {completed}") from exc
        workers = self.qpos.conversion_workers
        if execute and workers > 1 and "amass" in {part.lower() for part in root.parts}:
            return self._adapt_amass_tree_parallel(resources, force=force, workers=workers)
        return [
            self.adapt(
                "auto",
                path=resource,
                execute=execute,
                force=force,
                preserve_source=True,
            )
            for resource in resources
        ]

    def _adapt_amass_tree_parallel(
        self,
        resources: list[Path],
        *,
        force: bool,
        workers: int,
    ) -> list[Any]:
        """Overlap GMR conversion; serialize Tracker admission and registration."""
        results = []
        iterator = iter(resources)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            pending = []
            for resource in iterator:
                pending.append(
                    executor.submit(
                        self.qpos.prepare_onboarding,
                        resource,
                        execute=True,
                        force=force,
                        preserve_source=True,
                    )
                )
                if len(pending) == workers:
                    break
            while pending:
                prepared = pending.pop(0).result()
                try:
                    resource = next(iterator)
                except StopIteration:
                    pass
                else:
                    pending.append(
                        executor.submit(
                            self.qpos.prepare_onboarding,
                            resource,
                            execute=True,
                            force=force,
                            preserve_source=True,
                        )
                    )
                results.append(self.qpos.finalize_onboarding(prepared))
        return results

    @staticmethod
    def _discover_resources(root: Path) -> list[Path]:
        resources = sorted(
            path
            for path in root.rglob("*")
            if path.is_file()
            and (
                path.suffix.lower() in {".pkl", ".csv", ".npy", ".npz", ".pt", ".pth", ".onnx", ".zip"}
                or path.name.lower().endswith(".tar.bz2")
            )
        )
        if "amass" in {part.lower() for part in root.parts}:
            resources = [
                path
                for path in resources
                if path.suffix.lower() != ".npz"
                or path.name.lower().endswith("_stageii.npz")
            ]
        return resources

    def reprocess_history(
        self,
        checkpoint_root: str | Path,
        *,
        execute: bool = True,
    ) -> list[Any]:
        """Retry source files that never produced a candidate in prior runs."""
        failed_sources: list[Path] = []
        for checkpoint in sorted(Path(checkpoint_root).glob("iteration_*/checkpoint.json")):
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            for row in payload.get("results") or []:
                if str(row.get("status") or "") not in {"failed", "error", "conversion_failed"}:
                    continue
                source = Path(str(row.get("source_path") or ""))
                if source.is_file() and source not in failed_sources:
                    failed_sources.append(source)
        return [
            self.adapt(
                "auto",
                path=source,
                execute=execute,
                force=True,
                preserve_source=True,
            )
            for source in failed_sources
        ]

    def reprocess_rejected_history(
        self,
        checkpoint_root: str | Path,
        *,
        execute: bool = True,
    ) -> list[Any]:
        """Resolve every historical rejected asset and resubmit that exact Skill."""
        checkpoint_root = Path(checkpoint_root)
        candidates: dict[str, Path] = {}
        for checkpoint in sorted(checkpoint_root.glob("iteration_*/checkpoint.json")):
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            for row in payload.get("results") or []:
                if str(row.get("status") or "") != "rejected":
                    continue
                onboarding = row.get("onboarding_result") or {}
                pending = onboarding.get("candidate_path") or row.get("candidate_path")
                if not pending:
                    continue
                asset_id = Path(str(pending)).name
                choices = (
                    self.repo_root / "assets/actions/candidates/generated/rejected" / asset_id,
                    checkpoint.parent / "rejected" / asset_id,
                )
                candidate = next(
                    (choice for choice in choices if (choice / "metadata.yaml").is_file()),
                    None,
                )
                if candidate is not None:
                    candidates.setdefault(asset_id, candidate)
        # Include pre-expansion rejected assets, but never recursively retry a
        # repair candidate produced by this corrective run.
        central = self.repo_root / "assets/actions/candidates/generated/rejected"
        from source_adapter.skill import load_skill

        for candidate in central.iterdir() if central.is_dir() else ():
            if "__rerun_" in candidate.name or not (candidate / "metadata.yaml").is_file():
                continue
            try:
                motion = load_skill(str(candidate.parent), candidate.name)
            except ValueError:
                continue
            if "trajectory_repair" not in motion.source.metadata:
                candidates.setdefault(candidate.name, candidate)
        return [
            self.adapt("skill", path=candidate, execute=execute)
            for candidate in candidates.values()
        ]

    @staticmethod
    def _blocked_amass(inspection) -> OnboardingResult:
        return OnboardingResult(
            asset=inspection.path,
            status="blocked",
            source_type=inspection.source_type,
            skill_type=inspection.skill_type_guess,
            action_category=inspection.action_category_guess,
            canonical_name=inspection.name,
            failure_reason=inspection.notes,
            stages=[
                {
                    "stage": "identify",
                    "representation": "amass_smpl_or_smplx_parameters",
                    "status": "identified",
                },
                {
                    "stage": "retarget",
                    "status": "blocked",
                    "reason": inspection.notes,
                },
            ],
            inspection=inspection.to_dict(),
        )
