from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Dict, Iterable, Optional

import numpy as np

from execution_runtime.canonical import CanonicalReference, CanonicalRobotState
from execution_runtime.tracker.adapter import (
    GMTTrackerAdapter,
    TrackerAdapter,
    TrackerSpec,
    load_tracker_spec,
)
from execution_runtime.tracker.external import ExternalTrackerAdapter
from execution_runtime.tracker.gmt_runner import RunnerTrackResult


def tracker_attempt_admitted(attempt: dict, *, require_quality: bool = True) -> bool:
    completed = bool(
        attempt["completed"] and not attempt["fell"] and not attempt["early_terminated"]
    )
    return bool(
        completed
        and (
            not require_quality
            or (
                float(attempt["foot_slip_mean_mps"] or 0.0) <= 0.20
                and float(attempt["joint_limit_violation_frame_ratio"] or 0.0) <= 0.001
            )
        )
    )


class CompatibilityMatrix:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def _load(self) -> dict:
        if not self.path.exists():
            return {"schema_version": 1, "skills": {}}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema_version") != 1:
            raise ValueError(f"{self.path}: unsupported compatibility matrix")
        raw.setdefault("skills", {})
        return raw

    def records(self, asset_id: str, fingerprint: str) -> Dict[str, dict]:
        skill = self._load()["skills"].get(asset_id) or {}
        if skill.get("skill_fingerprint") != fingerprint:
            return {}
        return dict(skill.get("trackers") or {})

    def update(
        self,
        *,
        asset_id: str,
        action_id: str,
        fingerprint: str,
        profile: TrackerSpec,
        report: dict,
    ) -> None:
        if not asset_id:
            return
        with self._lock:
            data = self._load()
            skills = data.setdefault("skills", {})
            skill = skills.setdefault(asset_id, {})
            if skill.get("skill_fingerprint") != fingerprint:
                skill.clear()
            skill.update(
                {
                    "action_id": action_id,
                    "skill_fingerprint": fingerprint,
                    "trackers": skill.get("trackers") or {},
                }
            )
            records = skill["trackers"]
            previous = records.get(profile.name) or {}
            if previous.get("checkpoint_sha256") != profile.checkpoint_sha256:
                previous = {}
            runs = int(previous.get("runs", 0)) + 1
            completed = int(previous.get("completed_runs", 0)) + int(bool(report.get("completed")))
            falls = int(previous.get("falls", 0)) + int(bool(report.get("fell")))
            errors = list(previous.get("tracking_errors") or [])
            slips = list(previous.get("foot_slip_mps") or [])
            if report.get("tracking_error_mean") is not None:
                errors.append(float(report["tracking_error_mean"]))
            if report.get("foot_slip_mean_mps") is not None:
                slips.append(float(report["foot_slip_mean_mps"]))
            admitted = bool(report.get("admitted", report.get("completed")))
            records[profile.name] = {
                "checkpoint_sha256": profile.checkpoint_sha256,
                "status": "passed" if admitted else "failed",
                "reason": report.get("failure_reason"),
                "runs": runs,
                "completed_runs": completed,
                "completion_rate": completed / runs,
                "falls": falls,
                "fall_rate": falls / runs,
                "tracking_errors": errors[-20:],
                "tracking_error_mean": float(np.mean(errors)) if errors else None,
                "foot_slip_mps": slips[-20:],
                "foot_slip_mean_mps": float(np.mean(slips)) if slips else None,
                "joint_limit_violation_frame_ratio": report.get(
                    "joint_limit_violation_frame_ratio"
                ),
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # ponytail: one process-level lock plus atomic replace is enough; use an
            # inter-process lock only if several harnesses write this file concurrently.
            fd, temporary = tempfile.mkstemp(
                prefix=self.path.name + ".", suffix=".tmp", dir=str(self.path.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(data, handle, indent=2)
                os.replace(temporary, self.path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)


class TrackerRegistry:
    def __init__(self, profiles: Iterable[TrackerSpec]) -> None:
        profile_list = list(profiles)
        self.profiles = {profile.name: profile for profile in profile_list}
        if len(self.profiles) != len(profile_list):
            raise ValueError("tracker profile names must be unique")
        defaults = [p.name for p in self.profiles.values() if p.adapter_type == "gmt"]
        if len(defaults) != 1:
            raise ValueError("exactly one GMT tracker profile is required")
        self.default_tracker_id = defaults[0]

    @classmethod
    def from_directory(cls, path: str | Path = "configs/trackers") -> "TrackerRegistry":
        root = Path(path)
        profiles = [load_tracker_spec(str(item)) for item in sorted(root.glob("*.yaml"))]
        if not profiles:
            raise ValueError(f"{root}: no tracker profiles found")
        return cls(profiles)

    def get(self, tracker_id: str) -> TrackerSpec:
        try:
            return self.profiles[tracker_id]
        except KeyError as exc:
            raise KeyError(f"unknown tracker: {tracker_id}") from exc

    def eligible(self, category: str, *, include_disabled: bool = False) -> list[TrackerSpec]:
        category = str(category or "unknown").lower()
        return [
            profile
            for profile in self.profiles.values()
            if (include_disabled or (profile.enabled and profile.status == "supported"))
            and (
                not profile.supported_action_categories
                or "all" in profile.supported_action_categories
                or category in profile.supported_action_categories
            )
        ]

    def rank(self, category: str, records: Dict[str, dict]) -> list[TrackerSpec]:
        eligible = self.eligible(category)
        if not eligible:
            return []
        if not records:
            return sorted(
                eligible,
                key=lambda profile: (
                    profile.name != self.default_tracker_id,
                    -profile.priority,
                    profile.name,
                ),
            )

        def key(profile: TrackerSpec):
            record = records.get(profile.name)
            stale = bool(
                record
                and record.get("checkpoint_sha256") != profile.checkpoint_sha256
            )
            if stale:
                record = None
            status = None if not record else record.get("status")
            status_rank = 0 if status == "passed" else 2 if status == "failed" else 1
            return (
                status_rank,
                -float((record or {}).get("completion_rate", 0.0)),
                float((record or {}).get("fall_rate", 1.0)),
                float((record or {}).get("tracking_error_mean") or float("inf")),
                float((record or {}).get("foot_slip_mean_mps") or float("inf")),
                -profile.priority,
                profile.name,
            )

        return sorted(eligible, key=key)


class TrackerFactory:
    def __init__(self, registry: TrackerRegistry, *, repo_root: str | Path, gmt_runner) -> None:
        self.registry = registry
        self.repo_root = Path(repo_root)
        self.gmt_runner = gmt_runner
        self._adapters: Dict[str, TrackerAdapter] = {}

    def create(self, tracker_id: str) -> TrackerAdapter:
        if tracker_id in self._adapters:
            return self._adapters[tracker_id]
        profile = self.registry.get(tracker_id)
        adapter: TrackerAdapter
        if profile.adapter_type == "gmt":
            adapter = GMTTrackerAdapter(self.gmt_runner, profile)
        elif profile.adapter_type in {"opentrack", "twist2", "sonic", "holomotion", "hact"}:
            adapter = ExternalTrackerAdapter(profile, self.repo_root)
        else:
            raise ValueError(f"{tracker_id}: unsupported adapter_type {profile.adapter_type}")
        self._adapters[tracker_id] = adapter
        return adapter

    def close(self) -> None:
        for adapter in self._adapters.values():
            close = getattr(adapter, "close", None)
            if callable(close):
                close()

    def release(self, tracker_id: str) -> None:
        adapter = self._adapters.pop(tracker_id, None)
        close = getattr(adapter, "close", None)
        if callable(close):
            close()


def reference_fingerprint(reference: CanonicalReference) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(reference.root_pos, dtype=np.float32).tobytes())
    digest.update(np.ascontiguousarray(reference.root_rot, dtype=np.float32).tobytes())
    digest.update(np.ascontiguousarray(reference.dof_pos, dtype=np.float32).tobytes())
    digest.update(str(float(reference.fps)).encode("ascii"))
    return digest.hexdigest()


class TrackerRouter(TrackerAdapter):
    def __init__(
        self,
        registry: TrackerRegistry,
        factory: TrackerFactory,
        matrix: CompatibilityMatrix,
    ) -> None:
        self.registry = registry
        self.factory = factory
        self.matrix = matrix
        self.active_tracker_id = registry.default_tracker_id
        self._initializations: Dict[str, dict] = {}
        self.require_quality_admission = True

    @property
    def active(self) -> TrackerAdapter:
        return self.factory.create(self.active_tracker_id)

    def initialize(self):
        report = self.active.initialize()
        self._initializations[self.active_tracker_id] = report
        return report

    def reset(self, state: CanonicalRobotState) -> None:
        self.active.reset(state)

    def get_state(self) -> CanonicalRobotState:
        return self.active.get_state()

    def track(self, reference: CanonicalReference, **kwargs: Any):
        context = dict(kwargs.pop("tracker_context", {}) or {})
        asset_id = str(context.get("asset_id") or "")
        action_id = str(context.get("action_id") or context.get("skill_name") or "")
        category = str(context.get("category") or "unknown").lower()
        if not asset_id:
            return self.active.track(reference, **kwargs)

        fingerprint = reference_fingerprint(reference)
        records = self.matrix.records(asset_id, fingerprint)
        candidates = self.registry.rank(category, records)
        preferred = str(context.get("preferred_tracker") or "")
        if preferred:
            candidates.sort(key=lambda profile: profile.name != preferred)
        if not candidates:
            return RunnerTrackResult(
                success=False,
                num_frames=0,
                failed_reason=f"no_eligible_tracker:{category}",
                diagnostics={"tracker_report": {"attempts": [], "category": category}},
            )

        initial_state = self.get_state()
        attempts = []
        last_result = None
        for profile in candidates:
            adapter = self.factory.create(profile.name)
            try:
                initialization = self._initializations.get(profile.name)
                if initialization is None:
                    initialization = adapter.initialize()
                    self._initializations[profile.name] = initialization
                adapter.reset(initial_state)
                result = adapter.track(reference, **kwargs)
                metrics = result.metrics
                tracker_report = dict((result.diagnostics or {}).get("tracker_report") or {})
                attempt = {
                    "tracker_id": profile.name,
                    "checkpoint": profile.checkpoint,
                    "checkpoint_sha256": profile.checkpoint_sha256,
                    "initialized": True,
                    "actual_dimensions": initialization.get("actual_dimensions"),
                    "completed": bool(result.success),
                    "fell": bool(tracker_report.get("fell"))
                    or "fall" in str(result.failed_reason or "").lower(),
                    "early_terminated": bool(tracker_report.get("early_terminated")),
                    "tracking_error_mean": getattr(metrics, "maje", None),
                    "foot_slip_mean_mps": getattr(metrics, "foot_sliding_mean_mps", None),
                    "joint_limit_violation_frames": int(
                        tracker_report.get("joint_limit_violation_frames", 0)
                    ),
                    "joint_limit_violation_frame_ratio": getattr(
                        metrics, "joint_limit_violation_frame_ratio", None
                    ),
                    "failure_reason": result.failed_reason,
                    "real_playback": bool(initialization.get("contract_verified")),
                }
                attempt["quality_admitted"] = tracker_attempt_admitted(attempt)
                attempt["admitted"] = tracker_attempt_admitted(
                    attempt,
                    require_quality=self.require_quality_admission,
                )
                attempts.append(attempt)
                matrix_update_error = None
                if attempt["real_playback"]:
                    try:
                        self.matrix.update(
                            asset_id=asset_id,
                            action_id=action_id,
                            fingerprint=fingerprint,
                            profile=profile,
                            report=attempt,
                        )
                    except OSError as exc:
                        # ponytail: compatibility telemetry is best-effort; raw
                        # execution evidence remains authoritative.
                        matrix_update_error = f"{type(exc).__name__}: {exc}"
                last_result = result
                self.active_tracker_id = profile.name
                if attempt["admitted"]:
                    diagnostics = dict(result.diagnostics or {})
                    diagnostics["tracker_report"] = {
                        **tracker_report,
                        "selected_tracker_id": profile.name,
                        "selected_checkpoint": profile.checkpoint,
                        "attempts": attempts,
                        "category": category,
                        "matrix_update_error": matrix_update_error,
                    }
                    result.diagnostics = diagnostics
                    return result
            except Exception as exc:
                attempt = {
                    "tracker_id": profile.name,
                    "checkpoint": profile.checkpoint,
                    "checkpoint_sha256": profile.checkpoint_sha256,
                    "initialized": False,
                    "completed": False,
                    "fell": False,
                    "early_terminated": False,
                    "tracking_error_mean": None,
                    "foot_slip_mean_mps": None,
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "real_playback": False,
                }
                attempts.append(attempt)
                # A crashed isolated worker must not poison every later Skill.
                self.factory.release(profile.name)
                self._initializations.pop(profile.name, None)

        if last_result is None:
            last_result = RunnerTrackResult(
                success=False,
                num_frames=0,
                failed_reason="all_trackers_failed_initialization",
            )
        last_result.success = False
        last_result.failed_reason = last_result.failed_reason or "all_trackers_failed"
        diagnostics = dict(last_result.diagnostics or {})
        diagnostics["tracker_report"] = {
            "selected_tracker_id": None,
            "attempts": attempts,
            "category": category,
            "failure_reason": "all_trackers_failed",
        }
        last_result.diagnostics = diagnostics
        return last_result

    def reset_to_reference_frame(self, reference_frames) -> None:
        reset = getattr(self.active, "reset_to_reference_frame", None)
        if callable(reset):
            reset(reference_frames)
            return
        root_xyzw = np.asarray(reference_frames.root_rot[0], dtype=np.float32)
        self.active.reset(
            CanonicalRobotState(
                root_pos=np.asarray(reference_frames.root_pos[0], dtype=np.float32),
                root_quat=root_xyzw[[3, 0, 1, 2]],
                dof_pos=np.asarray(reference_frames.dof_pos[0], dtype=np.float32),
                root_lin_vel=np.zeros(3, dtype=np.float32),
                root_ang_vel=np.zeros(3, dtype=np.float32),
                dof_vel=np.zeros(23, dtype=np.float32),
            )
        )

    def apply_perturbation(self, spec: dict) -> dict:
        apply = getattr(self.active, "apply_perturbation", None)
        if not callable(apply):
            raise RuntimeError(f"{self.active_tracker_id} does not support perturbations")
        return apply(spec)

    def get_runtime_diagnostics(self) -> dict:
        getter = getattr(self.active, "get_runtime_diagnostics", None)
        return getter() if callable(getter) else {}

    def close(self) -> None:
        self.factory.close()
