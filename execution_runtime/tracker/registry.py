from __future__ import annotations

import hashlib
import copy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, Iterable, Optional

import numpy as np

from execution_runtime.canonical import CanonicalReference, CanonicalRobotState
from execution_runtime.metrics import SegmentMetrics
from execution_runtime.tracker.adapter import (
    GMTTrackerAdapter,
    TrackerAdapter,
    TrackerSpec,
    load_tracker_spec,
)
from execution_runtime.tracker.external import ExternalTrackerAdapter
from execution_runtime.tracker.evidence_assignment import AssignmentEvidence, assign_instruction
from execution_runtime.tracker.gmt_runner import RunnerTrackResult

# Paper Sec. 3.2 / Eq. (2): one evidence-assigned tracker per instruction.
EVIDENCE_ASSIGNMENT_MODE = "evidence_lexicographic"
# Frozen group-0 validation evidence of the paper run (rebuilt by
# scripts/tools/reproduce_eq2_assignment.py); repo-relative.
DEFAULT_ASSIGNMENT_EVIDENCE = "experiments/tracker_assignment/assignment_evidence_v3_group0.json"


class AssignmentRejectedError(RuntimeError):
    """No tracker is eligible for every asset of the instruction (Eq. (2) empty set)."""

    def __init__(self, message: str, decision: Optional[dict] = None):
        super().__init__(message)
        self.decision = decision or {}


DEFAULT_ROUTING_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "mode": "asset_greedy",
    "execution_protocol": "reset_and_retry",
    "freeze_validation_db": False,
    "success_lcb_z": 1.645,
    "prior_strength": 5.0,
    "min_validation_trials": 3,
    "min_switch_gain": 0.05,
    "max_switches_per_sequence": 3,
    "preferred_tracker_bonus": 0.01,
    "unseen_asset_penalty": 0.35,
    "min_dwell_segments": 1,
    "utility_weights": {
        "success": 1.0,
        "completion": 0.25,
        "fall": 0.50,
        "tracking": 0.10,
        "slip": 0.10,
        "joint_limit": 0.10,
        "uncertainty": 0.25,
    },
    "metric_scales": {
        "tracking_error": 0.20,
        "foot_slip": 0.20,
        "joint_limit": 0.001,
    },
    "handoff_weights": {
        "switch": 0.05,
        "state": 0.20,
        "contact": 0.10,
        "pair_failure": 0.10,
        "high_dynamic": 0.15,
        "uncertainty": 0.05,
    },
}


DEFAULT_HANDOFF_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "prewarm_steps": 3,
    "warm_start_history_steps": 3,
    "same_tracker_warm_start": False,
    "same_tracker_warm_start_history_steps": 3,
    "max_delay_steps": 15,
    "ramp_steps": 3,
    "max_ramp_steps": 0,
    "max_target_delta_per_step": None,
    "ramp_schedule": "smoothstep",
    "safety_gate": {
        "min_root_height": 0.35,
        "max_root_tilt_rad": 0.60,
        "max_root_angular_velocity": 2.50,
        "max_action_disagreement": 0.60,
        "min_joint_limit_margin": 0.03,
    },
}


def _merge_config(defaults: dict, configured: Optional[dict]) -> dict:
    merged = dict(defaults)
    for key, value in dict(configured or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def wilson_lower_bound(success_count: int, trial_count: int, z: float = 1.645) -> float:
    """One-sided Wilson confidence lower bound with no external dependency."""
    n = max(0, int(trial_count))
    if n == 0:
        return 0.0
    successes = min(n, max(0, int(success_count)))
    p = successes / n
    z2 = float(z) ** 2
    denominator = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    radius = float(z) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (centre - radius) / denominator)


def _action_category(action_id: str) -> str:
    lowered = str(action_id or "").lower()
    if any(word in lowered for word in ("dance", "wave", "clap", "gesture", "arm", "sit", "pose")):
        return "expressive"
    if any(word in lowered for word in ("kick", "jump", "fall", "fight", "punch", "crouch", "squat", "throw", "catch", "cartwheel")):
        return "dynamic"
    if any(word in lowered for word in ("walk", "run", "jog", "turn", "step", "treadmill", "sprint")):
        return "locomotion"
    if any(word in lowered for word in ("recover", "recovery")):
        return "recovery"
    return "unknown"


def _finite_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _tracker_failure_class(exc: Exception) -> str:
    message = f"{type(exc).__name__}: {exc}".lower()
    resource_markers = (
        "filenotfounderror",
        "no module named",
        "not found",
        "cannot open shared object",
        "checkpoint",
        "runtime python",
    )
    return "resource" if any(marker in message for marker in resource_markers) else "runtime"


def tracker_attempt_admitted(attempt: dict, *, require_quality: bool = True) -> bool:
    """Slip/limit metrics are scoring-only; keep the keyword for archived callers."""
    return bool(
        attempt["completed"] and not attempt["fell"] and not attempt["early_terminated"]
    )


class CompatibilityMatrix:
    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.read_only = bool(read_only)
        self._frozen_snapshot: Optional[dict] = None
        self._cached_data: Optional[dict] = None
        self._cached_mtime_ns: Optional[int] = None
        self._prior_cache: Dict[str, Dict[str, Dict[str, dict]]] = {}

    def freeze(self) -> None:
        self._frozen_snapshot = self._load_uncached()
        self.read_only = True

    def _load_uncached(self) -> dict:
        if not self.path.exists():
            return {"schema_version": 1, "skills": {}}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema_version") != 1:
            raise ValueError(f"{self.path}: unsupported compatibility matrix")
        raw.setdefault("skills", {})
        return raw

    def _load(self) -> dict:
        if self._frozen_snapshot is not None:
            return self._frozen_snapshot
        mtime_ns = self.path.stat().st_mtime_ns if self.path.exists() else None
        if self._cached_data is None or self._cached_mtime_ns != mtime_ns:
            self._cached_data = self._load_uncached()
            self._cached_mtime_ns = mtime_ns
            self._prior_cache.clear()
        return self._cached_data

    def records(self, asset_id: str, fingerprint: str) -> Dict[str, dict]:
        skill = self._load()["skills"].get(asset_id) or {}
        if skill.get("skill_fingerprint") != fingerprint:
            return {}
        return dict(skill.get("trackers") or {})

    def priors(
        self, category: str, *, checkpoint_sha256s: Optional[dict] = None,
        active_asset_ids: Optional[set[str]] = None,
    ) -> Dict[str, Dict[str, dict]]:
        """Aggregate validation-only category and global tracker priors."""
        cache_key = json.dumps([
            str(category or "unknown").lower(), checkpoint_sha256s,
            sorted(active_asset_ids) if active_asset_ids is not None else None,
        ], sort_keys=True)
        if cache_key in self._prior_cache:
            return self._prior_cache[cache_key]
        accumulators: Dict[str, Dict[str, dict]] = {"category": {}, "global": {}}

        def add(bucket: Dict[str, dict], tracker_id: str, record: dict) -> None:
            n = max(0, int(record.get("runs", 0) or 0))
            if n <= 0:
                return
            item = bucket.setdefault(
                tracker_id,
                {
                    "runs": 0,
                    "completed_runs": 0,
                    "admitted_runs": 0,
                    "falls": 0,
                    "tracking_sum": 0.0,
                    "tracking_n": 0,
                    "slip_sum": 0.0,
                    "slip_n": 0,
                    "joint_limit_sum": 0.0,
                    "joint_limit_n": 0,
                },
            )
            item["runs"] += n
            item["completed_runs"] += int(
                record.get("completed_runs", round(float(record.get("completion_rate", 0.0)) * n))
                or 0
            )
            item["admitted_runs"] += int(
                record.get(
                    "admitted_runs",
                    (
                        record.get("completed_runs", n)
                        if record.get("status") == "passed"
                        else 0
                    ),
                )
                or 0
            )
            item["falls"] += int(
                record.get("falls", round(float(record.get("fall_rate", 0.0)) * n))
                or 0
            )
            for field, total, count in (
                ("tracking_error_mean", "tracking_sum", "tracking_n"),
                ("foot_slip_mean_mps", "slip_sum", "slip_n"),
                (
                    "joint_limit_violation_frame_ratio",
                    "joint_limit_sum",
                    "joint_limit_n",
                ),
            ):
                value = _finite_float(record.get(field))
                if value is not None:
                    item[total] += value * n
                    item[count] += n

        wanted = str(category or "unknown").lower()
        for asset_id, skill in self._load()["skills"].items():
            if active_asset_ids is not None and asset_id not in active_asset_ids:
                continue
            skill_category = str(skill.get("category") or _action_category(skill.get("action_id", "")))
            for tracker_id, record in dict(skill.get("trackers") or {}).items():
                if checkpoint_sha256s is not None and str(
                    record.get("checkpoint_sha256") or ""
                ).lower() != checkpoint_sha256s.get(tracker_id):
                    continue
                add(accumulators["global"], tracker_id, record)
                if skill_category == wanted:
                    add(accumulators["category"], tracker_id, record)

        def finish(bucket: Dict[str, dict]) -> Dict[str, dict]:
            result: Dict[str, dict] = {}
            for tracker_id, item in bucket.items():
                n = int(item["runs"])
                result[tracker_id] = {
                    "runs": n,
                    "completed_runs": int(item["completed_runs"]),
                    "admitted_runs": int(item["admitted_runs"]),
                    "completion_rate": float(item["completed_runs"]) / n,
                    "falls": int(item["falls"]),
                    "fall_rate": float(item["falls"]) / n,
                    "tracking_error_mean": (
                        item["tracking_sum"] / item["tracking_n"]
                        if item["tracking_n"]
                        else None
                    ),
                    "foot_slip_mean_mps": (
                        item["slip_sum"] / item["slip_n"]
                        if item["slip_n"]
                        else None
                    ),
                    "joint_limit_violation_frame_ratio": (
                        item["joint_limit_sum"] / item["joint_limit_n"]
                        if item["joint_limit_n"]
                        else None
                    ),
                }
            return result

        result = {name: finish(bucket) for name, bucket in accumulators.items()}
        self._prior_cache[cache_key] = result
        return result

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
        if self.read_only:
            raise RuntimeError("compatibility matrix is frozen for one-shot evaluation")
        with self._lock:
            data = self._load()
            skills = data.setdefault("skills", {})
            skill = skills.setdefault(asset_id, {})
            if skill.get("skill_fingerprint") != fingerprint:
                skill.clear()
            skill.update(
                {
                    "action_id": action_id,
                    "category": _action_category(action_id),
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
            previous_admitted = previous.get("admitted_runs")
            if previous_admitted is None:
                previous_admitted = (
                    previous.get("completed_runs", 0)
                    if previous.get("status") == "passed"
                    else 0
                )
            admitted = bool(
                report.get(
                    "quality_admitted",
                    report.get("admitted", report.get("completed")),
                )
            )
            admitted_runs = int(previous_admitted or 0) + int(
                admitted
            )
            falls = int(previous.get("falls", 0)) + int(bool(report.get("fell")))
            errors = list(previous.get("tracking_errors") or [])
            slips = list(previous.get("foot_slip_mps") or [])
            if report.get("tracking_error_mean") is not None:
                errors.append(float(report["tracking_error_mean"]))
            if report.get("foot_slip_mean_mps") is not None:
                slips.append(float(report["foot_slip_mean_mps"]))
            records[profile.name] = {
                "checkpoint_sha256": profile.checkpoint_sha256,
                "status": "passed" if admitted else "failed",
                "reason": report.get("failure_reason"),
                "runs": runs,
                "completed_runs": completed,
                "admitted_runs": admitted_runs,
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
                self._cached_data = data
                self._cached_mtime_ns = self.path.stat().st_mtime_ns
                self._prior_cache.clear()
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)


class TrackerRegistry:
    def __init__(
        self, profiles: Iterable[TrackerSpec], *, default_tracker_id: Optional[str] = None
    ) -> None:
        profile_list = list(profiles)
        self.profiles = {profile.name: profile for profile in profile_list}
        if len(self.profiles) != len(profile_list):
            raise ValueError("tracker profile names must be unique")
        if default_tracker_id is None:
            supported = self.enabled_trackers()
            if not supported:
                raise ValueError("at least one enabled, supported tracker is required")
            default_tracker_id = next(
                (p.name for p in supported if p.adapter_type == "gmt"), supported[0].name
            )
        profile = self.get(default_tracker_id)
        if not profile.enabled or profile.status != "supported":
            raise ValueError(f"default tracker must be enabled and supported: {profile.name}")
        self.default_tracker_id = profile.name

    @classmethod
    def from_directory(
        cls, path: str | Path = "configs/trackers", *, default_tracker_id: Optional[str] = None
    ) -> "TrackerRegistry":
        root = Path(path)
        profiles = [load_tracker_spec(str(item)) for item in sorted(root.glob("*.yaml"))]
        if not profiles:
            raise ValueError(f"{root}: no tracker profiles found")
        return cls(profiles, default_tracker_id=default_tracker_id)

    @classmethod
    def from_config(cls, config: dict, *, repo_root: str | Path) -> "TrackerRegistry":
        settings = dict(config.get("trackers") or {})
        root = Path(settings.get("profiles_dir", "configs/trackers"))
        if not root.is_absolute():
            root = Path(repo_root) / root
        default = settings.get("default_tracker_id")
        registry = cls.from_directory(root, default_tracker_id=default)
        enabled = settings.get("enabled_tracker_ids")
        if enabled is not None:
            if isinstance(enabled, str):
                raise ValueError("trackers.enabled_tracker_ids must be a list of tracker IDs")
            if default and default not in enabled:
                raise ValueError(f"default tracker is excluded by enabled_tracker_ids: {default}")
            registry.keep_enabled(enabled)
        required = settings.get("required_joint_dimension")
        if required is not None:
            if not isinstance(required, int) or isinstance(required, bool) or required <= 0:
                raise ValueError("trackers.required_joint_dimension must be a positive integer")
            for profile in registry.enabled_trackers():
                if (profile.reference_joint_dimension != required
                        or profile.controlled_joint_dimension != required):
                    raise ValueError(
                        f"tracker {profile.name} must reference and control {required} joints; "
                        f"configured dimensions are {profile.reference_joint_dimension}/"
                        f"{profile.controlled_joint_dimension}"
                    )
        return registry

    def get(self, tracker_id: str) -> TrackerSpec:
        try:
            return self.profiles[tracker_id]
        except KeyError as exc:
            raise KeyError(f"unknown tracker: {tracker_id}") from exc

    def keep_only(self, tracker_id: str) -> None:
        profile = self.get(tracker_id)
        self.profiles = {tracker_id: profile}
        self.default_tracker_id = tracker_id

    def keep_enabled(self, tracker_ids: Iterable[str]) -> None:
        requested = {str(value) for value in tracker_ids}
        unknown = sorted(requested - set(self.profiles))
        if unknown:
            raise KeyError(f"unknown configured trackers: {unknown}")
        self.profiles = {
            name: profile
            for name, profile in self.profiles.items()
            if name in requested
        }
        if self.default_tracker_id not in self.profiles:
            supported = self.enabled_trackers()
            if not supported:
                raise ValueError("enabled_tracker_ids must include a supported tracker")
            self.default_tracker_id = supported[0].name

    def enabled_trackers(self) -> list[TrackerSpec]:
        return sorted(
            [
                profile
                for profile in self.profiles.values()
                if profile.enabled and profile.status == "supported"
            ],
            key=lambda profile: (-profile.priority, profile.name),
        )

    def candidate_trackers(self) -> list[TrackerSpec]:
        """Return profiles admitted to bounded pairwise validation only.

        ``status: candidate`` deliberately remains ineligible for ordinary
        routing and integration.  It is nevertheless a valid subject for the
        forced, resource-accounted ``multi_tracker_v1`` pairwise protocol:
        that is how a newly added frozen tracker earns (or fails) admission
        without ever appearing in a normal runtime route first.
        """
        return sorted(
            [
                profile
                for profile in self.profiles.values()
                if profile.enabled and profile.status in {"candidate", "supported"}
            ],
            key=lambda profile: (-profile.priority, profile.name),
        )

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

    def score_candidates(
        self,
        category: str,
        records: Dict[str, dict],
        *,
        priors: Optional[Dict[str, Dict[str, dict]]] = None,
        config: Optional[dict] = None,
        allowed_tracker_ids: Optional[Iterable[str]] = None,
        allow_unclassified: bool = False,
    ) -> list[dict]:
        routing = _merge_config(DEFAULT_ROUTING_CONFIG, config)
        eligible = self.eligible(category)
        if allow_unclassified and str(category).lower() == "unknown":
            # Explicit single-controller execution also covers unlabeled
            # transition references; their semantic quality stays unknown.
            eligible = self.enabled_trackers()
        if allowed_tracker_ids is not None:
            allowed = {str(value) for value in allowed_tracker_ids}
            eligible = [profile for profile in eligible if profile.name in allowed]
        if not eligible:
            return []
        priors = dict(priors or {})
        category_priors = dict(priors.get("category") or {})
        global_priors = dict(priors.get("global") or {})
        weights = dict(routing["utility_weights"])
        scales = dict(routing["metric_scales"])
        prior_strength = max(0.0, float(routing["prior_strength"]))
        minimum_trials = max(1, int(routing["min_validation_trials"]))
        z = float(routing["success_lcb_z"])
        scored = []
        for profile in eligible:
            record = records.get(profile.name)
            stale = bool(
                record
                and str(record.get("checkpoint_sha256") or "").lower() != profile.checkpoint_sha256.lower()
            )
            if stale:
                record = None
            prior = category_priors.get(profile.name)
            source = "asset"
            base_uncertainty = 0.0
            if prior is None:
                prior = global_priors.get(profile.name)
                prior_source = "global"
            else:
                prior_source = "category"
            if record is None:
                source = prior_source if prior is not None else "default"
                record = prior
                base_uncertainty = 0.65 if source == "category" else 0.80 if source == "global" else 1.0
            n = max(0, int((record or {}).get("runs", 0) or 0))
            completed = int(
                (record or {}).get(
                    "completed_runs",
                    round(float((record or {}).get("completion_rate", 0.0)) * n),
                )
                or 0
            )
            admitted = int(
                (record or {}).get(
                    "admitted_runs",
                    completed
                    if (record or {}).get("status") != "failed"
                    else 0,
                )
                or 0
            )
            if bool(routing.get("autonomous", False)):
                if routing.get("require_asset_evidence", False) and (
                    source != "asset" or (record or {}).get("status") != "passed" or n == 0
                ):
                    continue
                if source == "asset" and record.get("status") == "failed" and admitted == 0:
                    continue
                if n == 0 and profile.name != self.default_tracker_id:
                    continue
            alpha = n / (n + prior_strength) if n > 0 and prior_strength > 0.0 else float(n > 0)
            if source != "asset":
                alpha = 1.0
            elif record and record.get("single_action_evidence_accepted") is True:
                alpha = 1.0
            prior_completion = float((prior or {}).get("completion_rate", 0.5))
            prior_fall = float((prior or {}).get("fall_rate", 0.25))

            def shrunk(field: str, fallback: float) -> float:
                asset_value = _finite_float((record or {}).get(field))
                prior_value = _finite_float((prior or {}).get(field), fallback)
                if asset_value is None:
                    return float(prior_value)
                if source != "asset":
                    return float(asset_value)
                return alpha * float(asset_value) + (1.0 - alpha) * float(prior_value)

            completion = alpha * float((record or {}).get("completion_rate", 0.0)) + (1.0 - alpha) * prior_completion
            fall_rate = alpha * float((record or {}).get("fall_rate", 0.0)) + (1.0 - alpha) * prior_fall
            tracking = shrunk("tracking_error_mean", float(scales["tracking_error"]))
            slip = shrunk("foot_slip_mean_mps", float(scales["foot_slip"]))
            joint_limit = shrunk(
                "joint_limit_violation_frame_ratio", float(scales["joint_limit"])
            )
            success_lcb = wilson_lower_bound(admitted, n, z=z)
            small_sample = max(0.0, (minimum_trials - n) / minimum_trials)
            missing_metrics = sum(
                (record or {}).get(field) is None
                for field in (
                    "tracking_error_mean",
                    "foot_slip_mean_mps",
                    "joint_limit_violation_frame_ratio",
                )
            ) / 3.0
            uncertainty = min(
                1.0,
                max(base_uncertainty, (1.0 - alpha), small_sample * 0.5, missing_metrics * 0.5),
            )
            utility = (
                float(weights["success"]) * success_lcb
                + float(weights["completion"]) * completion
                - float(weights["fall"]) * fall_rate
                - float(weights["tracking"]) * min(1.0, tracking / max(1e-9, float(scales["tracking_error"])))
                - float(weights["slip"]) * min(1.0, slip / max(1e-9, float(scales["foot_slip"])))
                - float(weights["joint_limit"]) * min(1.0, joint_limit / max(1e-9, float(scales["joint_limit"])))
                - float(weights["uncertainty"]) * uncertainty
            )
            if source != "asset":
                utility -= float(routing.get("unseen_asset_penalty", 0.35))
            scored.append(
                {
                    "profile": profile,
                    "tracker_id": profile.name,
                    "utility": float(utility),
                    "uncertainty": float(uncertainty),
                    "source": source,
                    "trial_count": n,
                    "success_lcb": float(success_lcb),
                    "completion_score": float(completion),
                    "fall_rate": float(fall_rate),
                    "tracking_error": float(tracking),
                    "foot_slip": float(slip),
                    "joint_limit_violation": float(joint_limit),
                    "stale_record": stale,
                }
            )
        scored.sort(
            key=lambda item: (
                -float(item["utility"]),
                item["tracker_id"] != self.default_tracker_id,
                -int(item["profile"].priority),
                item["tracker_id"],
            )
        )
        return scored

    def rank(
        self,
        category: str,
        records: Dict[str, dict],
        *,
        priors: Optional[Dict[str, Dict[str, dict]]] = None,
        config: Optional[dict] = None,
        allowed_tracker_ids: Optional[Iterable[str]] = None,
    ) -> list[TrackerSpec]:
        return [
            item["profile"]
            for item in self.score_candidates(
                category,
                records,
                priors=priors,
                config=config,
                allowed_tracker_ids=allowed_tracker_ids,
            )
        ]


class TrackerFactory:
    def __init__(
        self, registry: TrackerRegistry, *, repo_root: str | Path, gmt_runner=None,
        worker_log_root: Optional[str | Path] = None,
    ) -> None:
        self.registry = registry
        self.repo_root = Path(repo_root)
        self.gmt_runner = gmt_runner
        self.worker_log_root = worker_log_root
        self._adapters: Dict[str, TrackerAdapter] = {}
        self._preflight_reports: Dict[str, dict] = {}

    def preflight(self, tracker_id: str) -> dict:
        """Check immutable runtime resources before a tracker enters a route."""
        if tracker_id in self._preflight_reports:
            return dict(self._preflight_reports[tracker_id])
        profile = self.registry.get(tracker_id)
        missing: list[str] = []
        hashes: dict[str, str] = {}

        def resolve(value: str) -> Path:
            path = Path(os.path.expandvars(value))
            return path if path.is_absolute() else self.repo_root / path

        is_gmt = profile.adapter_type == "gmt"
        runtime = str(profile.runtime_python or sys.executable)
        imports = list(profile.runtime_imports)
        if is_gmt:
            imports = ["numpy", "scipy", "torch", "mujoco"]
        if runtime.startswith("wsl:"):
            if shutil.which("wsl.exe") is None:
                missing.append("runtime:wsl.exe")
        elif runtime:
            runtime_path = resolve(runtime)
            if not runtime_path.is_file() or not os.access(runtime_path, os.X_OK):
                missing.append(f"runtime_python:{runtime_path}")
            elif imports:
                probe = (
                    "import importlib.util, json; "
                    f"modules={imports!r}; "
                    "missing=[name for name in modules "
                    "if importlib.util.find_spec(name) is None]; "
                    "print(json.dumps(missing)); "
                    "raise SystemExit(bool(missing))"
                )
                try:
                    completed = subprocess.run(
                        [str(runtime_path), "-c", probe],
                        cwd=self.repo_root,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    missing.append(
                        f"runtime_import_probe:{type(exc).__name__}:{exc}"
                    )
                else:
                    output = completed.stdout.strip().splitlines()
                    absent = []
                    if output:
                        try:
                            absent = list(json.loads(output[-1]))
                        except (TypeError, json.JSONDecodeError):
                            absent = []
                    if completed.returncode != 0:
                        missing.extend(
                            f"runtime_import:{name}"
                            for name in (absent or imports)
                        )
        checkpoint = profile.checkpoint
        robot_model = profile.robot_model
        if is_gmt and self.gmt_runner is not None:
            checkpoint = str(getattr(self.gmt_runner, "policy_path", None) or checkpoint)
            robot_model = str(getattr(self.gmt_runner, "model_path", None) or robot_model)
        for label, value in (
            ("checkpoint", checkpoint),
            ("secondary_checkpoint", profile.secondary_checkpoint),
            ("robot_model", robot_model),
        ):
            if value and not resolve(value).is_file():
                missing.append(f"{label}:{resolve(value)}")
        for label, value, expected in (
            ("checkpoint", checkpoint, profile.checkpoint_sha256),
            ("secondary_checkpoint", profile.secondary_checkpoint, profile.secondary_checkpoint_sha256),
        ):
            if value and resolve(value).is_file():
                try:
                    digest = hashlib.sha256()
                    with resolve(value).open("rb") as handle:
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(chunk)
                    hashes[label] = digest.hexdigest()
                    if expected and hashes[label] != expected.lower():
                        missing.append(f"{label}_sha256:mismatch")
                except OSError as exc:
                    missing.append(f"{label}:{type(exc).__name__}:{exc}")
        actual_revision = None
        if not is_gmt and profile.upstream_root:
            upstream = resolve(profile.upstream_root)
            if not upstream.is_dir():
                missing.append(f"upstream_root:{upstream}")
            elif profile.upstream_revision:
                try:
                    result = subprocess.run(
                        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
                        capture_output=True, text=True, timeout=10, check=False,
                    )
                    actual_revision = result.stdout.strip()
                    if result.returncode != 0 or actual_revision != profile.upstream_revision:
                        missing.append("upstream_revision:mismatch_or_unavailable")
                except (OSError, subprocess.TimeoutExpired) as exc:
                    missing.append(f"upstream_revision:{type(exc).__name__}")
        report = {
            "available": not missing,
            "missing": missing,
            "tracker_id": tracker_id,
            "runtime_python": runtime,
            "runtime_imports": imports,
            "checkpoint_sha256": hashes,
            "upstream_revision": actual_revision,
        }
        self._preflight_reports[tracker_id] = report
        return dict(report)

    def create(self, tracker_id: str) -> TrackerAdapter:
        if tracker_id in self._adapters:
            return self._adapters[tracker_id]
        profile = self.registry.get(tracker_id)
        adapter: TrackerAdapter
        if profile.adapter_type == "gmt":
            if self.gmt_runner is None:
                from execution_runtime.tracker.gmt_runner import GMTTrackingRunner

                self.gmt_runner = GMTTrackingRunner(
                    gmt_root=self.repo_root,
                    robot=profile.robot,
                    model_path=self.repo_root / profile.robot_model,
                    policy_path=self.repo_root / profile.checkpoint,
                )
            adapter = GMTTrackerAdapter(self.gmt_runner, profile)
        elif profile.adapter_type in {"opentrack", "twist2", "sonic", "holomotion", "hact", "mimiclite", "humanoid_gpt", "protomotions_gtp"}:
            adapter = ExternalTrackerAdapter(
                profile, self.repo_root, worker_log_root=self.worker_log_root
            )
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


def configure_tracker_selection(config: dict, tracker_id: Optional[str] = None) -> dict:
    """Resolve an explicit single-controller choice without mutating caller config."""
    if not isinstance(config, dict):
        raise ValueError("harness configuration must be a mapping")
    selected = copy.deepcopy(config)
    settings = selected.setdefault("trackers", {})
    routing = selected.setdefault("tracker_routing", {})
    if not isinstance(settings, dict) or not isinstance(routing, dict):
        raise ValueError("trackers and tracker_routing must be mappings")
    if tracker_id == "auto":
        # Paper default (Sec. 3.2, Eq. (2)): evidence-guided, one tracker per instruction.
        routing.pop("single_tracker_id", None)
        routing.pop("forced_tracker_path", None)
        routing.update(
            enabled=True, autonomous=False, mode=EVIDENCE_ASSIGNMENT_MODE,
            execution_protocol="one_shot", freeze_validation_db=True,
            max_switches_per_sequence=0,
        )
        routing.setdefault("assignment_evidence", DEFAULT_ASSIGNMENT_EVIDENCE)
    elif tracker_id == "risk_aware":
        # Legacy, non-paper router: utility DP with admitted directed handoffs.
        routing.pop("single_tracker_id", None)
        routing.pop("forced_tracker_path", None)
        routing.update(
            enabled=True, autonomous=True, mode="sequence_risk_aware",
            execution_protocol="one_shot", freeze_validation_db=True,
            require_validated_handoff_routes=True,
        )
        selected.setdefault("handoff", {})["enabled"] = True
    elif tracker_id is not None:
        settings["default_tracker_id"] = tracker_id
        settings["enabled_tracker_ids"] = [tracker_id]
        routing.update(
            enabled=True, autonomous=False, mode="single", single_tracker_id=tracker_id,
            execution_protocol="one_shot", freeze_validation_db=True,
        )
    registry = TrackerRegistry.from_config(
        selected, repo_root=Path(__file__).resolve().parents[2]
    )
    if str(routing.get("mode") or "") == "single":
        single = str(routing.get("single_tracker_id") or registry.default_tracker_id)
        profile = registry.get(single)
        if not profile.enabled or profile.status != "supported":
            raise ValueError(f"single tracker must be enabled and supported: {single}")
        settings["default_tracker_id"] = single
        routing.update(single_tracker_id=single, execution_protocol="one_shot")
    return selected


def tracker_catalog(config: dict, *, repo_root: str | Path, check_resources: bool = False) -> dict:
    """List configured capabilities; resource checks never initialize a policy."""
    root = Path(repo_root)
    settings = dict(config.get("trackers") or {})
    profiles_dir = Path(settings.get("profiles_dir", "configs/trackers"))
    if not profiles_dir.is_absolute():
        profiles_dir = root / profiles_dir
    registry = TrackerRegistry.from_directory(profiles_dir)
    configured = TrackerRegistry.from_config(config, repo_root=root)
    required = settings.get("required_joint_dimension")
    routing_cfg = config.get("tracker_routing") or {}
    evidence_mode = str(routing_cfg.get("mode") or "") == EVIDENCE_ASSIGNMENT_MODE
    automatic = evidence_mode or bool(routing_cfg.get("autonomous", False))
    factory = TrackerFactory(registry, repo_root=root)
    rows = []
    for profile in sorted(registry.profiles.values(), key=lambda item: item.name):
        row = {
            "tracker_id": profile.name,
            "adapter_type": profile.adapter_type,
            "status": profile.status,
            "enabled": profile.enabled,
            "configured": profile.name in configured.profiles,
            "selected": not automatic and profile.name == configured.default_tracker_id,
            "selectable": profile.enabled and profile.status == "supported" and (
                required is None or (
                    profile.reference_joint_dimension == required
                    and profile.controlled_joint_dimension == required
                )
            ),
            "runtime_python": profile.runtime_python or sys.executable,
            "profile_path": profile.profile_path,
        }
        if check_resources:
            report = factory.preflight(profile.name)
            row["resource_preflight"] = report
            row["selectable"] = bool(row["selectable"] and report["available"])
        if profile.status != "supported":
            row["blocker"] = (
                "Native controller contract and motion-quality validation pending; "
                "excluded from normal selection and automatic routing."
            )
        elif required is not None and not row["selectable"]:
            row["blocker"] = f"Requires {required}-joint reference and control."
        rows.append(row)
    result = {
        "default_tracker_id": configured.default_tracker_id,
        "selection_mode": (
            "evidence_lexicographic" if evidence_mode
            else ("automatic" if automatic else "single")
        ),
        "resources_checked": check_resources,
        "trackers": rows,
    }
    if check_resources:
        result["resources_ready"] = (
            any(row["configured"] and row["selectable"] for row in rows)
            if automatic else any(row["selected"] and row["selectable"] for row in rows)
        )
    return result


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
        *,
        routing_config: Optional[dict] = None,
        handoff_config: Optional[dict] = None,
    ) -> None:
        self.registry = registry
        self.factory = factory
        self.matrix = matrix
        self.active_tracker_id = registry.default_tracker_id
        self._initializations: Dict[str, dict] = {}
        self.routing_config = _merge_config(DEFAULT_ROUTING_CONFIG, routing_config)
        self.handoff_config = _merge_config(DEFAULT_HANDOFF_CONFIG, handoff_config)
        self._validate_config()
        self._configure_evidence_overlays()
        self._configure_assignment_evidence()
        self._configure_single_tracker()
        if bool(self.routing_config.get("freeze_validation_db", False)):
            self.matrix.freeze()

    def configure(
        self,
        *,
        routing_config: Optional[dict] = None,
        handoff_config: Optional[dict] = None,
    ) -> None:
        self.routing_config = _merge_config(DEFAULT_ROUTING_CONFIG, routing_config)
        self.handoff_config = _merge_config(DEFAULT_HANDOFF_CONFIG, handoff_config)
        self._validate_config()
        self._configure_evidence_overlays()
        self._configure_assignment_evidence()
        self._configure_single_tracker()
        if bool(self.routing_config.get("freeze_validation_db", False)):
            self.matrix.freeze()

    def _configure_single_tracker(self) -> None:
        if self.routing_config["mode"] != "single":
            return
        tracker_id = str(
            self.routing_config.get("single_tracker_id")
            or self.routing_config.get("default_tracker_id")
            or self.registry.default_tracker_id
        )
        profile = self.registry.get(tracker_id)
        if not profile.enabled or profile.status != "supported":
            raise ValueError(f"single tracker must be enabled and supported: {tracker_id}")
        if self._initializations and self.active_tracker_id != tracker_id:
            raise RuntimeError("select the single tracker before initialization")
        self.active_tracker_id = tracker_id
        self.routing_config["single_tracker_id"] = tracker_id
        self.routing_config["execution_protocol"] = "one_shot"

    def _configure_assignment_evidence(self) -> None:
        self._assignment_evidence = None
        if self.routing_config["mode"] != EVIDENCE_ASSIGNMENT_MODE:
            return
        path = Path(self.routing_config["assignment_evidence"])
        if not path.is_absolute():
            path = Path(getattr(self.factory, "repo_root", Path(__file__).resolve().parents[2])) / path
        if not path.is_file():
            raise FileNotFoundError(f"tracker assignment evidence missing: {path}")
        self._assignment_evidence = AssignmentEvidence.from_file(path)
        self.routing_config["execution_protocol"] = "one_shot"
        self.routing_config["max_switches_per_sequence"] = 0

    def _plan_evidence_assignment(self, segment_list: list[dict]) -> dict:
        """Paper Eq. (2): one tracker per instruction, chosen from validation evidence."""
        enabled = [p.name for p in self.registry.enabled_trackers() if p.status == "supported"]
        decision = assign_instruction(
            [str(s.get("asset_id") or "") for s in segment_list],
            self._assignment_evidence,
            trackers=[t for t in self._assignment_evidence.trackers if t in enabled],
        )
        decision["evidence"] = {"path": self._assignment_evidence.source,
                                "sha256": self._assignment_evidence.sha256}
        if decision["tracker"] is None:
            raise AssignmentRejectedError(
                "no tracker is eligible for every asset of the instruction", decision)
        tracker_id = decision["tracker"]
        profile = self.registry.get(tracker_id)
        segments = []
        for index, segment in enumerate(segment_list):
            record = self._assignment_evidence.record(segment.get("asset_id") or "", tracker_id) or {}
            detail = {
                "profile": profile, "tracker_id": tracker_id, "utility": 0.0, "uncertainty": 0.0,
                "source": "assignment_evidence", "trial_count": int(record.get("runs", 0)),
                "validation_successes": int(record.get("successes", 0)),
                "mpjpe_m": record.get("mpjpe_m"), "velocity_error_mps": record.get("velocity_error_mps"),
            }
            segments.append({
                "segment_index": int(segment.get("segment_index", index)),
                "segment_type": str(segment.get("segment_type") or "skill"),
                "action_id": str(segment.get("action_id") or ""),
                "category": str(segment.get("category") or "unknown"),
                "asset_id": str(segment.get("asset_id") or ""),
                "content_fingerprint": str(segment.get("content_fingerprint") or ""),
                "candidate_trackers": [tracker_id],
                "candidate_scores": {tracker_id: 0.0},
                "candidate_uncertainty": {tracker_id: 0.0},
                "candidate_details": [self._public_score(detail)],
                "planned_tracker": tracker_id,
                "previous_tracker": tracker_id if index else None,
                "handoff_cost": 0.0,
                "boundary": dict(segment.get("boundary") or {}),
            })
        return {
            "mode": EVIDENCE_ASSIGNMENT_MODE,
            "execution_protocol": self.routing_config["execution_protocol"],
            "validation_db_frozen": True,
            "planned_tracker_path": [tracker_id] * len(segment_list),
            "planned_switch_count": 0,
            "total_score": 0.0,
            "assignment": decision,
            "segments": segments,
        }

    def _configure_evidence_overlays(self) -> None:
        self._evidence_overlays = []
        for raw in self.routing_config.get("evidence_overlays", []) or []:
            path = Path(raw)
            if not path.is_absolute():
                path = Path(getattr(self.factory, "repo_root", Path(__file__).resolve().parents[2])) / path
            if not path.is_file():
                raise FileNotFoundError(f"tracker evidence overlay missing: {path}")
            self._evidence_overlays.append(CompatibilityMatrix(path, read_only=True))

    def _validate_config(self) -> None:
        mode = str(self.routing_config.get("mode") or "asset_greedy")
        if mode not in {"single", "asset_greedy", "sequence_risk_aware", EVIDENCE_ASSIGNMENT_MODE}:
            raise ValueError(f"unsupported tracker routing mode: {mode}")
        if mode == EVIDENCE_ASSIGNMENT_MODE:
            if not self.routing_config.get("assignment_evidence"):
                raise ValueError(f"{EVIDENCE_ASSIGNMENT_MODE} requires tracker_routing.assignment_evidence")
            if bool(self.routing_config.get("autonomous", False)):
                raise ValueError(f"{EVIDENCE_ASSIGNMENT_MODE} runs one tracker per instruction; set autonomous: false")
        protocol = str(
            self.routing_config.get("execution_protocol") or "reset_and_retry"
        )
        if protocol not in {"one_shot", "reset_and_retry"}:
            raise ValueError(f"unsupported tracker execution protocol: {protocol}")
        if bool(self.routing_config.get("autonomous", False)):
            if mode != "sequence_risk_aware" or protocol != "one_shot":
                raise ValueError("autonomous routing requires sequence_risk_aware and one_shot")
            if not bool(self.handoff_config.get("enabled", False)):
                raise ValueError("autonomous routing requires handoff continuity checks")
        if str(self.handoff_config.get("ramp_schedule") or "smoothstep") not in {
            "linear",
            "smoothstep",
        }:
            raise ValueError("handoff ramp_schedule must be linear or smoothstep")

    @property
    def active(self) -> TrackerAdapter:
        return self.factory.create(self.active_tracker_id)

    def initialize(self):
        preflight = getattr(self.factory, "preflight", None)
        if callable(preflight):
            report = preflight(self.active_tracker_id)
            if not bool(report.get("available", False)):
                raise RuntimeError(
                    f"tracker resource preflight failed: {self.active_tracker_id}: "
                    + "; ".join(report.get("missing") or [])
                )
        active = self.active
        active.canonical_dof_order = self.routing_config.get("canonical_joint_order", "gmt_g1_23")
        report = active.initialize()
        self._initializations[self.active_tracker_id] = report
        return report

    def reset(self, state: CanonicalRobotState) -> None:
        self.active.reset(state)

    def get_state(self) -> CanonicalRobotState:
        return self.active.get_state()

    def _candidate_scores(
        self,
        *,
        asset_id: str,
        fingerprint: str,
        category: str,
        allowed_tracker_ids: Optional[Iterable[str]] = None,
        allow_unclassified: bool = False,
    ) -> list[dict]:
        single = self.routing_config["mode"] == "single"
        if self.routing_config["mode"] == EVIDENCE_ASSIGNMENT_MODE:
            return self._evidence_candidate_scores(asset_id, allowed_tracker_ids)
        if single:
            selected = str(self.routing_config["single_tracker_id"])
            allowed_tracker_ids = (
                [selected]
                if allowed_tracker_ids is None or selected in allowed_tracker_ids
                else []
            )
        records = self.matrix.records(asset_id, fingerprint) if asset_id else {}
        has_overlay_evidence = False
        for overlay in self._evidence_overlays:
            matched = overlay.records(asset_id, fingerprint) if asset_id else {}
            has_overlay_evidence = has_overlay_evidence or bool(matched)
            records.update(matched)
        if bool(self.routing_config.get("autonomous", False)):
            root = Path(self.routing_config.get("active_skill_library_root", "assets/actions/skills"))
            if not root.is_absolute():
                root = Path(getattr(self.factory, "repo_root", Path(__file__).resolve().parents[2])) / root
            if not hasattr(self, "_active_asset_ids"):
                self._active_asset_ids = {p.parent.name for p in root.glob("*/metadata.yaml")}
            priors = self.matrix.priors(
                category,
                checkpoint_sha256s={p.name: p.checkpoint_sha256.lower() for p in self.registry.profiles.values()},
                active_asset_ids=self._active_asset_ids,
            )
        else:
            priors = self.matrix.priors(category)
        scores = self.registry.score_candidates(
            category,
            records,
            priors=priors,
            config=self.routing_config,
            allowed_tracker_ids=allowed_tracker_ids,
            allow_unclassified=single or allow_unclassified or has_overlay_evidence,
        )
        preflight = getattr(self.factory, "preflight", None)
        if not callable(preflight):
            return scores
        eligible = []
        for score in scores:
            report = dict(preflight(score["tracker_id"]) or {})
            score["resource_preflight"] = report
            if bool(report.get("available", False)):
                eligible.append(score)
        return eligible

    def _evidence_candidate_scores(self, asset_id: str, allowed_tracker_ids) -> list[dict]:
        """Execution-time candidates under Eq. (2): exactly the instruction's frozen tracker.

        Transitions, bridges, stand segments and recovery assets run under the
        tracker already assigned to the instruction, so the planned tracker is
        the only candidate; no runtime re-scoring or switching takes place.
        """
        allowed = [str(t) for t in (allowed_tracker_ids or [self.active_tracker_id])]
        scores = []
        for tracker_id in allowed:
            profile = self.registry.get(tracker_id)
            if not profile.enabled or profile.status != "supported":
                continue
            record = self._assignment_evidence.record(asset_id, tracker_id) if asset_id else None
            score = {"profile": profile, "tracker_id": tracker_id, "utility": 0.0, "uncertainty": 0.0,
                     "source": "assignment_evidence" if record else "instruction_assignment",
                     "trial_count": int((record or {}).get("runs", 0))}
            preflight = getattr(self.factory, "preflight", None)
            if callable(preflight):
                report = dict(preflight(tracker_id) or {})
                score["resource_preflight"] = report
                if not bool(report.get("available", False)):
                    continue
            scores.append(score)
        return scores

    def _handoff_cost(self, previous: str, current: str, segment: dict, score: dict) -> float:
        if previous == current:
            return 0.0
        boundary = dict(segment.get("boundary") or {})
        weights = dict(self.routing_config["handoff_weights"])
        state_distance = max(0.0, float(boundary.get("state_distance", 0.0) or 0.0))
        if bool(boundary.get("has_bridge", False)):
            state_distance *= 0.5
        pair_failure = boundary.get("tracker_pair_failure_rate")
        pair_uncertainty = 1.0 if pair_failure is None else 0.0
        return float(
            float(weights["switch"])
            + float(self.routing_config.get("min_switch_gain", 0.0))
            + float(weights["state"]) * state_distance
            + float(weights["contact"])
            * max(0.0, float(boundary.get("contact_mismatch", 0.0) or 0.0))
            + float(weights["pair_failure"]) * max(0.0, float(pair_failure or 0.0))
            + float(weights["high_dynamic"]) * float(bool(boundary.get("high_dynamic", False)))
            + float(weights["uncertainty"])
            * max(float(score.get("uncertainty", 0.0)), pair_uncertainty)
        )

    @staticmethod
    def _public_score(score: dict) -> dict:
        return {key: value for key, value in score.items() if key != "profile"}

    def _autonomous_edge_allowed(self, previous: str, current: str, source: dict, target: dict) -> bool:
        """Admitted directed edges constrain the optimizer; they never force a route."""
        if previous == current:
            return True
        if not all(item.get(key) for item in (source, target) for key in ("asset_id", "content_fingerprint")):
            return False
        source_profile = self.registry.get(previous)
        target_profile = self.registry.get(current)
        expected = {
            "source_asset_id": source.get("asset_id"),
            "target_asset_id": target.get("asset_id"),
            "source_tracker_id": previous,
            "target_tracker_id": current,
            "source_asset_fingerprint": source.get("content_fingerprint"),
            "target_asset_fingerprint": target.get("content_fingerprint"),
            "source_checkpoint_sha256": source_profile.checkpoint_sha256,
            "target_checkpoint_sha256": target_profile.checkpoint_sha256,
            "source_secondary_checkpoint_sha256": source_profile.secondary_checkpoint_sha256,
            "target_secondary_checkpoint_sha256": target_profile.secondary_checkpoint_sha256,
            "source_profile_sha256": hashlib.sha256(Path(source_profile.profile_path).read_bytes()).hexdigest(),
            "target_profile_sha256": hashlib.sha256(Path(target_profile.profile_path).read_bytes()).hexdigest(),
        }
        for route in self.routing_config.get("validated_handoff_routes", []) or []:
            if not isinstance(route, dict) or any(route.get(k) != expected[k] for k in (
                "source_asset_id", "target_asset_id", "source_tracker_id", "target_tracker_id"
            )):
                continue
            raw = route.get("pairwise_validation")
            digest = route.get("pairwise_validation_sha256")
            if not raw or not digest:
                continue
            path = Path(raw)
            if not path.is_absolute():
                path = Path(getattr(self.factory, "repo_root", Path(__file__).resolve().parents[2])) / path
            try:
                content = path.read_bytes()
                if hashlib.sha256(content).hexdigest() != str(digest).lower():
                    continue
                evidence = json.loads(content)
            except (OSError, ValueError):
                continue
            if not isinstance(evidence, dict):
                continue
            if (
                evidence.get("quality_admitted") is True
                and evidence.get("switch_completed") is True
                and all(evidence.get(k) == value for k, value in expected.items())
            ):
                return True
        return False

    def plan_sequence(self, segments: Iterable[dict]) -> dict:
        """Choose a deterministic tracker path over an ordered segment list."""
        segment_list = [dict(segment) for segment in segments]
        if not segment_list:
            return {
                "mode": self.routing_config["mode"],
                "planned_tracker_path": [],
                "planned_switch_count": 0,
                "total_score": 0.0,
                "segments": [],
            }
        if self.routing_config["mode"] == EVIDENCE_ASSIGNMENT_MODE:
            return self._plan_evidence_assignment(segment_list)
        scored_segments = []
        for index, segment in enumerate(segment_list):
            asset_id = str(segment.get("asset_id") or "")
            fingerprint = str(segment.get("content_fingerprint") or "")
            category = str(segment.get("category") or "unknown").lower()
            allowed = segment.get("candidate_trackers")
            scores = self._candidate_scores(
                asset_id=asset_id,
                fingerprint=fingerprint,
                category=category,
                allowed_tracker_ids=allowed,
            )
            preferred = str(segment.get("preferred_tracker") or "")
            if preferred:
                for item in scores:
                    if item["tracker_id"] == preferred:
                        item["utility"] = float(item["utility"]) + float(
                            self.routing_config.get("preferred_tracker_bonus", 0.01)
                        )
                scores.sort(
                    key=lambda item: (
                        -float(item["utility"]),
                        item["tracker_id"] != self.registry.default_tracker_id,
                        item["tracker_id"],
                    )
                )
            if not scores:
                raise RuntimeError(
                    f"segment {index} has no eligible tracker for category {category}"
                )
            scored_segments.append(scores)

        mode = str(self.routing_config["mode"])
        if mode == "single":
            tracker_id = str(
                self.routing_config.get("single_tracker_id")
                or self.routing_config.get("default_tracker_id")
                or self.registry.default_tracker_id
            )
            for index, scores in enumerate(scored_segments):
                if tracker_id not in {item["tracker_id"] for item in scores}:
                    raise RuntimeError(
                        f"single tracker {tracker_id} is not eligible for segment {index}"
                    )
            path = [tracker_id] * len(segment_list)
            total = sum(
                next(item["utility"] for item in scores if item["tracker_id"] == tracker_id)
                for scores in scored_segments
            )
        elif mode == "asset_greedy":
            path = [scores[0]["tracker_id"] for scores in scored_segments]
            total = sum(scores[0]["utility"] for scores in scored_segments)
            total -= sum(
                self._handoff_cost(
                    path[index - 1],
                    path[index],
                    segment_list[index],
                    next(
                        item
                        for item in scored_segments[index]
                        if item["tracker_id"] == path[index]
                    ),
                )
                for index in range(1, len(path))
            )
        else:
            maximum_switches = max(
                0, int(self.routing_config.get("max_switches_per_sequence", 3))
            )
            minimum_dwell = max(1, int(self.routing_config.get("min_dwell_segments", 1)))
            states: Dict[tuple[str, int, int], tuple[float, list[str]]] = {}
            for score in scored_segments[0]:
                states[(score["tracker_id"], 0, 1)] = (
                    float(score["utility"]),
                    [score["tracker_id"]],
                )
            for index in range(1, len(segment_list)):
                next_states: Dict[tuple[str, int, int], tuple[float, list[str]]] = {}
                for score in scored_segments[index]:
                    tracker_id = score["tracker_id"]
                    for (previous, switches, dwell), (previous_total, previous_path) in states.items():
                        switching = tracker_id != previous
                        if switching and (switches >= maximum_switches or dwell < minimum_dwell):
                            continue
                        if bool(self.routing_config.get("autonomous", False)) and not self._autonomous_edge_allowed(
                            previous, tracker_id, segment_list[index - 1], segment_list[index]
                        ):
                            continue
                        next_switches = switches + int(switching)
                        next_dwell = 1 if switching else dwell + 1
                        total_score = (
                            previous_total
                            + float(score["utility"])
                            - self._handoff_cost(
                                previous,
                                tracker_id,
                                segment_list[index],
                                score,
                            )
                        )
                        key = (tracker_id, next_switches, next_dwell)
                        existing = next_states.get(key)
                        candidate_path = [*previous_path, tracker_id]
                        if existing is None or total_score > existing[0] + 1e-12:
                            next_states[key] = (total_score, candidate_path)
                        elif abs(total_score - existing[0]) <= 1e-12 and tuple(candidate_path) < tuple(existing[1]):
                            next_states[key] = (total_score, candidate_path)
                if not next_states:
                    raise RuntimeError(f"no feasible tracker path at segment {index}")
                states = next_states
            total, path = min(
                states.values(),
                key=lambda item: (
                    -item[0],
                    sum(a != b for a, b in zip(item[1], item[1][1:])),
                    tuple(item[1]),
                ),
            )

        segment_reports = []
        for index, (segment, scores, tracker_id) in enumerate(
            zip(segment_list, scored_segments, path)
        ):
            chosen = next(item for item in scores if item["tracker_id"] == tracker_id)
            previous = path[index - 1] if index else None
            segment_reports.append(
                {
                    "segment_index": int(segment.get("segment_index", index)),
                    "segment_type": str(segment.get("segment_type") or "skill"),
                    "action_id": str(segment.get("action_id") or ""),
                    "category": str(segment.get("category") or "unknown"),
                    "asset_id": str(segment.get("asset_id") or ""),
                    "content_fingerprint": str(segment.get("content_fingerprint") or ""),
                    "candidate_trackers": [item["tracker_id"] for item in scores],
                    "candidate_scores": {
                        item["tracker_id"]: float(item["utility"]) for item in scores
                    },
                    "candidate_uncertainty": {
                        item["tracker_id"]: float(item["uncertainty"]) for item in scores
                    },
                    "candidate_details": [self._public_score(item) for item in scores],
                    "planned_tracker": tracker_id,
                    "previous_tracker": previous,
                    "handoff_cost": (
                        self._handoff_cost(previous, tracker_id, segment, chosen)
                        if previous is not None
                        else 0.0
                    ),
                    "boundary": dict(segment.get("boundary") or {}),
                }
            )
        return {
            "mode": mode,
            "execution_protocol": self.routing_config["execution_protocol"],
            "validation_db_frozen": self.matrix.read_only,
            "planned_tracker_path": path,
            "planned_switch_count": sum(a != b for a, b in zip(path, path[1:])),
            "total_score": float(total),
            "segments": segment_reports,
        }

    @staticmethod
    def _root_tilt(state: CanonicalRobotState) -> float:
        quat = np.asarray(state.root_quat, dtype=np.float64)
        norm = float(np.linalg.norm(quat))
        if quat.shape != (4,) or not math.isfinite(norm) or norm < 1e-8:
            return float("inf")
        w, x, y, z = quat / norm
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
        return max(abs(roll), abs(pitch))

    @staticmethod
    def _delay_reference_frames(
        reference: CanonicalReference,
        source_profile: TrackerSpec,
        requested_control_steps: int,
    ) -> int:
        """Convert a bounded source-controller delay into reference frames."""
        requested = max(0, int(requested_control_steps))
        if requested == 0:
            return 0
        source_hz = max(float(source_profile.control_frequency_hz), 1e-6)
        frames = int(math.ceil(requested * float(reference.fps) / source_hz))
        # Both prefix and suffix must preserve the canonical two-frame contract.
        return max(0, min(frames, int(np.asarray(reference.root_pos).shape[0]) - 2))

    @staticmethod
    def _state_evidence(state: CanonicalRobotState) -> dict:
        """Small, JSON-safe continuity evidence for a real handoff."""
        return {
            "root_pos": np.asarray(state.root_pos, dtype=np.float32).tolist(),
            "root_quat_wxyz": np.asarray(state.root_quat, dtype=np.float32).tolist(),
            "root_lin_vel": np.asarray(state.root_lin_vel, dtype=np.float32).tolist(),
            "root_ang_vel": np.asarray(state.root_ang_vel, dtype=np.float32).tolist(),
            "dof_pos": np.asarray(state.dof_pos, dtype=np.float32).tolist(),
            "dof_vel": np.asarray(state.dof_vel, dtype=np.float32).tolist(),
        }

    @staticmethod
    def _merge_delay_metrics(
        prefix: SegmentMetrics, suffix: SegmentMetrics
    ) -> SegmentMetrics:
        """Aggregate two contiguous physical rollouts without hiding failures."""
        prefix_steps = max(0, int(prefix.num_steps))
        suffix_steps = max(0, int(suffix.num_steps))
        total = prefix_steps + suffix_steps

        def weighted(name: str) -> float:
            if total == 0:
                return 0.0
            return float(
                (
                    float(getattr(prefix, name)) * prefix_steps
                    + float(getattr(suffix, name)) * suffix_steps
                )
                / total
            )

        return SegmentMetrics(
            maje=weighted("maje"),
            root_height_error=weighted("root_height_error"),
            root_pos_error=weighted("root_pos_error"),
            root_rot_error=weighted("root_rot_error"),
            velocity_error=weighted("velocity_error"),
            accel_error=weighted("accel_error"),
            success_margin=min(
                float(prefix.success_margin), float(suffix.success_margin)
            ),
            phase_lag_frame=int(prefix.phase_lag_frame + suffix.phase_lag_frame),
            num_steps=total,
            max_abs_roll=max(float(prefix.max_abs_roll), float(suffix.max_abs_roll)),
            max_abs_pitch=max(float(prefix.max_abs_pitch), float(suffix.max_abs_pitch)),
            mean_qvel_norm=weighted("mean_qvel_norm"),
            max_qvel_norm=max(float(prefix.max_qvel_norm), float(suffix.max_qvel_norm)),
            mean_root_velocity_norm=weighted("mean_root_velocity_norm"),
            max_root_velocity_norm=max(
                float(prefix.max_root_velocity_norm),
                float(suffix.max_root_velocity_norm),
            ),
            foot_contact_switch_count=(
                int(prefix.foot_contact_switch_count)
                + int(suffix.foot_contact_switch_count)
            ),
            foot_contact_consistency=weighted("foot_contact_consistency"),
            foot_sliding=float(prefix.foot_sliding) + float(suffix.foot_sliding),
            foot_sliding_mean_mps=weighted("foot_sliding_mean_mps"),
            joint_limit_violation_frames=(
                int(prefix.joint_limit_violation_frames)
                + int(suffix.joint_limit_violation_frames)
            ),
            joint_limit_violation_frame_ratio=(
                (
                    int(prefix.joint_limit_violation_frames)
                    + int(suffix.joint_limit_violation_frames)
                )
                / total
                if total
                else 0.0
            ),
        )

    def _merge_delayed_results(
        self,
        prefix: RunnerTrackResult,
        suffix: RunnerTrackResult,
    ) -> RunnerTrackResult:
        diagnostics = dict(suffix.diagnostics or {})
        diagnostics["source_delay_tracker_report"] = dict(
            (prefix.diagnostics or {}).get("tracker_report") or {}
        )
        return RunnerTrackResult(
            success=bool(prefix.success and suffix.success),
            num_frames=int(prefix.num_frames) + int(suffix.num_frames),
            failed_reason=prefix.failed_reason or suffix.failed_reason,
            metrics=self._merge_delay_metrics(prefix.metrics, suffix.metrics),
            diagnostics=diagnostics,
        )

    def _prewarm_and_gate(
        self,
        *,
        source: TrackerAdapter,
        target: TrackerAdapter,
        source_profile: TrackerSpec,
        target_profile: TrackerSpec,
        state: CanonicalRobotState,
        reference: CanonicalReference,
        future_reference: Optional[CanonicalReference],
        context: dict,
    ) -> dict:
        gate_config = dict(self.handoff_config["safety_gate"])
        reasons = []
        arrays = (
            state.root_pos,
            state.root_quat,
            state.dof_pos,
            state.root_lin_vel,
            state.root_ang_vel,
            state.dof_vel,
            reference.root_pos,
            reference.root_rot,
            reference.dof_pos,
        )
        reference_valid = all(np.all(np.isfinite(np.asarray(value))) for value in arrays)
        root_tilt = self._root_tilt(state)
        root_angular_velocity = float(np.linalg.norm(state.root_ang_vel))
        if not reference_valid:
            reasons.append("invalid_reference_or_state")
        if float(state.root_pos[2]) < float(gate_config["min_root_height"]):
            reasons.append("root_height")
        if root_tilt > float(gate_config["max_root_tilt_rad"]):
            reasons.append("root_tilt")
        if root_angular_velocity > float(gate_config["max_root_angular_velocity"]):
            reasons.append("root_angular_velocity")
        margin_getter = getattr(source, "minimum_joint_limit_margin", None)
        joint_margin = margin_getter(state) if callable(margin_getter) else None
        if joint_margin is not None and float(joint_margin) < float(
            gate_config["min_joint_limit_margin"]
        ):
            reasons.append("joint_limit_margin")
        high_dynamic = bool(context.get("high_dynamic", False))
        stable_boundary = bool(
            context.get("low_dynamic", False)
            or context.get("has_bridge", False)
            or str(context.get("segment_type") or "") in {"bridge", "recovery"}
        )
        if high_dynamic and not bool(context.get("has_bridge", False)):
            reasons.append("high_dynamic_boundary")

        prewarm_steps = max(0, int(self.handoff_config.get("prewarm_steps", 0)))
        prewarm = getattr(target, "prewarm", None)
        if callable(prewarm) and prewarm_steps > 0 and not reasons:
            prewarm_report = dict(
                prewarm(
                    state,
                    reference,
                    future_reference=future_reference,
                    steps=prewarm_steps,
                )
                or {}
            )
        else:
            prewarm_report = {
                "supported": prewarm_steps == 0,
                "steps": 0,
                "padding": "none" if prewarm_steps == 0 else "unavailable",
            }
        if prewarm_steps > 0 and not bool(prewarm_report.get("supported", False)):
            reasons.append("target_prewarm_unavailable")
        if prewarm_report.get("completed") is False:
            reasons.append("target_prewarm_failed")

        previous_getter = getattr(source, "get_canonical_action", None)
        previous_action = previous_getter() if callable(previous_getter) else None
        target_action = prewarm_report.get("canonical_action")
        action_compatible = bool(
            previous_action is not None
            and target_action is not None
            and str(previous_action.action_type) == "joint_position_target"
            and str(target_action.action_type) == "joint_position_target"
            and np.asarray(previous_action.values).shape == np.asarray(target_action.values).shape
        )
        disagreement = None
        ramp_steps_required = 0
        action_disagreement_controlled = False
        if action_compatible:
            disagreement = float(
                np.max(
                    np.abs(
                        np.asarray(previous_action.values, dtype=np.float32)
                        - np.asarray(target_action.values, dtype=np.float32)
                    ),
                    initial=0.0,
                )
            )
            max_disagreement = float(gate_config["max_action_disagreement"])
            delay_steps = 0
            max_ramp_steps = max(
                0, int(self.handoff_config.get("max_ramp_steps", 0))
            )
            max_target_delta = _finite_float(
                self.handoff_config.get("max_target_delta_per_step")
            )
            can_control_disagreement = bool(
                math.isfinite(disagreement)
                and disagreement > max_disagreement
                and max_ramp_steps > 0
                and max_target_delta is not None
                and max_target_delta > 0.0
            )
            if can_control_disagreement:
                ramp_steps_required = int(
                    math.ceil(disagreement / float(max_target_delta))
                )
                action_disagreement_controlled = (
                    ramp_steps_required <= max_ramp_steps
                )
            if (
                math.isfinite(disagreement)
                and disagreement > max_disagreement
                and callable(prewarm)
                and not action_disagreement_controlled
            ):
                delay_steps = max(0, int(self.handoff_config.get("max_delay_steps", 0)))
                if delay_steps > 0:
                    delayed_report = dict(
                        prewarm(
                            state,
                            reference,
                            future_reference=future_reference,
                            steps=prewarm_steps + delay_steps,
                        )
                        or {}
                    )
                    delayed_action = delayed_report.get("canonical_action")
                    if (
                        delayed_action is not None
                        and str(delayed_action.action_type) == "joint_position_target"
                        and np.asarray(delayed_action.values).shape
                        == np.asarray(previous_action.values).shape
                    ):
                        target_action = delayed_action
                        disagreement = float(
                            np.max(
                                np.abs(
                                    np.asarray(previous_action.values, dtype=np.float32)
                                    - np.asarray(target_action.values, dtype=np.float32)
                                ),
                                initial=0.0,
                            )
                        )
                        prewarm_report = delayed_report
            if not math.isfinite(disagreement):
                reasons.append("non_finite_action")
            elif disagreement > max_disagreement and not action_disagreement_controlled:
                reasons.append("action_disagreement")
        elif not stable_boundary:
            reasons.append("incompatible_action_semantics")
            delay_steps = 0
        else:
            delay_steps = 0

        return {
            "passed": not reasons,
            "reasons": reasons,
            "root_height": float(state.root_pos[2]),
            "root_tilt_rad": float(root_tilt),
            "root_angular_velocity": root_angular_velocity,
            "joint_limit_margin": joint_margin,
            "reference_valid": reference_valid,
            "high_dynamic": high_dynamic,
            "stable_boundary": stable_boundary,
            "prewarm_steps": int(prewarm_report.get("steps", 0) or 0),
            "switch_delay_steps": delay_steps,
            "ramp_steps_required": ramp_steps_required,
            "action_disagreement_controlled": action_disagreement_controlled,
            "prewarm_padding": prewarm_report.get("padding"),
            "action_semantics_compatible": action_compatible,
            "action_disagreement": disagreement,
            "previous_action": (
                np.asarray(previous_action.values, dtype=np.float32).tolist()
                if action_compatible
                else None
            ),
            "source_tracker": source_profile.name,
            "target_tracker": target_profile.name,
        }

    def track(self, reference: CanonicalReference, **kwargs: Any):
        context = dict(kwargs.pop("tracker_context", {}) or {})
        asset_id = str(context.get("asset_id") or "")
        action_id = str(context.get("action_id") or context.get("skill_name") or "")
        category = str(context.get("category") or "unknown").lower()
        segment_type = str(context.get("segment_type") or "skill")
        executed_fingerprint = str(context.get("content_fingerprint") or reference_fingerprint(reference))
        fingerprint = str(context.get("asset_reference_fingerprint") or executed_fingerprint)
        allowed = context.get("candidate_trackers")
        candidate_scores = self._candidate_scores(
            asset_id=asset_id,
            fingerprint=fingerprint,
            category=category,
            allowed_tracker_ids=allowed,
            allow_unclassified=bool(
                self.routing_config.get("autonomous", False)
                and segment_type in {"transition", "bridge", "recovery"}
            ),
        )
        preferred = str(context.get("preferred_tracker") or "")
        planned = str(
            context.get("planned_tracker")
            or (self.active_tracker_id if self.routing_config.get("autonomous", False) else "")
        )
        candidate_ids = {item["tracker_id"] for item in candidate_scores}
        # A directed pairwise experiment must execute the declared, preflighted
        # tracker even where its profile intentionally has no generic
        # ``unknown`` category prior.  This bypass is limited to the explicit
        # forced-pairwise context and records an uncertainty-1 score; normal
        # routing retains the profile-category eligibility filter below.
        if (
            planned
            and planned not in candidate_ids
            and self.routing_config["mode"] != "single"
            and not bool(self.routing_config.get("autonomous", False))
            and bool(context.get("forced_pairwise", False))
        ):
            preflight = getattr(self.factory, "preflight", None)
            resource_report = (
                dict(preflight(planned) or {}) if callable(preflight) else None
            )
            profile = self.registry.get(planned)
            if (
                profile.enabled
                and profile.status == "supported"
                and bool((resource_report or {}).get("available", False))
            ):
                candidate_scores = [
                    {
                        "profile": profile,
                        "tracker_id": profile.name,
                        "utility": -1_000_000.0,
                        "uncertainty": 1.0,
                        "source": "forced_pairwise_resource_preflight",
                        "trial_count": 0,
                        "success_lcb": 0.0,
                        "completion_score": 0.0,
                        "fall_rate": 1.0,
                        "tracking_error": 1_000_000.0,
                        "foot_slip": 1_000_000.0,
                        "joint_limit_violation": 1.0,
                        "stale_record": False,
                        "resource_preflight": resource_report,
                    }
                ]
                candidate_ids = {planned}
        if bool(self.routing_config.get("autonomous", False)) and planned and planned != self.active_tracker_id:
            admitted = self._autonomous_edge_allowed(
                self.active_tracker_id, planned,
                {"asset_id": context.get("source_asset_id"), "content_fingerprint": context.get("source_asset_fingerprint")},
                {"asset_id": context.get("target_asset_id"), "content_fingerprint": context.get("target_asset_fingerprint")},
            )
            if not admitted:
                return RunnerTrackResult(
                    success=False, num_frames=0,
                    failed_reason="autonomous_handoff_not_admitted",
                    diagnostics={"tracker_report": {
                        "attempts": [], "planned_tracker": planned, "executed_tracker": None,
                        "handoff_gate_result": "rejected", "failure_class": "handoff",
                    }},
                )
        if planned and planned not in candidate_ids:
            preflight = getattr(self.factory, "preflight", None)
            resource_report = (
                dict(preflight(planned) or {}) if callable(preflight) else None
            )
            return RunnerTrackResult(
                success=False,
                num_frames=0,
                failed_reason=f"planned_tracker_unavailable_or_ineligible:{planned}",
                diagnostics={
                    "tracker_report": {
                        "attempts": [],
                        "planned_tracker": planned,
                        "executed_tracker": None,
                        "category": category,
                        "asset_id": asset_id,
                        "content_fingerprint": fingerprint,
                        "executed_reference_fingerprint": executed_fingerprint,
                        "asset_reference_fingerprint": context.get("asset_reference_fingerprint"),
                        "resource_preflight": resource_report,
                        "execution_protocol": self.routing_config["execution_protocol"],
                    }
                },
            )
        if planned:
            candidate_scores.sort(key=lambda item: item["tracker_id"] != planned)
        elif preferred and preferred in candidate_ids:
            candidate_scores.sort(key=lambda item: item["tracker_id"] != preferred)
        if not candidate_scores:
            return RunnerTrackResult(
                success=False,
                num_frames=0,
                failed_reason=f"no_eligible_tracker:{category}",
                diagnostics={
                    "tracker_report": {
                        "attempts": [],
                        "category": category,
                        "asset_id": asset_id,
                        "content_fingerprint": fingerprint,
                        "execution_protocol": self.routing_config["execution_protocol"],
                    }
                },
            )

        initial_state = self.get_state()
        attempts = []
        last_result = None
        previous_tracker = self.active_tracker_id
        execution_protocol = str(self.routing_config["execution_protocol"])
        selected_scores = (
            candidate_scores[:1]
            if execution_protocol == "one_shot"
            else candidate_scores
        )
        handoff_report = {
            "switch_requested": False,
            "switch_executed": False,
            "switch_execution_started": False,
            "switch_completed": False,
            "switch_delay_steps": 0,
            "actual_delay_reference_frames": 0,
            "actual_delay_control_steps": 0,
            "actual_delay_executed": False,
            "source_delay": None,
            "prewarm_steps": 0,
            "handoff_gate_result": "not_requested",
            "action_disagreement": None,
            "ramp_steps": 0,
            "warm_start": {"committed": False, "history_steps": 0},
            "same_tracker_warm_start": {"committed": False, "history_steps": 0},
        }
        for score in selected_scores:
            profile = score["profile"]
            execution_started = False
            source_delay_result = None
            try:
                adapter = self.factory.create(profile.name)
                adapter.canonical_dof_order = reference.dof_order
                initialization = self._initializations.get(profile.name)
                if initialization is None:
                    initialization = adapter.initialize()
                    self._initializations[profile.name] = initialization
                # Preserve controller continuity when the route keeps the active
                # tracker.  Resetting the same GMT runner at every segment writes
                # back an equivalent qpos/qvel but also clears its last action,
                # PD target, proprioception history, contact history, and fall
                # streak.  A state reset is required only for a real tracker
                # switch or when retrying after an earlier candidate has already
                # advanced/modified its private runner state.
                continuing_active_tracker = (
                    profile.name == previous_tracker and not attempts
                )
                if not continuing_active_tracker:
                    adapter.reset(initial_state)
                track_kwargs = dict(kwargs)
                if continuing_active_tracker and bool(
                    self.handoff_config.get("same_tracker_warm_start", False)
                ):
                    previous_action = adapter.get_canonical_action()
                    if (
                        previous_action is not None
                        and str(previous_action.action_type) == "joint_position_target"
                    ):
                        values = np.asarray(previous_action.values, dtype=np.float32)
                        if values.shape in {(23,), (29,)} and np.all(np.isfinite(values)):
                            history_steps = max(
                                1,
                                int(
                                    self.handoff_config.get(
                                        "same_tracker_warm_start_history_steps",
                                        self.handoff_config.get(
                                            "warm_start_history_steps", 1
                                        ),
                                    )
                                    or 1
                                ),
                            )
                            track_kwargs["handoff_warm_start"] = {
                                "enabled": True,
                                "mode": "canonical_action_seed",
                                "previous_target": values,
                                "history_steps": history_steps,
                            }
                            handoff_report["same_tracker_warm_start"] = {
                                "committed": True,
                                "mode": "canonical_action_seed",
                                "history_steps": history_steps,
                            }
                if profile.name != previous_tracker and bool(
                    self.handoff_config.get("enabled", False)
                ):
                    handoff_report["switch_requested"] = True
                    source = self.factory.create(previous_tracker)
                    source_profile = self.registry.get(previous_tracker)
                    try:
                        gate = self._prewarm_and_gate(
                            source=source,
                            target=adapter,
                            source_profile=source_profile,
                            target_profile=profile,
                            state=initial_state,
                            reference=reference,
                            future_reference=track_kwargs.get("future_reference"),
                            context=context,
                        )
                    except Exception as exc:
                        gate = {
                            "passed": False,
                            "reasons": [
                                f"prewarm_error:{type(exc).__name__}: {exc}"
                            ],
                            "prewarm_steps": 0,
                            "switch_delay_steps": 0,
                            "action_disagreement": None,
                            "action_semantics_compatible": False,
                        }
                    handoff_report.update(
                        {
                            "prewarm_steps": gate["prewarm_steps"],
                            "switch_delay_steps": gate["switch_delay_steps"],
                            "action_disagreement": gate["action_disagreement"],
                            "handoff_gate": gate,
                            "handoff_gate_result": (
                                "passed" if gate["passed"] else "rejected"
                            ),
                        }
                    )
                    # An action disagreement may be exactly what a bounded
                    # source-side delay is intended to resolve.  It is safe to
                    # advance only when every *other* state/reference gate has
                    # passed, the action space is canonical-compatible, and
                    # the configured delay is positive.  The target is always
                    # re-gated from the actual delayed source state below.
                    delay_pending = bool(
                        not gate["passed"]
                        and bool(gate.get("action_semantics_compatible", False))
                        and int(gate.get("switch_delay_steps", 0) or 0) > 0
                        and set(gate.get("reasons") or []) == {"action_disagreement"}
                    )
                    if not gate["passed"] and not delay_pending:
                        attempts.append(
                            {
                                "tracker_id": score["tracker_id"],
                                "checkpoint": score["profile"].checkpoint,
                                "checkpoint_sha256": score["profile"].checkpoint_sha256,
                                "initialized": True,
                                "completed": False,
                                "fell": False,
                                "early_terminated": False,
                                "tracking_error_mean": None,
                                "foot_slip_mean_mps": None,
                                "joint_limit_violation_frame_ratio": None,
                                "failure_reason": "handoff_gate_rejected",
                                "failure_class": "handoff",
                                "real_playback": False,
                            }
                        )
                        if execution_protocol == "one_shot":
                            break
                        else:
                            continue
                    else:
                        if delay_pending:
                            handoff_report["handoff_gate_result"] = "source_delay_pending"
                        requested_delay = int(gate["switch_delay_steps"])
                        delay_reference_frames = self._delay_reference_frames(
                            reference, source_profile, requested_delay
                        )
                        handoff_report["actual_delay_reference_frames"] = (
                            delay_reference_frames
                        )
                        if requested_delay > 0 and delay_reference_frames == 0:
                            handoff_report.update(
                                {
                                    "handoff_gate_result": "rejected",
                                    "handoff_gate": {
                                        **gate,
                                        "passed": False,
                                        "reasons": [
                                            *list(gate.get("reasons") or []),
                                            "insufficient_reference_for_source_delay",
                                        ],
                                    },
                                }
                            )
                            attempts.append(
                                {
                                    "tracker_id": profile.name,
                                    "checkpoint": profile.checkpoint,
                                    "checkpoint_sha256": profile.checkpoint_sha256,
                                    "initialized": True,
                                    "completed": False,
                                    "fell": False,
                                    "early_terminated": False,
                                    "tracking_error_mean": None,
                                    "foot_slip_mean_mps": None,
                                    "joint_limit_violation_frame_ratio": None,
                                    "failure_reason": "insufficient_reference_for_source_delay",
                                    "failure_class": "handoff",
                                    "real_playback": False,
                                }
                            )
                            break
                        if delay_reference_frames:
                            prefix = reference.slice(0, delay_reference_frames + 1)
                            suffix = reference.slice(delay_reference_frames, None)
                            prefix_kwargs = dict(track_kwargs)
                            # The source physically executes the prefix while
                            # seeing the real continuation, not a fabricated
                            # terminal hold.
                            prefix_kwargs["future_reference"] = suffix
                            prefix_kwargs.pop("trajectory_output_path", None)
                            source_delay_result = source.track(prefix, **prefix_kwargs)
                            post_delay_state = source.get_state()
                            handoff_report.update(
                                {
                                    "actual_delay_executed": True,
                                    "actual_delay_control_steps": int(
                                        source_delay_result.num_frames
                                    ),
                                    "source_delay": {
                                        "source_tracker": previous_tracker,
                                        "requested_control_steps": requested_delay,
                                        "reference_frames": delay_reference_frames,
                                        "completed": bool(source_delay_result.success),
                                        "failure_reason": source_delay_result.failed_reason,
                                        "handoff_state": self._state_evidence(post_delay_state),
                                    },
                                }
                            )
                            if not source_delay_result.success:
                                last_result = source_delay_result
                                attempts.append(
                                    {
                                        "tracker_id": profile.name,
                                        "checkpoint": profile.checkpoint,
                                        "checkpoint_sha256": profile.checkpoint_sha256,
                                        "initialized": True,
                                        "completed": False,
                                        "fell": False,
                                        "early_terminated": True,
                                        "tracking_error_mean": getattr(
                                            source_delay_result.metrics, "maje", None
                                        ),
                                        "foot_slip_mean_mps": getattr(
                                            source_delay_result.metrics,
                                            "foot_sliding_mean_mps",
                                            None,
                                        ),
                                        "joint_limit_violation_frame_ratio": getattr(
                                            source_delay_result.metrics,
                                            "joint_limit_violation_frame_ratio",
                                            None,
                                        ),
                                        "failure_reason": (
                                            "source_delay_failed:"
                                            f"{source_delay_result.failed_reason}"
                                        ),
                                        "failure_class": "physical",
                                        "real_playback": bool(
                                            initialization.get("contract_verified")
                                        ),
                                    }
                                )
                                # The source has advanced in real physics; a
                                # retry from the old boundary would be false.
                                break
                            adapter.reset(post_delay_state)
                            try:
                                post_delay_gate = self._prewarm_and_gate(
                                    source=source,
                                    target=adapter,
                                    source_profile=source_profile,
                                    target_profile=profile,
                                    state=post_delay_state,
                                    reference=suffix,
                                    future_reference=track_kwargs.get("future_reference"),
                                    context=context,
                                )
                            except Exception as exc:
                                post_delay_gate = {
                                    "passed": False,
                                    "reasons": [
                                        f"post_delay_prewarm_error:{type(exc).__name__}: {exc}"
                                    ],
                                    "prewarm_steps": 0,
                                    "switch_delay_steps": 0,
                                    "action_disagreement": None,
                                    "action_semantics_compatible": False,
                                }
                            handoff_report["post_delay_handoff_gate"] = post_delay_gate
                            if not post_delay_gate["passed"]:
                                last_result = RunnerTrackResult(
                                    success=False,
                                    num_frames=int(source_delay_result.num_frames),
                                    failed_reason="handoff_gate_rejected_after_source_delay",
                                    metrics=source_delay_result.metrics,
                                    diagnostics=source_delay_result.diagnostics,
                                )
                                attempts.append(
                                    {
                                        "tracker_id": profile.name,
                                        "checkpoint": profile.checkpoint,
                                        "checkpoint_sha256": profile.checkpoint_sha256,
                                        "initialized": True,
                                        "completed": False,
                                        "fell": False,
                                        "early_terminated": False,
                                        "tracking_error_mean": getattr(
                                            source_delay_result.metrics, "maje", None
                                        ),
                                        "foot_slip_mean_mps": getattr(
                                            source_delay_result.metrics,
                                            "foot_sliding_mean_mps",
                                            None,
                                        ),
                                        "joint_limit_violation_frame_ratio": getattr(
                                            source_delay_result.metrics,
                                            "joint_limit_violation_frame_ratio",
                                            None,
                                        ),
                                        "failure_reason": "handoff_gate_rejected_after_source_delay",
                                        "failure_class": "handoff",
                                        "real_playback": False,
                                    }
                                )
                                break
                            gate = post_delay_gate
                            reference = suffix
                            handoff_report["handoff_gate_result"] = "passed_after_source_delay"
                        if gate["action_semantics_compatible"]:
                            warm_history_steps = max(
                                1,
                                int(
                                    self.handoff_config.get(
                                        "warm_start_history_steps",
                                        self.handoff_config.get("prewarm_steps", 1),
                                    )
                                    or 1
                                ),
                            )
                            track_kwargs["handoff_warm_start"] = {
                                "enabled": True,
                                "mode": "canonical_action_seed",
                                "previous_target": gate["previous_action"],
                                "history_steps": warm_history_steps,
                            }
                            handoff_report["warm_start"] = {
                                "committed": True,
                                "mode": "canonical_action_seed",
                                "history_steps": warm_history_steps,
                            }
                            track_kwargs["handoff_previous_target"] = gate[
                                "previous_action"
                            ]
                            ramp_steps = max(
                                int(self.handoff_config.get("ramp_steps", 0)),
                                int(gate.get("ramp_steps_required", 0) or 0),
                            )
                            track_kwargs["handoff_ramp_steps"] = ramp_steps
                            track_kwargs["handoff_ramp_schedule"] = str(
                                self.handoff_config.get("ramp_schedule", "smoothstep")
                            )
                            handoff_report["ramp_steps"] = ramp_steps
                            handoff_report["action_disagreement_controlled"] = bool(
                                gate.get("action_disagreement_controlled", False)
                            )
                        handoff_report["switch_execution_started"] = True
                execution_started = True
                result = adapter.track(reference, **track_kwargs)
                if source_delay_result is not None:
                    result = self._merge_delayed_results(source_delay_result, result)
                if profile.name != previous_tracker:
                    # A target can execute physically and subsequently fall.
                    # Preserve that fact separately from end-to-end completion.
                    handoff_report["switch_executed"] = True
                    handoff_report["switch_completed"] = bool(result.success)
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
                    "planned_tracker": planned or candidate_scores[0]["tracker_id"],
                    "executed_tracker": profile.name,
                }
                attempt["quality_admitted"] = tracker_attempt_admitted(attempt)
                attempt["admitted"] = attempt["quality_admitted"]
                attempts.append(attempt)
                matrix_update_error = None
                if (
                    attempt["real_playback"]
                    and execution_protocol != "one_shot"
                    and not self.matrix.read_only
                ):
                    try:
                        self.matrix.update(
                            asset_id=asset_id,
                            action_id=action_id,
                            fingerprint=fingerprint,
                            profile=profile,
                            report=attempt,
                        )
                    except (OSError, RuntimeError) as exc:
                        # ponytail: compatibility telemetry is best-effort; raw
                        # execution evidence remains authoritative.
                        matrix_update_error = f"{type(exc).__name__}: {exc}"
                last_result = result
                self.active_tracker_id = profile.name
                if (
                    attempt["admitted"]
                    or execution_protocol == "one_shot"
                    or source_delay_result is not None
                ):
                    diagnostics = dict(result.diagnostics or {})
                    diagnostics["tracker_report"] = {
                        **tracker_report,
                        "selected_tracker_id": profile.name,
                        "planned_tracker": planned or candidate_scores[0]["tracker_id"],
                        "executed_tracker": profile.name,
                        "previous_tracker": previous_tracker,
                        "selected_checkpoint": profile.checkpoint,
                        "attempts": attempts,
                        "category": category,
                        "segment_index": context.get("segment_index"),
                        "sequence_id": context.get("sequence_id"),
                        "segment_type": segment_type,
                        "action_id": action_id,
                        "asset_id": asset_id,
                        "content_fingerprint": fingerprint,
                        "executed_reference_fingerprint": executed_fingerprint,
                        "asset_reference_fingerprint": context.get("asset_reference_fingerprint"),
                        "source_asset_id": context.get("source_asset_id"),
                        "target_asset_id": context.get("target_asset_id"),
                        "boundary_state_distance": context.get(
                            "boundary_state_distance"
                        ),
                        "boundary_contact_mismatch": context.get(
                            "boundary_contact_mismatch"
                        ),
                        "handoff_cost": context.get("handoff_cost"),
                        "candidate_trackers": [
                            item["tracker_id"] for item in candidate_scores
                        ],
                        "candidate_scores": {
                            item["tracker_id"]: item["utility"]
                            for item in candidate_scores
                        },
                        "candidate_uncertainty": {
                            item["tracker_id"]: item["uncertainty"]
                            for item in candidate_scores
                        },
                        "execution_protocol": execution_protocol,
                        "fallback_count": max(0, len(attempts) - 1),
                        "failure_reason": result.failed_reason,
                        **handoff_report,
                        "matrix_update_error": matrix_update_error,
                    }
                    result.diagnostics = diagnostics
                    return result
            except Exception as exc:
                initialized = profile.name in self._initializations
                if profile.name != previous_tracker and not execution_started:
                    handoff_report.update(
                        {
                            "switch_requested": True,
                            "handoff_gate_result": "rejected",
                            "handoff_gate": {
                                "passed": False,
                                "reasons": [
                                    f"target_initialization_or_runtime_error:"
                                    f"{type(exc).__name__}: {exc}"
                                ],
                            },
                        }
                    )
                attempt = {
                    "tracker_id": profile.name,
                    "checkpoint": profile.checkpoint,
                    "checkpoint_sha256": profile.checkpoint_sha256,
                    "initialized": initialized,
                    "execution_started": execution_started,
                    "completed": False,
                    "fell": False,
                    "early_terminated": False,
                    "tracking_error_mean": None,
                    "foot_slip_mean_mps": None,
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "failure_class": _tracker_failure_class(exc),
                    "real_playback": False,
                }
                attempts.append(attempt)
                # A crashed isolated worker must not poison every later Skill.
                self.factory.release(profile.name)
                self._initializations.pop(profile.name, None)
                if execution_protocol == "one_shot":
                    break

        if last_result is None:
            failure_reason = (
                str(attempts[-1]["failure_reason"])
                if attempts
                else "all_trackers_failed_initialization"
            )
            last_result = RunnerTrackResult(
                success=False,
                num_frames=0,
                failed_reason=failure_reason,
            )
        last_result.success = False
        last_result.failed_reason = last_result.failed_reason or "all_trackers_failed"
        diagnostics = dict(last_result.diagnostics or {})
        diagnostics["tracker_report"] = {
            "selected_tracker_id": None,
            "planned_tracker": planned or candidate_scores[0]["tracker_id"],
            "executed_tracker": None,
            "previous_tracker": previous_tracker,
            "attempts": attempts,
            "category": category,
            "segment_index": context.get("segment_index"),
            "sequence_id": context.get("sequence_id"),
            "segment_type": segment_type,
            "action_id": action_id,
            "asset_id": asset_id,
            "content_fingerprint": fingerprint,
            "executed_reference_fingerprint": executed_fingerprint,
            "asset_reference_fingerprint": context.get("asset_reference_fingerprint"),
            "boundary_state_distance": context.get("boundary_state_distance"),
            "boundary_contact_mismatch": context.get(
                "boundary_contact_mismatch"
            ),
            "handoff_cost": context.get("handoff_cost"),
            "candidate_trackers": [item["tracker_id"] for item in candidate_scores],
            "candidate_scores": {
                item["tracker_id"]: item["utility"] for item in candidate_scores
            },
            "candidate_uncertainty": {
                item["tracker_id"]: item["uncertainty"] for item in candidate_scores
            },
            "execution_protocol": execution_protocol,
            "fallback_count": max(0, len(attempts) - 1),
            **handoff_report,
            "failure_reason": last_result.failed_reason,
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
                dof_vel=np.zeros_like(reference_frames.dof_pos[0], dtype=np.float32),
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
