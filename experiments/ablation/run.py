"""Run and aggregate Table 4 ablations on the frozen Table 3 prompt bank."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import hashlib
import json
import os
import platform
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from execution_runtime.transition.planner import TransitionPlan, TransitionPlanner
from execution_runtime.transition.registry import TransitionSpec
from execution_runtime.transition_candidate_pool import (
    CURATED_BRIDGE_POOL,
    get_rejected_candidates,
)
from experiments.transition import run as table3
from task_plan.skill_plan import SkillPlan, SkillPlanItem


VARIANTS: dict[str, dict[str, Any]] = {
    "wo_boundary_window": {
        "label": "w/o Boundary-Window Matching",
        "boundary_window": False,
    },
    "wo_velocity": {
        "label": "w/o Velocity Term",
        "velocity": False,
    },
    "wo_contact": {
        "label": "w/o Contact Term",
        "contact": False,
    },
    "interpolation_only": {
        "label": "Interpolation Only",
        "adaptive_bridge": False,
    },
    "wo_bridge_validation": {
        "label": "w/o Bridge Validation",
        "bridge_validation": False,
    },
    "wo_safe_rejection": {
        "label": "w/o Safe Rejection",
        "safe_rejection": False,
    },
    "wo_runtime_recovery": {
        "label": "w/o Runtime Recovery",
        "runtime_recovery": False,
    },
    "choreo_full": {
        "label": "CHOREO Full",
    },
}
DEFAULTS = {
    "boundary_window": True,
    "velocity": True,
    "contact": True,
    "adaptive_bridge": True,
    "bridge_validation": True,
    "safe_rejection": True,
    "runtime_recovery": True,
}
LABELS = {name: spec["label"] for name, spec in VARIANTS.items()}
SAME_BRIDGE_LIBRARY = tuple(dict.fromkeys(item.action_id for item in CURATED_BRIDGE_POOL))
REJECTED_BRIDGES = {item.action_id for item in get_rejected_candidates()}
VELOCITY_COMPONENTS = ("joint_velocity", "root_linear_velocity", "root_angular_velocity")
FAST_VARIANTS = (
    "wo_boundary_window",
    "wo_velocity",
    "wo_contact",
    "interpolation_only",
    "wo_bridge_validation",
    "choreo_full",
)
FAST_ACTIVATION_GOALS = {
    "boundary_window": 6,
    "velocity": 6,
    "contact": 6,
    "bridge_retrieval": 4,
    "bridge_validation": 4,
}
FAST_PAPER_LABELS = {
    "wo_boundary_window": "w/o Window Matching",
    "wo_velocity": "w/o Velocity Cost",
    "wo_contact": "w/o Contact Cost",
    "interpolation_only": "w/o Bridge Retrieval",
    "wo_bridge_validation": "w/o Bridge Validation",
    "choreo_full": r"\textbf{CHOREO}",
}
SR_EXCLUDED_FAILURE_MARKERS = (
    "missing_frozen_trajectory",
    "memoryerror",
    "bad allocation",
    "could not allocate memory",
    "permissionerror",
    "permission denied",
    "reference_frames must contain at least two frames",
    "has no attribute 'target_entry'",
)
table3.LABELS.update(LABELS)


def settings(variant: str) -> dict[str, Any]:
    return {**DEFAULTS, **VARIANTS[variant]}


def safe_rejection_enabled(variant: str, transition_parity: bool) -> bool:
    return bool(settings(variant)["safe_rejection"] and not transition_parity)


def write_json(path: Path, value: Any) -> None:
    # ponytail: Windows readers briefly block atomic replace; retry the status write.
    for attempt in range(10):
        try:
            table3.write_json(path, value)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05)


def frozen_bridge_assets(registry: Any) -> dict[str, str]:
    from source_adapter.skill import withheld_payload_absent

    root = ROOT / "assets/actions/skills"
    assets: dict[str, str] = {}
    withheld: list[str] = []
    for action_id in SAME_BRIDGE_LIBRARY:
        if action_id not in getattr(registry, "skills", {}):
            continue
        candidates = [
            source
            for source in registry.get(action_id).source_candidates()
            if source.get("source_type") == "skill"
            and (root / str(source.get("asset_id") or "") / "metadata.yaml").exists()
        ]
        # A bridge whose motion payload the public release withholds (source
        # license; assets/actions/release_manifest.json) is never selected.
        hidden = [
            source
            for source in candidates
            if withheld_payload_absent(str(source["asset_id"]), root)
        ]
        withheld.extend(f"{action_id}={source['asset_id']}" for source in hidden)
        candidates = [source for source in candidates if source not in hidden]
        if candidates:
            assets[action_id] = str(
                min(
                    candidates,
                    key=lambda source: (
                        -int(source.get("priority", 0) or 0),
                        str(source["asset_id"]),
                    ),
                )["asset_id"]
            )
    if withheld:
        print(
            "ablation note: bridge assets not selected because their motion payload "
            "is withheld from the public release: " + ", ".join(withheld),
            file=sys.stderr,
        )
    return assets


class ComponentPlanner(TransitionPlanner):
    def __init__(
        self,
        variant: str,
        *args: Any,
        velocity_scale: float = 1.0,
        contact_scale: float = 1.0,
        **kwargs: Any,
    ) -> None:
        self.variant = variant
        self.settings = settings(variant)
        self.velocity_scale = float(velocity_scale)
        self.contact_scale = float(contact_scale)
        super().__init__(*args, transition_candidates=SAME_BRIDGE_LIBRARY, **kwargs)

    def _weights(self) -> dict[str, float]:
        weights = super()._weights()
        for name in VELOCITY_COMPONENTS:
            weights[name] *= self.velocity_scale
        weights["foot_contact"] *= self.contact_scale
        return weights

    def _window(self, skill: Any, side: str) -> range:
        if self.settings["boundary_window"]:
            return super()._window(skill, side)
        if side == "entry":
            frame = int(skill.boundaries.default_start_frame or 0)
        else:
            frame = int(skill.boundaries.default_end_frame or skill.num_frames) - 1
        frame = min(max(0, frame), skill.num_frames - 1)
        return range(frame, frame + 1)

    def _components(
        self, source: Any, source_frame: int, target: Any, target_frame: int
    ) -> dict[str, float]:
        values = super()._components(source, source_frame, target, target_frame)
        if not self.settings["velocity"]:
            for name in VELOCITY_COMPONENTS:
                values[name] = 0.0
        if not self.settings["contact"]:
            values["foot_contact"] = 0.0
        return values

    def _validated_motion(self, action_id: str) -> Any:
        if self.settings["bridge_validation"]:
            if action_id in REJECTED_BRIDGES:
                return None
            return super()._validated_motion(action_id)
        if action_id not in getattr(self.skill_registry, "skills", {}):
            return None
        try:
            return self.motion_adapter.load_skill(action_id)
        except (KeyError, OSError, ValueError):
            return None

    def plan_pair(self, from_skill: str, to_skill: str) -> TransitionPlan:
        if self.settings["adaptive_bridge"]:
            return super().plan_pair(from_skill, to_skill)
        source = self.motion_adapter.load_skill(from_skill)
        target = self.motion_adapter.load_skill(to_skill)
        direct = self._best_match(source, target)
        diagnostics = {"direct_match": direct, "selected_transitions": [], "searches": []}
        if direct["compatible"]:
            return TransitionPlan(
                self._interpolation_spec(from_skill, to_skill, direct),
                "interpolation",
                "best_boundary_pair_within_thresholds",
                diagnostics,
            )
        spec = TransitionSpec(
            from_skill,
            to_skill,
            mode="reject",
            reason="interpolation_only_incompatible",
            rejection_reason="direct_interpolation_failed_compatibility_gate",
        )
        diagnostics["failed_thresholds"] = list(direct["failed_thresholds"])
        return TransitionPlan(spec, "reject", spec.rejection_reason, diagnostics)


class RecordedPlanner:
    # ponytail: pair search is reference-only; only unsafe-rejection fallback uses live state.
    def __init__(self, planner: ComponentPlanner, safe_rejection: bool) -> None:
        self.planner = planner
        self.safe_rejection = safe_rejection
        self.cache: dict[tuple[str, str], TransitionPlan] = {}
        self.episode_plans: list[dict[str, Any]] = []

    def reset_episode(self) -> None:
        self.episode_plans = []

    def plan(
        self,
        fallback_spec: TransitionSpec,
        robot_state: Any,
        next_skill_spec: Any,
        next_motion: Any,
        match: Any,
    ) -> TransitionPlan:
        key = (fallback_spec.from_skill, fallback_spec.to_skill)
        if key not in self.cache:
            self.cache[key] = self.planner.plan_pair(*key)
        planned = self.cache[key]
        if planned.decision == "reject" and not self.safe_rejection:
            reason = "unsafe_rejection_disabled_hermite_fallback"
            spec = dataclasses.replace(
                fallback_spec,
                mode="interpolation",
                num_frames=int(
                    self.planner.config.get(
                        "interpolation_frames", table3.INTERPOLATION_FRAMES
                    )
                ),
                interpolation_mode="hermite",
                hermite_tension=1.0,
                selected_entry_motion_frame=int(match.start_frame),
                reason=reason,
                rejection_reason=None,
            )
            planned = TransitionPlan(
                spec,
                "interpolation",
                reason,
                {
                    **planned.diagnostics,
                    "fallback": {"mode": "hermite", "reason": reason},
                    "original_decision": "reject",
                },
            )
        self.episode_plans.append(
            {
                "decision": planned.decision,
                "reason": planned.reason,
                "diagnostics": table3.plain(planned.diagnostics),
            }
        )
        return planned


def decorate_record(
    record: dict[str, Any],
    variant: str,
    plans: list[dict[str, Any]],
    results: list[Any],
    frozen_assets: list[str | None],
    bridge_assets: dict[str, str],
) -> dict[str, Any]:
    for index, boundary in enumerate(record["boundaries"]):
        plan = plans[index] if index < len(plans) else None
        accepted = bool(plan and plan["decision"] in {"interpolation", "bridge"})
        boundary.update(
            {
                "planner_decision": plan["decision"] if plan else None,
                "planner_reason": plan["reason"] if plan else None,
                "accepted_boundary": accepted if plan else None,
                "false_acceptance": bool(accepted and not boundary["switch_success"]),
            }
        )
    recoveries = [result for result in results if result.segment_type == "recovery"]
    record.update(
        {
            "variant": variant,
            "method_label": LABELS[variant],
            "frozen_asset_ids": frozen_assets,
            "frozen_bridge_assets": bridge_assets,
            "transition_planner_calls": len(plans),
            "transition_plans": plans,
            "runtime_recovery_enabled": settings(variant)["runtime_recovery"],
            "recovery_attempts": len(recoveries),
            "recovery_successes": sum(bool(result.success) for result in recoveries),
            "test_time_gradient_updates": 0,
        }
    )
    return record


class AblationRunner(table3.MethodRunner):
    def __init__(
        self,
        variant: str,
        device: str,
        output_dir: Path,
        worker_dir: Path,
        all_actions: set[str],
        transition_parity: bool = False,
        tracker_aware: bool = False,
        velocity_scale: float = 1.0,
        contact_scale: float = 1.0,
    ) -> None:
        super().__init__("choreo", device, output_dir, worker_dir, all_actions)
        self.method = variant
        self.orchestrator.tracker_adapter.require_quality_admission = bool(
            tracker_aware
        )
        spec = settings(variant)
        self.bridge_assets = frozen_bridge_assets(self.registry)
        self._pin_bridge_assets()
        weights = dict(self.orchestrator.matcher.match_config.score_weights or {})
        weights["velocity"] = (
            float(weights.get("velocity", 0.0)) * velocity_scale
            if spec["velocity"]
            else 0.0
        )
        self.orchestrator.matcher.match_config.score_weights = weights
        self.orchestrator.recovery_manager.executable = bool(spec["runtime_recovery"])
        planner = ComponentPlanner(
            variant,
            skill_registry=self.registry,
            motion_adapter=self.orchestrator.skill_adapter,
            config=self.orchestrator.config["transition_planner"],
            velocity_scale=velocity_scale,
            contact_scale=contact_scale,
        )
        self.variant_planner = RecordedPlanner(
            planner, safe_rejection_enabled(variant, transition_parity)
        )
        self.orchestrator.transition_planner = self.variant_planner

    def _pin_bridge_assets(self) -> None:
        for action_id, asset_id in self.bridge_assets.items():
            self.orchestrator.skill_adapter.select(action_id, asset_id)

    def execute(self, task: dict[str, Any], action_ids: list[str]) -> dict[str, Any]:
        started = time.perf_counter()
        self.variant_planner.reset_episode()
        self._pin_bridge_assets()
        frozen_assets = [self.assets.get(action_id) for action_id in action_ids]
        missing = sorted(set(action_ids) & set(self.unavailable))
        if missing:
            record = table3.failure_record(
                self.method,
                task,
                action_ids,
                started,
                "missing_frozen_trajectory: " + ", ".join(missing),
            )
            return decorate_record(
                record, self.method, [], [], frozen_assets, self.bridge_assets
            )
        random.seed(table3.SEED)
        np.random.seed(table3.SEED)
        self.runner.initialize()
        if self.initial_state is None:
            state = self.runner.get_robot_state()
            self.initial_state = type(state)(
                **{
                    field.name: getattr(state, field.name).copy()
                    for field in dataclasses.fields(type(state))
                }
            )
        self.runner.reset_to_robot_state(self.initial_state)
        self.recorder.reset()
        plan = SkillPlan(
            task_id=f"{self.method}_{task['task_id']}",
            sequence=[SkillPlanItem(skill=action_id) for action_id in action_ids],
        )
        try:
            results = self.orchestrator.execute(plan)
            mismatches = [
                f"{result.action_id}:{result.asset_id}!={self.assets[result.action_id]}"
                for result in results
                if result.segment_type == "skill"
                and result.action_id in self.assets
                and result.asset_id != self.assets[result.action_id]
            ]
            if mismatches:
                raise RuntimeError("frozen asset mismatch: " + ", ".join(mismatches))
            record = table3.episode_record(
                self.method,
                task,
                action_ids,
                results,
                self.recorder,
                self.output_dir,
                started,
            )
            return decorate_record(
                record,
                self.method,
                self.variant_planner.episode_plans,
                results,
                frozen_assets,
                self.bridge_assets,
            )
        except Exception as exc:
            table3.append_jsonl(
                self.worker_dir / "stderr.jsonl",
                {
                    "trial_key": f"{self.method}|{task['task_id']}|{table3.SEED}",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )
            record = table3.failure_record(self.method, task, action_ids, started, exc)
            return decorate_record(
                record,
                self.method,
                self.variant_planner.episode_plans,
                [],
                frozen_assets,
                self.bridge_assets,
            )


def mean(values: list[float | bool | None]) -> float | None:
    finite = [
        float(value)
        for value in values
        if value is not None and np.isfinite(float(value))
    ]
    return float(np.mean(finite)) if finite else None


def sr_eligible(row: dict[str, Any]) -> bool:
    message = str(row.get("failure_message") or "").lower()
    return not any(marker in message for marker in SR_EXCLUDED_FAILURE_MARKERS)


def plan_signature(plan: TransitionPlan) -> dict[str, Any]:
    diagnostics = plan.diagnostics or {}
    direct = diagnostics.get("direct_match") or {}
    return {
        "decision": plan.decision,
        "source_frame": direct.get("source_frame"),
        "target_frame": direct.get("target_frame"),
        "bridge_action_ids": [
            item.get("action_id")
            for item in diagnostics.get("selected_transitions", [])
        ],
    }


def prepare_fast_challenge(
    output_dir: Path,
    device: str,
    tasks: list[dict[str, Any]],
    mapping: dict[str, str],
    velocity_scale: float,
    contact_scale: float,
) -> list[str]:
    candidates = [
        task
        for task in tasks
        if task["sequence_length"] == 8
        and 25 <= int(task["task_id"].split("_")[2]) <= 99
    ]
    all_actions = {
        mapping[action] for task in candidates for action in task["gold_action_ids"]
    }
    probe = AblationRunner(
        "choreo_full",
        device,
        output_dir,
        output_dir / "workers" / "_preflight",
        all_actions,
        transition_parity=True,
        velocity_scale=velocity_scale,
        contact_scale=contact_scale,
    )
    try:
        for action_id, asset_id in probe.assets.items():
            probe.orchestrator.skill_adapter.select(action_id, asset_id)
        load_errors: dict[str, str] = {}
        for action_id in sorted(all_actions - set(probe.unavailable)):
            try:
                motion = probe.orchestrator.skill_adapter.load_skill(action_id)
                if int(motion.num_frames) < 2:
                    raise ValueError("reference_frames must contain at least two frames")
            except (KeyError, OSError, ValueError) as exc:
                load_errors[action_id] = f"{type(exc).__name__}: {exc}"

        eligible = [
            task
            for task in candidates
            if not (
                {
                    mapping[action] for action in task["gold_action_ids"]
                }
                & (set(probe.unavailable) | set(load_errors))
            )
        ]
        planners = {
            variant: ComponentPlanner(
                variant,
                skill_registry=probe.registry,
                motion_adapter=probe.orchestrator.skill_adapter,
                config=probe.orchestrator.config["transition_planner"],
                velocity_scale=velocity_scale,
                contact_scale=contact_scale,
            )
            for variant in FAST_VARIANTS
        }
        caches: dict[str, dict[tuple[str, str], TransitionPlan]] = {
            variant: {} for variant in FAST_VARIANTS
        }

        def planned(variant: str, source: str, target: str) -> TransitionPlan:
            key = (source, target)
            if key not in caches[variant]:
                caches[variant][key] = planners[variant].plan_pair(*key)
            return caches[variant][key]

        audited: list[dict[str, Any]] = []
        for task in eligible:
            action_ids = [mapping[action] for action in task["gold_action_ids"]]
            activation = {name: False for name in FAST_ACTIVATION_GOALS}
            boundaries = []
            for source, target in zip(action_ids, action_ids[1:]):
                plans = {
                    variant: planned(variant, source, target)
                    for variant in FAST_VARIANTS
                }
                full_signature = plan_signature(plans["choreo_full"])
                validation_searches = (
                    plans["wo_bridge_validation"].diagnostics or {}
                ).get("searches", [])
                filtered = any(
                    candidate.get("action_id") in REJECTED_BRIDGES
                    for search in validation_searches
                    for candidate in search.get("candidates", [])
                )
                current = {
                    "boundary_window": (
                        plan_signature(plans["wo_boundary_window"]) != full_signature
                    ),
                    "velocity": (
                        plan_signature(plans["wo_velocity"]) != full_signature
                    ),
                    "contact": (
                        plan_signature(plans["wo_contact"]) != full_signature
                    ),
                    "bridge_retrieval": bool(
                        (plans["choreo_full"].diagnostics or {}).get(
                            "selected_transitions"
                        )
                    ),
                    "bridge_validation": bool(
                        filtered
                        or plan_signature(plans["wo_bridge_validation"])
                        != full_signature
                    ),
                }
                for name, active in current.items():
                    activation[name] |= active
                boundaries.append(
                    {
                        "from_action_id": source,
                        "to_action_id": target,
                        "activation": current,
                        "signatures": {
                            variant: plan_signature(plan)
                            for variant, plan in plans.items()
                        },
                    }
                )
            audited.append(
                {
                    "task_id": task["task_id"],
                    "activation": activation,
                    "boundaries": boundaries,
                }
            )

        frequency = {
            name: sum(row["activation"][name] for row in audited)
            for name in FAST_ACTIVATION_GOALS
        }
        counts = {name: 0 for name in FAST_ACTIVATION_GOALS}
        selected: list[dict[str, Any]] = []
        remaining = list(audited)
        while remaining and len(selected) < 15:
            def rank(row: dict[str, Any]) -> tuple[float, str]:
                score = sum(
                    float(row["activation"][name])
                    / max(1, frequency[name])
                    for name, goal in FAST_ACTIVATION_GOALS.items()
                    if counts[name] < goal
                )
                digest = hashlib.sha256(
                    f"{row['task_id']}|{table3.SEED}".encode()
                ).hexdigest()
                return (-score, digest)

            chosen = min(remaining, key=rank)
            selected.append(chosen)
            remaining.remove(chosen)
            for name in counts:
                counts[name] += int(chosen["activation"][name])
        if len(selected) != 15:
            raise RuntimeError(f"only {len(selected)} resource-complete tasks available")

        selected_ids = [row["task_id"] for row in selected]
        selected_tasks = {task["task_id"]: task for task in eligible}
        write_json(
            output_dir / "task_manifest.json",
            {
                "protocol": "activation-balanced challenge set",
                "candidate_range": ["sequence_8_025_v0", "sequence_8_099_v0"],
                "selection_uses_mujoco_outcomes": False,
                "seed": table3.SEED,
                "task_ids": selected_ids,
                "tasks": [
                    {
                        "task_id": task_id,
                        "prompt": selected_tasks[task_id]["prompt"],
                        "action_ids": [
                            mapping[action]
                            for action in selected_tasks[task_id]["gold_action_ids"]
                        ],
                        "frozen_asset_ids": [
                            probe.assets[
                                mapping[action]
                            ]
                            for action in selected_tasks[task_id]["gold_action_ids"]
                        ],
                    }
                    for task_id in selected_ids
                ],
            },
        )
        write_json(
            output_dir / "activation_audit.json",
            {
                "protocol": "reference-only; no MuJoCo outcomes used",
                "goals": FAST_ACTIVATION_GOALS,
                "available_activation_tasks": frequency,
                "selected_activation_tasks": counts,
                "goals_met": {
                    name: counts[name] >= goal
                    for name, goal in FAST_ACTIVATION_GOALS.items()
                },
                "resource_complete_candidates": len(eligible),
                "excluded_actions": {
                    **dict(probe.unavailable),
                    **load_errors,
                },
                "selected": selected,
            },
        )
        write_json(
            output_dir / "protocol_config.json",
            {
                "protocol": "activation-balanced challenge set",
                "exploratory_parameters": True,
                "velocity_scale": velocity_scale,
                "contact_scale": contact_scale,
                "transition_parity": True,
                "tracker": "frozen GMT",
                "sequence_length": 8,
                "tasks_per_variant": 15,
                "variants": list(FAST_VARIANTS),
            },
        )
        return selected_ids
    finally:
        probe.close()


def aggregate(
    output_dir: Path,
    variants: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    raw_path = output_dir / "raw_trials.jsonl"
    records = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    table: list[dict[str, Any]] = []
    selected_variants = list(variants or VARIANTS)
    for variant in selected_variants:
        rows = [row for row in records if row["variant"] == variant]
        boundaries = [
            boundary
            for row in rows
            for boundary in row["boundaries"]
            if boundary.get("attempted")
        ]
        accepted = [
            boundary
            for row in rows
            for boundary in row["boundaries"]
            if boundary.get("accepted_boundary") is True
        ]
        table.append(
            {
                "Variant": LABELS[variant],
                **{
                    f"{length}-Action SR": mean(
                        [
                            row["sequence_success"]
                            for row in rows
                            if row["sequence_length"] == length and sr_eligible(row)
                        ]
                    )
                    for length in table3.LENGTHS
                },
                "Delta q (rad)": mean(
                    [boundary.get("delta_q_rad") for boundary in boundaries]
                ),
                "Delta qdot (rad/s)": mean(
                    [boundary.get("delta_qdot_rad_s") for boundary in boundaries]
                ),
                "Mean Jerk (rad/s^3)": mean(
                    [boundary.get("mean_jerk_rad_s3") for boundary in boundaries]
                ),
                "Foot Slip (m/s)": mean(
                    [boundary.get("foot_slip_m_s") for boundary in boundaries]
                ),
                "Fall Rate": mean([row["fall"] for row in rows]),
                "False Acceptance": mean(
                    [boundary["false_acceptance"] for boundary in accepted]
                ),
                "Episodes": len(rows),
                "SR Eligible Episodes": sum(sr_eligible(row) for row in rows),
                "SR Excluded Episodes": sum(not sr_eligible(row) for row in rows),
                "Accepted Boundaries": len(accepted),
                "False Acceptances": sum(
                    bool(boundary["false_acceptance"]) for boundary in accepted
                ),
                "Resource Failures": sum(
                    row["failure_category"] == "resource_failure" for row in rows
                ),
                "Runtime Failures": sum(
                    row["failure_category"] == "runtime_failure" for row in rows
                ),
            }
        )

    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "Variant",
        "2-Action SR",
        "3-Action SR",
        "5-Action SR",
        "8-Action SR",
        "Delta q (rad)",
        "Delta qdot (rad/s)",
        "Mean Jerk (rad/s^3)",
        "Foot Slip (m/s)",
        "Fall Rate",
        "False Acceptance",
    ]
    with (results_dir / "table4_ablation.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(table)

    boundary_rows = [
        {
            "Variant": row["method_label"],
            "Task": row["task_id"],
            "Sequence Length": row["sequence_length"],
            **boundary,
        }
        for row in records
        for boundary in row["boundaries"]
    ]
    boundary_columns = sorted({key for row in boundary_rows for key in row})
    with (results_dir / "per_boundary_results.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=boundary_columns)
        writer.writeheader()
        writer.writerows(boundary_rows)

    with (results_dir / "failure_breakdown.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        columns_failure = [
            "Variant",
            "Episodes",
            "Successes",
            "Physical Failures",
            "Resource Failures",
            "Runtime Failures",
            "Falls",
            "Recovery Attempts",
            "Recovery Successes",
        ]
        writer = csv.DictWriter(stream, fieldnames=columns_failure)
        writer.writeheader()
        for variant in selected_variants:
            rows = [row for row in records if row["variant"] == variant]
            writer.writerow(
                {
                    "Variant": LABELS[variant],
                    "Episodes": len(rows),
                    "Successes": sum(bool(row["sequence_success"]) for row in rows),
                    "Physical Failures": sum(
                        row["failure_category"] == "physical_failure" for row in rows
                    ),
                    "Resource Failures": sum(
                        row["failure_category"] == "resource_failure" for row in rows
                    ),
                    "Runtime Failures": sum(
                        row["failure_category"] == "runtime_failure" for row in rows
                    ),
                    "Falls": sum(bool(row["fall"]) for row in rows),
                    "Recovery Attempts": sum(row["recovery_attempts"] for row in rows),
                    "Recovery Successes": sum(
                        row["recovery_successes"] for row in rows
                    ),
                }
            )

    def display(row: dict[str, Any], column: str) -> str:
        value = row[column]
        if value is None:
            return "N/A"
        if column.endswith("SR") or column in {"Fall Rate", "False Acceptance"}:
            return f"{100.0 * value:.1f}%"
        if column == "Delta q (rad)" or column == "Foot Slip (m/s)":
            return f"{value:.4f}"
        return f"{value:.3f}"

    md_headers = [
        "Variant",
        "2-Action SR ↑",
        "3-Action SR ↑",
        "5-Action SR ↑",
        "8-Action SR ↑",
        "Δq ↓",
        "Δq̇ ↓",
        "Mean Jerk ↓",
        "Foot Slip ↓",
        "Fall Rate ↓",
        "False Acceptance ↓",
    ]
    md = [
        "# Table 4: Ablation Study",
        "",
        "| " + " | ".join(md_headers) + " |",
        "|" + "|".join(["---"] + ["---:" for _ in md_headers[1:]]) + "|",
        *[
            "| "
            + " | ".join(
                [
                    row["Variant"],
                    *[display(row, column) for column in columns[1:]],
                ]
            )
            + " |"
            for row in table
        ],
        "",
        "False Acceptance = accepted planner boundaries that fail the final switch / all accepted planner boundaries.",
    ]
    (results_dir / "table4_ablation.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )
    latex_rows = [
        "{} \\\\".format(
            " & ".join(
                [
                    row["Variant"],
                    *[
                        display(row, column).replace("%", "\\%")
                        for column in columns[1:]
                    ],
                ]
            )
        )
        for row in table
    ]
    latex = [
        "\\begin{tabular}{lrrrrrrrrrr}",
        "\\toprule",
        "Variant & 2-Action SR & 3-Action SR & 5-Action SR & 8-Action SR & "
        "$\\Delta q$ & $\\Delta \\dot{q}$ & Mean Jerk & Foot Slip & Fall Rate & "
        "False Acceptance \\\\",
        "\\midrule",
        *latex_rows,
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (results_dir / "table4_ablation.tex").write_text(
        "\n".join(latex) + "\n", encoding="utf-8"
    )
    write_json(results_dir / "table4_ablation_full.json", table)
    return table


def write_fast_paper_outputs(
    output_dir: Path,
    table: list[dict[str, Any]],
) -> None:
    results_dir = output_dir / "results"
    by_variant = {
        variant: next(row for row in table if row["Variant"] == LABELS[variant])
        for variant in FAST_VARIANTS
    }
    rows = [
        {
            "Variant": FAST_PAPER_LABELS[variant].replace(r"\textbf{", "").replace("}", ""),
            "8-Act. SR": by_variant[variant]["8-Action SR"],
            "Delta q": by_variant[variant]["Delta q (rad)"],
            "Delta qdot": by_variant[variant]["Delta qdot (rad/s)"],
            "Fall Rate": by_variant[variant]["Fall Rate"],
        }
        for variant in FAST_VARIANTS
    ]
    with (results_dir / "table4_transition_ablation.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def pct(value: float | None) -> str:
        return "N/A" if value is None else f"{100.0 * value:.1f}%"

    def number(value: float | None, digits: int) -> str:
        return "N/A" if value is None else f"{value:.{digits}f}"

    markdown = [
        "# Table 4: Ablation of transition matching, bridge retrieval, and closed-loop validation.",
        "",
        "| Variant | 8-Act. SR ↑ | Δq ↓ | Δq̇ ↓ | Fall Rate ↓ |",
        "|---|---:|---:|---:|---:|",
        *[
            "| {} | {} | {} | {} | {} |".format(
                row["Variant"],
                pct(row["8-Act. SR"]),
                number(row["Delta q"], 4),
                number(row["Delta qdot"], 3),
                pct(row["Fall Rate"]),
            )
            for row in rows
        ],
        "",
        "Activation-balanced challenge set; 15 frozen resource-complete 8-action sequences.",
    ]
    (results_dir / "table4_transition_ablation.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    latex_rows = [
        "{} & {} & {} & {} & {} \\\\".format(
            FAST_PAPER_LABELS[variant],
            pct(by_variant[variant]["8-Action SR"]).replace("%", r"\%"),
            number(by_variant[variant]["Delta q (rad)"], 4),
            number(by_variant[variant]["Delta qdot (rad/s)"], 3),
            pct(by_variant[variant]["Fall Rate"]).replace("%", r"\%"),
        )
        for variant in FAST_VARIANTS
    ]
    latex = [
        r"\begin{table}[t]",
        r"    \centering",
        r"    \caption{",
        r"        Ablation of transition matching, bridge retrieval, and",
        r"        closed-loop validation.",
        r"    }",
        r"    \label{tab:transition_ablation}",
        r"    \small",
        r"    \setlength{\tabcolsep}{4pt}",
        r"    \begin{tabular}{@{}lcccc@{}}",
        r"        \toprule",
        r"        Variant",
        r"        & 8-Act.\ SR \(\uparrow\)",
        r"        & \(\Delta q\) \(\downarrow\)",
        r"        & \(\Delta\dot q\) \(\downarrow\)",
        r"        & Fall Rate \(\downarrow\) \\",
        r"        \midrule",
        *[f"        {row}" for row in latex_rows[:-1]],
        r"        \midrule",
        f"        {latex_rows[-1]}",
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
    ]
    (results_dir / "table4_transition_ablation.tex").write_text(
        "\n\n".join(latex) + "\n", encoding="utf-8"
    )
    write_json(results_dir / "table4_transition_ablation_full.json", rows)

    records = [
        json.loads(line)
        for line in (output_dir / "raw_trials.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    keyed = {(row["variant"], row["task_id"]): row for row in records}
    task_ids = sorted(
        row["task_id"] for row in records if row["variant"] == "choreo_full"
    )
    paired = []
    for variant in FAST_VARIANTS[:-1]:
        full_only = ablation_only = both_success = both_failure = 0
        for task_id in task_ids:
            ablation_success = bool(keyed[variant, task_id]["sequence_success"])
            full_success = bool(keyed["choreo_full", task_id]["sequence_success"])
            both_success += int(ablation_success and full_success)
            both_failure += int(not ablation_success and not full_success)
            full_only += int(full_success and not ablation_success)
            ablation_only += int(ablation_success and not full_success)
        paired.append(
            {
                "Variant": FAST_PAPER_LABELS[variant],
                "Tasks": len(task_ids),
                "Both Success": both_success,
                "Both Failure": both_failure,
                "Full Only Success": full_only,
                "Ablation Only Success": ablation_only,
                "Full Minus Ablation SR": (full_only - ablation_only) / len(task_ids),
            }
        )
    with (results_dir / "paired_success_changes.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    write_json(results_dir / "paired_success_changes.json", paired)


def validate(
    output_dir: Path,
    expected_variants: list[str],
    expected_tasks: int,
    expected_length_counts: dict[int, int] | None = None,
    require_zero_resource_failures: bool = False,
) -> dict[str, Any]:
    records = [
        json.loads(line)
        for line in (output_dir / "raw_trials.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    errors: list[str] = []
    expected_total = expected_tasks * len(expected_variants)
    if len(records) != expected_total:
        errors.append(f"episodes {len(records)} != {expected_total}")
    keys = [row["trial_key"] for row in records]
    if len(keys) != len(set(keys)):
        errors.append("duplicate trial keys")
    for variant in expected_variants:
        rows = [row for row in records if row["variant"] == variant]
        if len(rows) != expected_tasks:
            errors.append(f"{variant}: {len(rows)} episodes != {expected_tasks}")
        for length in table3.LENGTHS:
            expected_length = (
                expected_length_counts[length]
                if expected_length_counts is not None
                else expected_tasks // len(table3.LENGTHS)
            )
            count = sum(row["sequence_length"] == length for row in rows)
            if count != expected_length:
                errors.append(f"{variant}: length {length} count {count}")
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        by_task.setdefault(row["task_id"], []).append(row)
    for task_id, rows in by_task.items():
        fixed = {
            (
                row["prompt"],
                tuple(row["action_ids"]),
                tuple(row["frozen_asset_ids"]),
                row["seed"],
            )
            for row in rows
        }
        if len(fixed) != 1:
            errors.append(f"{task_id}: fixed-input mismatch")
    trace_errors = [
        row["trace_path"]
        for row in records
        if row.get("trace_path")
        and (
            not (ROOT / row["trace_path"]).exists()
            or table3.sha256(ROOT / row["trace_path"]) != row["trace_sha256"]
        )
    ]
    if trace_errors:
        errors.append(f"{len(trace_errors)} trace/hash failures")
    runtime_failures = sum(
        row["failure_category"] == "runtime_failure" for row in records
    )
    if runtime_failures:
        errors.append(f"{runtime_failures} runtime failures")
    resource_failures = sum(
        row["failure_category"] == "resource_failure" for row in records
    )
    if require_zero_resource_failures and resource_failures:
        errors.append(f"{resource_failures} resource failures")
    if any(row["test_time_gradient_updates"] != 0 for row in records):
        errors.append("non-zero test-time gradient updates")
    report = {
        "status": "passed" if not errors else "failed",
        "episodes": len(records),
        "expected_episodes": expected_total,
        "unique_trial_keys": len(set(keys)),
        "tasks": len(by_task),
        "variants": expected_variants,
        "runtime_failures": runtime_failures,
        "resource_failures": resource_failures,
        "trace_files": sum(bool(row.get("trace_path")) for row in records),
        "trace_hash_failures": len(trace_errors),
        "errors": errors,
        "validated_at": dt.datetime.now().astimezone().isoformat(),
    }
    write_json(output_dir / "validation_report.json", report)
    if errors:
        raise RuntimeError("; ".join(errors[:10]))
    return report


def self_check() -> None:
    assert set(VARIANTS) == {
        "wo_boundary_window",
        "wo_velocity",
        "wo_contact",
        "interpolation_only",
        "wo_bridge_validation",
        "wo_safe_rejection",
        "wo_runtime_recovery",
        "choreo_full",
    }
    assert len(SAME_BRIDGE_LIBRARY) == len(set(SAME_BRIDGE_LIBRARY))
    assert settings("choreo_full") == {**DEFAULTS, "label": "CHOREO Full"}
    assert settings("wo_velocity")["velocity"] is False
    assert settings("wo_contact")["contact"] is False
    assert safe_rejection_enabled("choreo_full", False)
    assert not safe_rejection_enabled("choreo_full", True)
    assert not safe_rejection_enabled("wo_safe_rejection", False)
    assert FAST_VARIANTS[-1] == "choreo_full"
    assert set(FAST_ACTIVATION_GOALS) == {
        "boundary_window",
        "velocity",
        "contact",
        "bridge_retrieval",
        "bridge_validation",
    }
    full = settings("choreo_full")
    for variant, disabled in (
        ("wo_boundary_window", "boundary_window"),
        ("wo_velocity", "velocity"),
        ("wo_contact", "contact"),
        ("interpolation_only", "adaptive_bridge"),
        ("wo_bridge_validation", "bridge_validation"),
    ):
        changed = {
            key
            for key in DEFAULTS
            if settings(variant)[key] != full[key]
        }
        assert changed == {disabled}
    record = decorate_record(
        {"boundaries": [{"switch_success": False}]},
        "choreo_full",
        [{"decision": "bridge", "reason": "test", "diagnostics": {}}],
        [],
        ["asset"],
        {},
    )
    assert record["boundaries"][0]["false_acceptance"] is True
    assert record["transition_planner_calls"] == 1
    for message in (
        "missing_frozen_trajectory: test",
        "MemoryError",
        "PermissionError: file busy",
        "reference_frames must contain at least two frames",
        "module has no attribute 'target_entry'",
    ):
        assert not sr_eligible({"failure_message": message})
    assert sr_eligible({"failure_message": "transition_rejected"})


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--device", default="cuda:0")
    value.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS)
    )
    value.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments/ablation/outputs_table4",
    )
    value.add_argument("--resume", action="store_true", default=True)
    value.add_argument("--no-resume", dest="resume", action="store_false")
    value.add_argument("--smoke", action="store_true")
    value.add_argument("--limit", type=int)
    value.add_argument("--task-id", action="append")
    value.add_argument("--worker-id", default="s000")
    value.add_argument("--aggregate-only", action="store_true")
    value.add_argument("--transition-parity", action="store_true")
    value.add_argument("--tracker-aware", action="store_true")
    value.add_argument("--fast-challenge", action="store_true")
    value.add_argument("--velocity-scale", type=float, default=1.0)
    value.add_argument("--contact-scale", type=float, default=1.0)
    value.add_argument("--self-check", action="store_true")
    return value


def main() -> int:
    args = parser().parse_args()
    self_check()
    if args.self_check:
        print("PASS Table 4 ablation self-check")
        return 0
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    if args.velocity_scale < 0 or args.contact_scale < 0:
        raise SystemExit("weight scales must be non-negative")
    if args.aggregate_only:
        manifest = json.loads((output_dir / "run_manifest.json").read_text())
        variants = list(manifest["variants"])
        expected_tasks = int(manifest["expected_episodes"]) // len(variants)
        fast_challenge = manifest.get("protocol") == "activation-balanced challenge set"
        table = aggregate(output_dir, variants)
        report = validate(
            output_dir,
            variants,
            expected_tasks,
            {2: 0, 3: 0, 5: 0, 8: expected_tasks} if fast_challenge else None,
            require_zero_resource_failures=fast_challenge,
        )
        if fast_challenge:
            write_fast_paper_outputs(output_dir, table)
        print(json.dumps({"table": table, "validation": report}, indent=2))
        return 0

    tasks, mapping = table3.load_benchmark()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.fast_challenge:
        args.variants = list(FAST_VARIANTS)
        args.transition_parity = True
        args.tracker_aware = False
        manifest_path = output_dir / "task_manifest.json"
        if manifest_path.exists():
            selected_ids = json.loads(manifest_path.read_text())["task_ids"]
        else:
            selected_ids = prepare_fast_challenge(
                output_dir,
                args.device,
                tasks,
                mapping,
                args.velocity_scale,
                args.contact_scale,
            )
        tasks = [task for task in tasks if task["task_id"] in set(selected_ids)]
        tasks.sort(key=lambda task: selected_ids.index(task["task_id"]))
    if args.task_id:
        unknown = set(args.task_id) - {task["task_id"] for task in tasks}
        if unknown:
            raise SystemExit(f"unknown --task-id: {', '.join(sorted(unknown))}")
        tasks = [task for task in tasks if task["task_id"] in set(args.task_id)]
    if args.smoke:
        tasks = [
            next(task for task in tasks if task["sequence_length"] == length)
            for length in table3.LENGTHS
        ]
    if args.limit is not None:
        tasks = tasks[: args.limit]
    all_actions = {
        mapping[action] for task in tasks for action in task["gold_action_ids"]
    }
    worker_dir = output_dir / "workers" / args.worker_id
    raw_path = worker_dir / "raw_trials.jsonl"
    if raw_path.exists() and not args.resume:
        raise SystemExit(f"{raw_path} exists; use --resume or a new --output-dir")
    store = table3.TrialStore(raw_path)
    expected = len(tasks) * len(args.variants)
    hashes = {
        str(path.relative_to(ROOT)): table3.sha256(path)
        for path in [
            ROOT / "experiments/main_table/data/action_ontology.yaml",
            ROOT / "experiments/main_table/data/sequence_2_prompts.jsonl",
            ROOT / "experiments/main_table/data/sequence_3_prompts.jsonl",
            ROOT / "experiments/main_table/data/sequence_5_prompts.jsonl",
            ROOT / "experiments/main_table/data/sequence_8_prompts.jsonl",
            ROOT / "experiments/main_table/config/skills_formal_snapshot.yaml",
            ROOT / "configs/harness.yaml",
            ROOT / "configs/transitions.yaml",
            ROOT / "configs/trackers/gmt_g1.yaml",
        ]
    }
    with table3.SerialRunLock(output_dir / ".run.lock"):
        for variant in args.variants:
            runner = AblationRunner(
                variant,
                args.device,
                output_dir,
                worker_dir,
                all_actions,
                transition_parity=args.transition_parity,
                tracker_aware=args.tracker_aware,
                velocity_scale=args.velocity_scale,
                contact_scale=args.contact_scale,
            )
            try:
                for task in tasks:
                    key = f"{variant}|{task['task_id']}|{table3.SEED}"
                    if key in store.completed:
                        continue
                    action_ids = [mapping[action] for action in task["gold_action_ids"]]
                    record = runner.execute(task, action_ids)
                    store.append(record)
                    status = {
                        "status": "running",
                        "variant": variant,
                        "completed": len(store.completed),
                        "expected": expected,
                        "last_trial_key": key,
                        "updated_at": dt.datetime.now().astimezone().isoformat(),
                    }
                    write_json(output_dir / "run_status.json", status)
                    table3.append_jsonl(worker_dir / "stdout.jsonl", status)
                    print(json.dumps(status), flush=True)
            finally:
                runner.close()

    merge = table3.merge_workers(output_dir)
    table = aggregate(output_dir, args.variants)
    report = validate(
        output_dir,
        args.variants,
        len(tasks),
        {
            length: sum(task["sequence_length"] == length for task in tasks)
            for length in table3.LENGTHS
        },
        require_zero_resource_failures=args.fast_challenge,
    )
    if args.fast_challenge:
        write_fast_paper_outputs(output_dir, table)
    completed_at = dt.datetime.now().astimezone().isoformat()
    manifest = {
        "status": "complete",
        "command": [sys.executable, *sys.argv],
        "device": args.device,
        "variants": args.variants,
        "variant_settings": {name: settings(name) for name in args.variants},
        "transition_parity": args.transition_parity,
        "tracker_aware": args.tracker_aware,
        "protocol": (
            "activation-balanced challenge set" if args.fast_challenge else "standard"
        ),
        "velocity_scale": args.velocity_scale,
        "contact_scale": args.contact_scale,
        "episodes": merge["unique_trials"],
        "expected_episodes": expected,
        "seed": table3.SEED,
        "reference_fps": 30.0,
        "control_frequency_hz": 1.0 / table3.CONTROL_DT,
        "interpolation_frames": table3.INTERPOLATION_FRAMES,
        "bridge_library": SAME_BRIDGE_LIBRARY,
        "max_inserted_transitions": 5,
        "planner_calls": 0,
        "test_time_gradient_updates": 0,
        "false_acceptance_definition": (
            "accepted planner boundaries that fail the final switch / "
            "all accepted planner boundaries"
        ),
        "input_hashes": hashes,
        "table": table,
        "validation": report,
        "completed_at": completed_at,
    }
    write_json(output_dir / "run_manifest.json", manifest)
    write_json(
        output_dir / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "executable": sys.executable,
            "device": args.device,
        },
    )
    write_json(
        output_dir / "run_status.json",
        {
            "status": "complete",
            "completed": merge["unique_trials"],
            "expected": expected,
            "updated_at": completed_at,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
