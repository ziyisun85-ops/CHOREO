"""Skill-level selection, bounded validation, and admitted frozen routing."""
import math
import numpy as np

from execution_runtime.tracker.registry import TrackerRouter
from execution_runtime.canonical import CanonicalRobotState


class AssignmentRejected(ValueError):
    """An intended assignment is infeasible, not an infrastructure failure."""


def rank_skill_trackers(records, rule="success_then_tracking"):
    """Rank the same admitted pool; missing errors never become perfect scores."""
    eligible = []
    for tracker, record in records.items():
        n, successes = record.get("runs", 0), record.get("admitted_runs", 0)
        if not record.get("compatible", True) or n <= 0 or successes <= 0:
            continue
        if not 0 <= successes <= n:
            raise ValueError("Invalid validation success count")
        errors = [record.get(k) for k in ("mpjpe_m", "velocity_error_mps")]
        if any(v is None or not math.isfinite(v) or v < 0 for v in errors):
            continue
        eligible.append({"tracker_id": tracker, "success_rate": successes/n,
                         "mpjpe_m": errors[0], "velocity_error_mps": errors[1],
                         "utility": record.get("utility")})
    if rule == "success_then_tracking":
        order = lambda r: (-r["success_rate"], r["mpjpe_m"], r["velocity_error_mps"], r["tracker_id"])
    elif rule == "runtime_utility":
        eligible = [r for r in eligible if r["utility"] is not None and math.isfinite(r["utility"])]
        order = lambda r: (-r["utility"], r["tracker_id"])
    else:
        raise ValueError(f"Unknown assignment rule: {rule}")
    return sorted(eligible, key=order)


def summarize_skill_validation(rows):
    if not rows or any(r.get("phase") != "validation" for r in rows):
        raise ValueError("Selection requires nonempty independent validation rows")
    metrics = [r.get("selection_metrics",r.get("metrics",{})) for r in rows]
    def mean(field):
        values = [m[field] for m in metrics if m.get(field) is not None and math.isfinite(m[field])]
        return sum(values)/len(values) if values else None
    admitted = sum(bool(r["success"]) for r in rows)
    return {"runs":len(rows), "completed_runs":sum(r["completed"] for r in rows),
            "admitted_runs":admitted, "quality_runs":admitted,
            "completion_rate":sum(r["completed"] for r in rows)/len(rows),
            "fall_rate":sum(r["fall"] for r in rows)/len(rows),
            "mpjpe_m":mean("mpjpe_m"), "velocity_error_mps":mean("velocity_error_mps"),
            "compatible":admitted > 0, "status":"passed" if admitted else "failed"}


class FixedTrackerValidationAdapter:
    """Explicit SkillMotion–Tracker validation, without opening production routing.

    Candidates may collect physical evidence through the normal Harness. This
    adapter never switches, retries, promotes profiles, or updates admission DBs.
    """
    def __init__(self, native, *, purpose, initial_reference=None):
        if purpose != "offline_skill_validation":
            raise ValueError("Candidate execution requires explicit offline validation scope")
        self.native = native
        self.active_tracker_id = native.spec.name
        self.spec = native.spec
        self.initial_reference = initial_reference
        native.canonical_dof_order = "g1_29"

    def __getattr__(self, name):
        return getattr(self.native, name)

    def initialize(self):
        report = getattr(self.native,"_initialization",None)
        if report is None:
            report = self.native.initialize()
        if self.initial_reference is not None:
            self.reset_to_reference_frame(self.initial_reference)
        return report

    def reset_to_reference_frame(self, frames):
        from execution_runtime.canonical import CanonicalReference
        ref = CanonicalReference.from_reference_frames(frames).with_joint_order("g1_29")
        quat = np.asarray(ref.root_rot[0])
        self.native.reset(CanonicalRobotState(
            root_pos=np.asarray(ref.root_pos[0]).copy(), root_quat=quat[[3,0,1,2]],
            dof_pos=np.asarray(ref.dof_pos[0]).copy(), root_lin_vel=np.zeros(3),
            root_ang_vel=np.zeros(3), dof_vel=np.zeros(29), dof_order="g1_29"))

    def track(self, reference, **kwargs):
        planned = (kwargs.pop("tracker_context", None) or {}).get("planned_tracker")
        if planned and planned != self.active_tracker_id:
            raise AssignmentRejected("Offline validation cannot switch Tracker")
        return self.native.track(reference, **kwargs)


class SkillAssignmentRouter(TrackerRouter):
    def __init__(self, *args, assignments, **kwargs):
        super().__init__(*args, **kwargs)
        self.assignments = dict(assignments)

    def _candidate_scores(self, *, asset_id, fingerprint, category,
                          allowed_tracker_ids=None, allow_unclassified=False):
        chosen = self.assignments.get(asset_id)
        record = self.matrix.records(asset_id,fingerprint).get(chosen) or {}
        if chosen and record.get("status") == "passed" and record.get("runs",0) > 0:
            # Exact validated evidence can resolve an unlabeled asset; a name
            # heuristic alone cannot establish or remove this compatibility.
            allow_unclassified = True
        return super()._candidate_scores(asset_id=asset_id,fingerprint=fingerprint,
            category=category,allowed_tracker_ids=allowed_tracker_ids,
            allow_unclassified=allow_unclassified)

    def plan_sequence(self, segments):
        segments = [dict(s) for s in segments]
        constrained = []
        for segment in segments:
            tracker = self.assignments[segment["asset_id"]]
            if tracker is None:
                raise AssignmentRejected(f"No compatible validated Tracker: {segment['asset_id']}")
            constrained.append({**segment, "candidate_trackers": [tracker]})
        if self.routing_config.get("autonomous"):
            for source, target in zip(constrained, constrained[1:]):
                previous = self.assignments[source["asset_id"]]
                current = self.assignments[target["asset_id"]]
                if not self._autonomous_edge_allowed(previous, current, source, target):
                    raise AssignmentRejected(f"Directed handoff not admitted: {previous} -> {current}")
        # Keep asset/checkpoint evidence, directed-edge checks, live handoff gates
        # and one-shot execution in the shared implementation.
        plan = super().plan_sequence(constrained)
        plan["assignment_mode"] = "frozen_skill_assignment"
        return plan
