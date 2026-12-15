"""Tracker-assignment study arithmetic; no policy loading or simulation."""
from itertools import combinations
from collections import Counter
import hashlib
import json
import math
import random

import numpy as np

from execution_runtime.validation.transition_metrics import tracking_errors


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:8], "big")


def random_assignment(compatible, seed):
    """One frozen draw per asset, independent of rollout/physics seeds."""
    result = {}
    for asset, trackers in sorted(compatible.items()):
        choices = sorted(set(trackers))
        if not choices:
            raise ValueError(f"No compatible tracker for {asset}")
        result[asset] = random.Random(stable_seed(seed, asset)).choice(choices)
    return result


def assignment_stability(groups):
    if len(groups) < 2 or not groups[0]:
        raise ValueError("Need at least two nonempty complete assignment groups")
    assets = set(groups[0])
    if any(set(group) != assets for group in groups):
        raise ValueError("Assignment groups must cover identical assets")
    values = [100 * sum(a[k] is not None and a[k] == b[k] for k in assets) / len(assets)
              for a, b in combinations(groups, 2)]
    return {"mean_percent": sum(values) / len(values), "pairwise_percent": values,
            "skills": len(assets), "pairs": len(values),
            "unassigned_per_group": [sum(v is None for v in group.values()) for group in groups]}


def sequence_assignment_stability(groups, sequence_ids, trackers):
    """Outline metric: modal Tracker frequency in ten independent assignments.

    Missing decisions remain missing; repeated rejection is not a stable Tracker.
    The older pairwise, per-skill metric above remains available for archived runs.
    """
    sequences, candidates = set(sequence_ids), set(trackers)
    if (len(groups) != 10 or not sequences or not candidates
            or any(set(group) != sequences for group in groups)):
        raise ValueError("Need ten assignment groups covering the same planned sequences")
    per_sequence, unassigned = {}, 0
    for sequence in sorted(sequences):
        choices = [group[sequence] for group in groups]
        if any(choice is not None and choice not in candidates for choice in choices):
            raise ValueError("Assignment contains an unknown Tracker")
        counts = Counter(choice for choice in choices if choice is not None)
        missing = choices.count(None)
        unassigned += missing
        per_sequence[sequence] = {"counts": dict(counts), "unassigned": missing,
                                  "mode_percent": 100 * max(counts.values()) / 10 if not missing else None}
    return {"status": "incomplete" if unassigned else "complete", "sequences": len(sequences),
            "assignment_repetitions": 10, "unassigned_decisions": unassigned,
            "mean_percent": None if unassigned else _mean([v["mode_percent"] for v in per_sequence.values()]),
            "per_sequence": per_sequence}


def sequence_assignment_quality(rows, assignments, trackers, seeds):
    """Regret and exact Top-1 ties from independent complete-sequence tests.

    Each row uses sequence_id, tracker_id, seed, status and boolean success.
    Only status='completed' means an observed outcome (including failed trials).
    Blocked/not-evaluated records cannot establish the actual best Tracker.
    """
    candidates, repetitions = tuple(trackers), tuple(seeds)
    if (not assignments or not candidates or not repetitions or len(set(candidates)) != len(candidates)
            or len(set(repetitions)) != len(repetitions)
            or any(t is not None and t not in candidates for t in assignments.values())):
        raise ValueError("Invalid planned sequence/Tracker/seed population")
    indexed = {}
    for row in rows:
        key = row["sequence_id"], row["tracker_id"], row["seed"]
        if key in indexed:
            raise ValueError(f"Duplicate independent test: {key}")
        if key[0] not in assignments or key[1] not in candidates or key[2] not in repetitions:
            raise ValueError(f"Independent test outside the frozen plan: {key}")
        if row["status"] == "completed" and type(row.get("success")) is not bool:
            raise ValueError("Completed independent tests require a boolean success")
        indexed[key] = row
    per_sequence = {}
    for sequence, chosen in sorted(assignments.items()):
        counts = {}
        for tracker in candidates:
            group = [indexed.get((sequence, tracker, seed)) for seed in repetitions]
            complete = all(r is not None and r["status"] == "completed" for r in group)
            counts[tracker] = sum(r["success"] for r in group) if complete else None
        complete = chosen is not None and all(n is not None for n in counts.values())
        best = max(counts.values()) if complete else None
        per_sequence[sequence] = {"success_counts": counts, "planned_per_tracker": len(repetitions),
                                  "assigned_tracker": chosen, "status": "complete" if complete else "incomplete",
                                  "regret_pp": 100 * (best-counts[chosen]) / len(repetitions) if complete else None,
                                  "top1_hit": counts[chosen] == best if complete else None,
                                  "best_trackers": sorted(t for t, n in counts.items() if n == best) if complete else None}
    complete = all(v["status"] == "complete" for v in per_sequence.values())
    planned = len(assignments) * len(candidates) * len(repetitions)
    return {"status": "complete" if complete else "incomplete", "planned_trials": planned,
            "recorded_trials": len(indexed), "missing_trials": planned-len(indexed),
            "mean_regret_pp": _mean([v["regret_pp"] for v in per_sequence.values()]) if complete else None,
            "top1_hit_percent": 100 * _mean([v["top1_hit"] for v in per_sequence.values()]) if complete else None,
            "per_sequence": per_sequence}


def body_tracking(executed, reference, dt, root_index=0):
    executed, reference = np.asarray(executed, dtype=float), np.asarray(reference, dtype=float)
    if (executed.shape != reference.shape or executed.ndim != 3 or
            executed.shape[-1] != 3 or executed.shape[0] < 1 or
            executed.shape[1] < 2 or not 0 <= root_index < executed.shape[1] or
            not math.isfinite(dt) or dt <= 0 or
            not np.isfinite(executed).all() or not np.isfinite(reference).all()):
        raise ValueError("Need finite matching [T,J+root,3] body positions and positive dt")
    # The root defines the origin; it is not a zero-error member of J.
    keep = [j for j in range(executed.shape[1]) if j != root_index]
    actual = (executed-executed[:, root_index:root_index+1])[:, keep]
    target = (reference-reference[:, root_index:root_index+1])[:, keep]
    position, velocity = tracking_errors(actual, target, dt)
    return {"mpjpe_m": float(position.mean()), "e_max_m": float(position.max()),
            "velocity_error_mps": float(velocity.mean()) if len(velocity) else None,
            "frames": len(position), "velocity_frames": len(velocity)}


def summarize(rows, planned):
    if planned <= 0 or len(rows) > planned:
        raise ValueError("Invalid planned denominator")
    keys = [r["trial_key"] for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate trial records")
    errors = [r["metrics"] for r in rows if r.get("metrics", {}).get("mpjpe_m") is not None]
    failure_counts = {}
    for row in rows:
        if not row["success"]:
            category = row.get("failure_category") or "runtime"
            failure_counts[category] = failure_counts.get(category, 0)+1
    return {"planned": planned, "recorded": len(rows), "missing": planned-len(rows),
            "complete": len(rows) == planned,
            "ssr_percent": 100*sum(r["success"] for r in rows)/planned,
            "fall_rate_percent": 100*sum(r["fall"] for r in rows)/planned,
            "failure_counts": failure_counts,
            "tracking_episodes": len(errors),
            "mpjpe_m": sum(m["mpjpe_m"] for m in errors)/len(errors) if errors else None,
            "velocity_error_mps": _mean([m["velocity_error_mps"] for m in errors
                                          if m.get("velocity_error_mps") is not None]),
            "tracking_scope": "episode mean over observed prefixes, including failed trials; missing metrics excluded and counted"}


def _mean(values):
    return sum(values)/len(values) if values else None


def fall_evidence(root_height, torso_tilt_rad, illegal_contact, *, min_height=.20, max_tilt_deg=120.):
    """One shared per-control-frame definition, including observed failure prefixes."""
    heights = np.asarray(root_height, dtype=float)
    tilts = np.asarray(torso_tilt_rad, dtype=float)
    contacts = np.asarray(illegal_contact, dtype=bool)
    if heights.shape != tilts.shape or heights.shape != contacts.shape:
        raise ValueError("Fall channels must have identical shapes")
    nonfinite = not (np.isfinite(heights).all() and np.isfinite(tilts).all())
    low = heights < min_height
    tilted = tilts > np.deg2rad(max_tilt_deg)
    return {"fall": bool(np.any(low | tilted | contacts)), "nonfinite": nonfinite,
            "low_height_frames": int(low.sum()), "excess_tilt_frames": int(tilted.sum()),
            "illegal_contact_frames": int(contacts.sum()), "observed_frames": len(heights)}
