"""Evidence-guided, instruction-level tracker assignment (paper Sec. 3.2, Eq. (2)).

For an instruction whose actions resolve to assets ``a_1..a_m``:

    K_a       = { k : s_ak >= 1 }                      (eligible for asset a)
    K(a_1:m)  = intersection_i K_{a_i}
    k*        = argmin_{k in K(a_1:m)} ( -p_k , eps_k )   (lexicographic)

``p_k = sum_i s_aik / sum_i n_aik`` is validation success pooled over the
assets and ``eps_k`` is the mean of the per-asset validation MPJPE
(averaged over all rollouts, failed ones included).  Ties left by Eq. (2) are
broken by the mean velocity error and then by ascending tracker identifier
(App. C).  All criteria are compared exactly; pooled success is compared as a
rational number.  If no tracker is eligible for every asset the instruction is
rejected.  One tracker then runs the whole instruction; no tracker or source
policy is updated.

Evidence file schema (``schema: choreo_tracker_assignment_evidence``)::

    {
      "schema": "choreo_tracker_assignment_evidence",
      "schema_version": 1,
      "trackers": ["hact_g1", ...],
      "assets": {
        "<asset_id>": {
          "<tracker_id>": {"runs": 3, "successes": 2,
                            "mpjpe_m": 0.041, "velocity_error_mps": 0.27},
          ...
        }
      }
    }
"""
from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Mapping, Optional

EVIDENCE_SCHEMA = "choreo_tracker_assignment_evidence"
RULE_ID = "choreo_eq2_pooled_success_then_mpjpe"


class AssignmentEvidenceError(ValueError):
    """The evidence file is malformed."""


def _finite(value) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def eligible(record: Optional[Mapping]) -> bool:
    """k in K_a  <=>  s_ak >= 1 (Sec. 3.2)."""
    return bool(record) and int(record.get("successes", 0)) >= 1


class AssignmentEvidence:
    """Read-only per-(asset, tracker) validation evidence."""

    def __init__(self, assets: Mapping[str, Mapping[str, Mapping]], trackers: Iterable[str],
                 *, source: Optional[str] = None, sha256: Optional[str] = None):
        self.assets = {str(a): {str(t): dict(r) for t, r in row.items()} for a, row in assets.items()}
        self.trackers = sorted(str(t) for t in trackers)
        self.source = source
        self.sha256 = sha256
        for asset, row in self.assets.items():
            for tracker, record in row.items():
                runs, successes = int(record.get("runs", 0)), int(record.get("successes", -1))
                if runs <= 0 or not 0 <= successes <= runs:
                    raise AssignmentEvidenceError(f"invalid counts for {asset}/{tracker}: {successes}/{runs}")

    @classmethod
    def from_file(cls, path: str | Path) -> "AssignmentEvidence":
        path = Path(path)
        raw = path.read_bytes()
        data = json.loads(raw)
        if data.get("schema") != EVIDENCE_SCHEMA:
            raise AssignmentEvidenceError(f"{path}: not a {EVIDENCE_SCHEMA} file")
        return cls(data["assets"], data["trackers"], source=str(path),
                   sha256=hashlib.sha256(raw).hexdigest())

    def record(self, asset_id: str, tracker_id: str) -> Optional[dict]:
        return self.assets.get(str(asset_id), {}).get(str(tracker_id))

    def eligible_trackers(self, asset_id: str) -> list[str]:
        return sorted(t for t in self.trackers if eligible(self.record(asset_id, t)))


def assign_instruction(asset_ids: Iterable[str], evidence: AssignmentEvidence,
                       trackers: Optional[Iterable[str]] = None) -> dict:
    """Apply Eq. (2) to one instruction. Returns pick, pool, scores and the deciding criterion."""
    ids = [str(a) for a in asset_ids]
    candidates = sorted(str(t) for t in (trackers if trackers is not None else evidence.trackers))
    if not ids:
        raise ValueError("an instruction needs at least one asset")
    scores = {}
    for tracker in candidates:
        records = [evidence.record(a, tracker) for a in ids]
        if not all(eligible(r) for r in records):
            continue  # K(a_1:m) = intersection of K_a
        mpjpe = [_finite(r.get("mpjpe_m")) for r in records]
        velocity = [_finite(r.get("velocity_error_mps")) for r in records]
        if any(v is None for v in mpjpe + velocity):
            continue  # a candidate without finite precision evidence cannot be ranked
        successes = sum(int(r["successes"]) for r in records)
        runs = sum(int(r["runs"]) for r in records)
        # Plain left-to-right sum (not fsum) so exact ties match the frozen
        # implementation bit for bit.
        scores[tracker] = {
            "successes": successes,
            "runs": runs,
            "pooled_success": Fraction(successes, runs),
            "mpjpe_m": sum(mpjpe) / len(mpjpe),
            "velocity_error_mps": sum(velocity) / len(velocity),
        }
    pool = sorted(scores)
    result = {"rule": RULE_ID, "asset_ids": ids, "pool": pool, "tracker": None,
              "deciding_criterion": None,
              "scores": {t: {**s, "pooled_success": float(s["pooled_success"])} for t, s in scores.items()}}
    if not pool:
        result["reject_reason"] = "no_tracker_eligible_for_all_assets"
        return result
    key = lambda t: (-scores[t]["pooled_success"], scores[t]["mpjpe_m"],
                     scores[t]["velocity_error_mps"], t)
    ordered = sorted(pool, key=key)
    pick = ordered[0]
    result["tracker"] = pick
    result["ranking"] = ordered
    if len(pool) == 1:
        result["deciding_criterion"] = "single_eligible"
    else:
        best = scores[pick]
        tied = [t for t in pool if scores[t]["pooled_success"] == best["pooled_success"]]
        if len(tied) == 1:
            result["deciding_criterion"] = "pooled_success"
        else:
            tied = [t for t in tied if scores[t]["mpjpe_m"] == best["mpjpe_m"]]
            if len(tied) == 1:
                result["deciding_criterion"] = "mpjpe"
            else:
                tied = [t for t in tied if scores[t]["velocity_error_mps"] == best["velocity_error_mps"]]
                result["deciding_criterion"] = "velocity_error" if len(tied) == 1 else "tracker_id"
    return result
