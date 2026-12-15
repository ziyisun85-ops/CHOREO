#!/usr/bin/env python
"""Rebuild the Eq. (2) evidence file and reproduce the frozen v3 assignment.

Paper Sec. 3.2 / App. C. Reads only frozen outputs under ``$CHOREO_OUTPUTS``:

* ``outline_prepared_20261102_v4/episodes/validation/*/episode.json``
  (independent 3-trial validation, group 0)
* ``outline_transition_nogmt_20261105_v3/{assignments,assets,tasks,manifest}.json``
  and ``episodes/validation`` (re-validation of re-entered assets)

and writes

* ``experiments/tracker_assignment/assignment_evidence_v3_group0.json`` - the
  runtime evidence file read by ``tracker_routing.mode: evidence_lexicographic``
* ``experiments/tracker_assignment/reproduction_report.json`` - per-instruction
  decision, deciding criterion and the 79/302/18/1 split

The evidence is assembled exactly as v3 read it (see
``run_tracker_selection_baselines.group0_evidence``): v4 validation minus
re-validated assets, plus v3 re-validation, the accepted single-action overlay
as the only evidence for the wave asset, ``from_w1_g1`` aliased to ``hact_g1``,
and the frozen post-hoc (asset, tracker) exclusions removed. Every one of the
400 instructions is then assigned by the runtime ``assign_instruction`` and
must equal the frozen group-0 pick, pool and scores; otherwise this exits 1.

    CHOREO_OUTPUTS=/path/to/outputs python scripts/tools/reproduce_eq2_assignment.py
    python scripts/tools/reproduce_eq2_assignment.py --check   # verify committed file only
    python scripts/tools/reproduce_eq2_assignment.py --restore-post-hoc-exclusions

``--restore-post-hoc-exclusions`` is an opt-in counterfactual; it does not
change the paper-run reproduction above. The frozen v3 run removed two
(asset, ``sonic_g1``) group-0 validation records because of test-seed falls
(``frozen_v3/assignments.json``: ``post_hoc_tracker_exclusions``,
``post_hoc_evidence``, ``test_outcomes_used``). This mode first checks that the
committed evidence equals ``frozen_v3/evidence_group0_records.json`` minus
exactly those records. It then puts them back, applies Eq. (2) to all 400
instructions, and prints the split, the changed assignments and the affected
trials. It reads only committed files and writes nothing. See
``experiments/tracker_assignment/README.md``.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from choreo_paths import OUTPUTS  # noqa: E402
from execution_runtime.tracker.evidence_assignment import (  # noqa: E402
    EVIDENCE_SCHEMA, RULE_ID, AssignmentEvidence, assign_instruction)

V3 = OUTPUTS / "outline_transition_nogmt_20261105_v3"
V4 = OUTPUTS / "outline_prepared_20261102_v4"
OUT_DIR = ROOT / "experiments/tracker_assignment"
EVIDENCE = OUT_DIR / "assignment_evidence_v3_group0.json"
REPORT = OUT_DIR / "reproduction_report.json"
FROZEN_COPY = OUT_DIR / "frozen_v3"
# Frozen output of run_tracker_selection_baselines.group0_evidence (same assembly,
# written 2026-11-15). Used when the raw v4 validation episodes are not shipped.
FROZEN_GROUP0 = OUTPUTS / "tracker_selection_baselines_20261115_v1/evidence_group0.json"
TRACKER_ALIAS = {"from_w1_g1": "hact_g1"}
PAPER_SPLIT = {"pooled_success": 79, "mpjpe": 302, "single_eligible": 18, "rejected": 1}
# Committed copy of FROZEN_GROUP0: group-0 records before the post-hoc exclusions.
GROUP0_RECORDS = FROZEN_COPY / "evidence_group0_records.json"
# Paper App. I, Tab. S14: the nine L=5 instructions of the real-robot experiment.
TABLE_S14 = ("sequence_5_000_v0", "sequence_5_015_v0", "sequence_5_035_v0", "sequence_5_075_v0",
             "sequence_5_084_v0", "sequence_5_085_v0", "sequence_5_008_v0", "sequence_5_057_v0",
             "sequence_5_076_v0")


def load(path: Path):
    return json.loads(Path(path).read_text())


def mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def records_from_frozen_group0(path: Path) -> dict:
    assets = collections.defaultdict(dict)
    for key, record in load(path).items():
        asset, tracker = key.split("|")
        assets[asset][tracker] = dict(record)
    return assets


def build_evidence(frozen: dict, trackers: list) -> dict:
    revalidated = set(frozen["revalidated_assets"])
    wave = frozen["wave_evidence"]
    exclusions = sorted({(e["asset_id"], e["tracker"]) for e in frozen["post_hoc_tracker_exclusions"]})
    if not (V4 / "episodes/validation").is_dir():
        assets = records_from_frozen_group0(FROZEN_GROUP0)
        for asset, tracker in exclusions:
            assets.get(asset, {}).pop(tracker, None)
        return _evidence_doc(assets, revalidated, wave, exclusions, trackers,
                             {"group0_records": str(FROZEN_GROUP0.relative_to(OUTPUTS)),
                              "group0_records_sha256": sha256(FROZEN_GROUP0)})
    rows = [r for r in map(load, glob.glob(str(V4 / "episodes/validation/*/episode.json")))
            if r["asset_id"] not in revalidated]
    rows += list(map(load, glob.glob(str(V3 / "episodes/validation/*/episode.json"))))
    grouped = collections.defaultdict(list)
    for row in rows:
        tracker = TRACKER_ALIAS.get(row["tracker"], row["tracker"])
        if row["group"] == 0 and tracker in trackers and row["asset_id"] != wave["asset_id"]:
            grouped[(row["asset_id"], tracker)].append(row)
    assets = collections.defaultdict(dict)
    for (asset, tracker), subset in sorted(grouped.items()):
        if len(subset) != 3:
            raise ValueError(f"expected 3 group-0 repeats for {asset}/{tracker}, got {len(subset)}")
        metrics = [r.get("selection_metrics", r.get("metrics", {})) for r in subset]
        assets[asset][tracker] = {
            "runs": 3, "successes": sum(bool(r["success"]) for r in subset),
            "mpjpe_m": mean(m.get("mpjpe_m") for m in metrics),
            "velocity_error_mps": mean(m.get("velocity_error_mps") for m in metrics),
            "source": "v3_revalidation" if asset in revalidated else "v4_independent_validation",
        }
    overlay = load(ROOT / wave["source"])["skills"][wave["asset_id"]]["trackers"]
    for tracker in wave["trackers"]:
        error = overlay[tracker].get("tracking_error_mean")
        assets[wave["asset_id"]][tracker] = {
            "runs": 5, "successes": 5, "mpjpe_m": error, "velocity_error_mps": error,
            "source": "single_action_overlay"}
    for asset, tracker in exclusions:
        assets.get(asset, {}).pop(tracker, None)
    return _evidence_doc(assets, revalidated, wave, exclusions, trackers,
                         {"v4_validation_run": V4.name})


def _evidence_doc(assets, revalidated, wave, exclusions, trackers, extra) -> dict:
    return {
        "schema": EVIDENCE_SCHEMA, "schema_version": 1, "rule": RULE_ID,
        "description": "Group-0 independent 3-trial validation evidence of the frozen CHOREO v3 run "
                       "(paper Sec. 3.2, Eq. (2)). Eligibility: successes >= 1.",
        "provenance": {
            "v3_run": V3.name, **extra,
            "revalidated_assets": sorted(revalidated),
            "wave_overlay": {"asset_id": wave["asset_id"], "source": wave["source"]},
            "tracker_alias": TRACKER_ALIAS,
            "post_hoc_exclusions_removed": [list(e) for e in exclusions],
        },
        "trackers": sorted(trackers),
        "assets": {a: dict(sorted(r.items())) for a, r in sorted(assets.items())},
    }


def reproduce(evidence: AssignmentEvidence, frozen: dict, assets: dict, tasks: list) -> dict:
    group0 = frozen["groups"][0]
    rows, mismatches, split = {}, [], collections.Counter()
    for task in tasks:
        ids = [assets[a]["asset_id"] for a in task["actions"]]
        decision = assign_instruction(ids, evidence)
        frozen_task = group0[task["task_id"]] or {}
        expected = frozen_task.get("tracker")
        frozen_scores = {s["tracker"]: s for s in frozen_task.get("scores", [])}
        ok = decision["tracker"] == expected and set(decision["pool"]) == set(frozen_scores) and all(
            abs(decision["scores"][t][f] - frozen_scores[t][g]) <= 1e-12
            for t in decision["pool"]
            for f, g in (("pooled_success", "success_rate"), ("mpjpe_m", "mpjpe_m"),
                         ("velocity_error_mps", "velocity_error_mps")))
        if not ok:
            mismatches.append({"task_id": task["task_id"], "pick": decision["tracker"], "frozen": expected,
                               "pool": decision["pool"], "frozen_pool": sorted(frozen_scores)})
        split[decision["deciding_criterion"] or "rejected"] += 1
        rows[task["task_id"]] = {"length": int(task["sequence_length"]), "asset_ids": ids,
                                 "tracker": decision["tracker"], "pool": decision["pool"],
                                 "deciding_criterion": decision["deciding_criterion"] or "rejected"}
    return {"instructions": len(tasks), "matches_frozen_group0": len(tasks) - len(mismatches),
            "mismatches": mismatches, "deciding_criterion_counts": dict(sorted(split.items())),
            "paper_counts": PAPER_SPLIT, "tasks": rows}


def restore_post_hoc_exclusions() -> int:
    """Counterfactual: Eq. (2) with the frozen post-hoc (asset, tracker) exclusions re-added.

    Reads only the committed evidence and the frozen copies; writes nothing.
    """
    frozen = load(FROZEN_COPY / "assignments.json")
    assets, tasks = load(FROZEN_COPY / "assets.json"), load(FROZEN_COPY / "tasks.json")
    seeds = load(FROZEN_COPY / "manifest.json")["test_seeds"]
    committed = load(EVIDENCE)
    group0 = records_from_frozen_group0(GROUP0_RECORDS)
    exclusions = sorted(frozen["post_hoc_tracker_exclusions"], key=lambda e: (e["asset_id"], e["tracker"]))
    pairs = [(e["asset_id"], e["tracker"]) for e in exclusions]
    missing = [f"{a}|{t}" for a, t in pairs if t not in group0.get(a, {})]
    if missing:
        print(f"no frozen group-0 record for {missing} in {GROUP0_RECORDS}", file=sys.stderr)
        return 1
    kept = {a: {t: r for t, r in row.items() if (a, t) not in pairs} for a, row in group0.items()}
    recorded_sha = committed["provenance"].get("group0_records_sha256")
    checks = {
        "evidence_equals_group0_records_minus_exclusions":
            committed["assets"] == {a: row for a, row in kept.items() if row},
        "evidence_provenance_lists_same_exclusions":
            committed["provenance"].get("post_hoc_exclusions_removed") == [list(p) for p in pairs],
        "group0_records_sha256_matches_evidence_provenance":
            None if recorded_sha is None else recorded_sha == sha256(GROUP0_RECORDS),
    }
    restored_assets = {a: dict(row) for a, row in committed["assets"].items()}
    for asset, tracker in pairs:
        restored_assets.setdefault(asset, {})[tracker] = group0[asset][tracker]
    paper = reproduce(AssignmentEvidence.from_file(EVIDENCE), frozen, assets, tasks)
    alt = reproduce(AssignmentEvidence(restored_assets, committed["trackers"]), frozen, assets, tasks)
    old, new = paper["tasks"], alt["tasks"]
    changed = sorted(t for t in old if new[t]["tracker"] != old[t]["tracker"])
    using = sorted(t for t in old if {a for a, _ in pairs} & set(old[t]["asset_ids"]))
    move = {t: f"{old[t]['tracker']} -> {new[t]['tracker']}" for t in changed}
    criteria = collections.Counter(f"{old[t]['deciding_criterion']} -> {new[t]['deciding_criterion']}"
                                   for t in old if new[t]["deciding_criterion"] != old[t]["deciding_criterion"])
    lengths = collections.Counter(old[t]["length"] for t in changed)
    summary = {
        "variant": "counterfactual: post-hoc exclusions restored (not the paper run)",
        "restored_records": [{"asset_id": e["asset_id"], "action": e["action"], "tracker": e["tracker"],
                              **group0[e["asset_id"]][e["tracker"]]} for e in exclusions],
        "restored_from": {"path": str(GROUP0_RECORDS.relative_to(ROOT)), "sha256": sha256(GROUP0_RECORDS)},
        "checks": checks,
        "paper_run": {k: paper[k] for k in ("instructions", "matches_frozen_group0",
                                            "deciding_criterion_counts")},
        "restored": {"deciding_criterion_counts": alt["deciding_criterion_counts"]},
        "deciding_criterion_changes": dict(sorted(criteria.items())),
        "instructions_using_restored_assets": len(using),
        "unchanged_using_restored_assets": [t for t in using if t not in move],
        "changed_instructions": {t: f"L={old[t]['length']} {move[t]}" for t in changed},
        "changed_by_length": {str(n): c for n, c in sorted(lengths.items())},
        "test_seeds": seeds,
        "affected_trials": len(changed) * len(seeds),
        "table_s14": {t: move.get(t, old[t]["tracker"]) for t in TABLE_S14},
        "table_s14_changed": [t for t in TABLE_S14 if t in move],
    }
    print(json.dumps(summary, indent=1))
    ok = (not paper["mismatches"] and paper["deciding_criterion_counts"] == PAPER_SPLIT
          and all(v is not False for v in checks.values()))
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="only re-run Eq. (2) on the committed evidence and frozen copies")
    mode.add_argument("--restore-post-hoc-exclusions", action="store_true",
                      help="counterfactual: re-add the frozen run's post-hoc (asset, tracker) exclusions "
                           "and print the assignments that change; reads committed files, writes nothing")
    args = parser.parse_args()
    if args.restore_post_hoc_exclusions:
        return restore_post_hoc_exclusions()
    if args.check:
        src = FROZEN_COPY
        evidence = AssignmentEvidence.from_file(EVIDENCE)
    else:
        src = V3
        frozen = load(V3 / "assignments.json")
        trackers = sorted(TRACKER_ALIAS.get(t, t) for t in load(V3 / "manifest.json")["trackers"])
        if not OUT_DIR.is_dir():
            OUT_DIR.mkdir(parents=True)
        EVIDENCE.write_text(json.dumps(build_evidence(frozen, trackers), indent=1, sort_keys=False) + "\n")
        if not FROZEN_COPY.is_dir():
            FROZEN_COPY.mkdir()
        for name in ("assignments.json", "assets.json", "tasks.json", "manifest.json"):
            (FROZEN_COPY / name).write_bytes((V3 / name).read_bytes())
        evidence = AssignmentEvidence.from_file(EVIDENCE)
    frozen = load(src / "assignments.json")
    result = reproduce(evidence, frozen, load(src / "assets.json"), load(src / "tasks.json"))
    result["evidence"] = {"path": str(EVIDENCE.relative_to(ROOT)), "sha256": sha256(EVIDENCE)}
    result["frozen_inputs_sha256"] = {n: sha256(src / n) for n in
                                      ("assignments.json", "assets.json", "tasks.json", "manifest.json")}
    if not args.check:
        REPORT.write_text(json.dumps(result, indent=1) + "\n")
    summary = {k: result[k] for k in ("instructions", "matches_frozen_group0",
                                      "deciding_criterion_counts", "paper_counts")}
    print(json.dumps(summary, indent=1))
    ok = not result["mismatches"] and result["deciding_criterion_counts"] == PAPER_SPLIT
    if result["mismatches"]:
        print(json.dumps(result["mismatches"][:10], indent=1), file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
