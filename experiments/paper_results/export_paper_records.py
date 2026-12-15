#!/usr/bin/env python
"""Export compact per-episode scalar records of the frozen CHOREO paper runs.

Reads archived run directories (read-only) and writes, next to this file:

  data/*.jsonl.gz                  one JSON record per episode (or per instruction)
  data/source_file_manifest.tsv.gz sha256 and size of every source file read
  provenance.json                  sources, hashes, row counts, transformations,
                                   run commit/manifest and tracker-assignment use

Only whitelisted scalar fields are copied.  Motion/reference frames, joint
trajectories, telemetry, planner diagnostics, timestamps, absolute paths, host
and user names are never written; every exported string is scanned for path
patterns and for the --forbid patterns (pass the account names that occur in the
archived paths), and the export aborts on a match.  Non-finite floats become
null and are counted in provenance.json.

    python experiments/paper_results/export_paper_records.py \
        --source-root <archive>/CHOREO/outputs [--source-root <second extraction>] \
        [--forbid <account-name pattern>]

Each run directory is looked up in the --source-root directories in order.
The source files are opened read-only and never modified.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import gzip
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
PROVENANCE = HERE / "provenance.json"
SCHEMA_VERSION = 1

RUN_V3 = "outline_transition_nogmt_20261105_v3"
RUN_VIEW = "transition_nogmt_study_20261105_v3"
RUN_TSB = "tracker_selection_baselines_20261115_v1"
RUN_TSA = "tracker_selection_analysis_20261115_v1"
RUN_ABL = "mainline400_choreov3_ablation_robustness_20261113_v1"
RUN_ROB = "mainline400_choreo_routing_ablation_robustness_20261114_v1"
RUN_COVERAGE = "source_coverage_20261115_v1"
RUN_RERUN = "fixed_trackers_v3_changed_actions_20261115_v1"
# Not in the extracted archive; its fixed-tracker outcomes survive in RUN_COVERAGE/episodes.csv.
RUN_V4 = "outline_prepared_20261102_v4"

ABLATION_ARMS = ("B1a", "B1b", "B1c", "B1d", "A_wo_compat", "A_wo_continuity")
ROBUSTNESS_ARMS = tuple(f"R_{m}_{i}" for m in ("choreo", "B1a", "fixed_stand_bridge", "fixed_hermite")
                        for i in ("0p0", "0p3", "0p6", "0p9"))
BASELINE_METHODS = ("direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching")
TRACKERS = ("sonic_g1", "twist2_g1", "opentrack_g1", "mimiclite_g1", "hact_g1",
            "holomotion_g1", "protomotions_gtp_g1", "humanoid_gpt_g1")

METRIC_KEYS = ("observed_frames", "all_observed_frames", "planned_frames", "control_dt",
               "sequence_mpjpe_m", "e_max_m", "global_mpjpe_m", "transition_mpjpe_m",
               "transition_frames", "sequence_velocity_error_m_s",
               "transition_velocity_error_m_s", "segment_velocity_error_m_s", "tracking_pass")
EPISODE_SCALARS = ("status", "success", "completed", "fall", "timeout", "reject",
                   "failure_category", "failure_reason")
ROW_SCALARS = ("foot_slip_mean_mps", "joint_limit_violation_frame_ratio", "tracking_error_mean")
BOUNDARY_KEYS = ("boundary_id", "planned", "reached", "attempted", "transition_success", "reject",
                 "transition_failure_reason", "entry_error_m", "boundary_time", "window_start",
                 "window_end", "bridge_ids")
# (flattened name, edge kind, edge field); reference window statistics are not used by
# any paper table and are dropped.
EDGE_FIELDS = (
    ("ref_position_jump_rad", "reference", "position_jump_rad"),
    ("ref_velocity_jump_rad_s", "reference", "velocity_jump_rad_s"),
    ("exec_position_jump_rad", "executed", "position_jump_rad"),
    ("exec_velocity_jump_rad_s", "executed", "velocity_jump_rad_s"),
    ("exec_window_max_abs_velocity_rad_s", "executed", "window_max_abs_velocity_rad_s"),
    ("exec_window_mean_abs_acceleration_rad_s2", "executed", "window_mean_abs_acceleration_rad_s2"),
    ("exec_window_max_abs_acceleration_rad_s2", "executed", "window_max_abs_acceleration_rad_s2"),
)
STAND_BRIDGES = {"stable_stand_bridge", "rl_stabilize_stand", "idle_stand_sway"}
SOURCE_DIRS = {"motion": "motion_data", "rl": "rl_rollout", "generate": "generated"}

# Absolute paths, Windows drives and path placeholders.  No exported string may match these
# or any --forbid pattern (site-specific account names are passed on the command line so
# that they are not written into the release).
FORBIDDEN = [re.compile(r"(/data1?/|/home/|/Users/|/Volumes/|/tmp/|/private/|/mnt/|/root/"
                        r"|[A-Za-z]:\\|\$\{|anaconda)", re.IGNORECASE)]

ASSIGNMENT_NOTE = (
    "Uses the frozen v3 group-0 tracker assignment (outline_transition_nogmt_20261105_v3/"
    "assignments.json; repo copy experiments/tracker_assignment/frozen_v3/assignments.json). "
    "That assignment applies post_hoc_tracker_exclusions: sonic_g1 was made ineligible for "
    "two assets (g15/g19 kicks) after test-seed falls (test_outcomes_used: 275), so these "
    "records are not independent of test outcomes.")
FIXED_TRACKER_NOTE = (
    "Fixed-tracker trials: every trial runs the named tracker, so no tracker assignment is used. "
    "Comparisons with CHOREO inherit the CHOREO rows' dependence on the frozen v3 assignment.")


class Stats:
    def __init__(self):
        self.nonfinite = collections.Counter()


STATS = Stats()


def clean(value, where):
    """Copy JSON scalars/lists/dicts; non-finite floats become None (counted)."""
    if isinstance(value, float) and not math.isfinite(value):
        STATS.nonfinite[where] += 1
        return None
    if isinstance(value, list):
        return [clean(v, where) for v in value]
    if isinstance(value, dict):
        return {k: clean(v, where) for k, v in value.items()}
    return value


def scan(obj, where):
    """Abort if any exported string looks like a path or matches a --forbid pattern."""
    if isinstance(obj, str):
        if any(pattern.search(obj) for pattern in FORBIDDEN):
            raise SystemExit(f"refusing to export a path-like or forbidden string in {where}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            scan(k, where)
            scan(v, where)
    elif isinstance(obj, list):
        for v in obj:
            scan(v, where)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Sources:
    """Resolves run directories and records every source file that is read."""

    def __init__(self, roots):
        self.roots = [Path(r).resolve() for r in roots]
        self.manifest = []  # (run, relpath, bytes, sha256)
        self.root_index = {}

    def run(self, name) -> Path | None:
        for index, root in enumerate(self.roots):
            if (root / name).is_dir():
                self.root_index[name] = index
                return root / name
        return None

    def record(self, run: str, path: Path) -> dict:
        rel = path.resolve().relative_to(self.run(run).resolve()).as_posix()
        size = path.stat().st_size
        digest = sha256_file(path)
        self.manifest.append((run, rel, size, digest))
        return {"path": rel, "bytes": size, "sha256": digest}

    def read_json(self, run: str, path: Path):
        info = self.record(run, path)
        with open(path, "rb") as handle:
            return json.loads(handle.read()), info


def metrics_of(row, where):
    metrics = row.get("metrics") or {}
    return {k: clean(metrics.get(k), where) for k in METRIC_KEYS if k in metrics}


def base_record(row, run, arm, where):
    record = {
        "run": run, "arm": arm, "trial_key": row["trial_key"], "task_id": row["sequence_id"],
        "sequence_length": int(row["sequence_length"]), "seed": int(row["seed"]),
        "transition_method": row.get("transition_method"),
        "tracker": row.get("assigned_tracker") if "assigned_tracker" in row else row.get("tracker"),
        "executed_trackers": list(row.get("executed_trackers") or []),
    }
    for key in EPISODE_SCALARS:
        record[key] = clean(row.get(key), where)
    record["observed_frames"] = row.get("observed_frames")
    record["planned_frames"] = row.get("planned_frames")
    record["metrics"] = metrics_of(row, where)
    for key in ROW_SCALARS:
        record[key] = clean(row.get(key), where)
    return record


def boundary_of(b, full, where):
    out = {k: clean(b.get(k), where) for k in BOUNDARY_KEYS if k in b}
    if full:
        edges = []
        for edge in b.get("edges") or []:
            edges.append({name: clean((edge.get(kind) or {}).get(field), where)
                          for name, kind, field in EDGE_FIELDS})
        out["edges"] = edges
    return out


def segment_of(s, full, sources_by_asset, where):
    out = {"id": s.get("id"), "kind": s.get("kind"), "action": s.get("action"),
           "asset_id": s.get("asset_id"), "success": s.get("success"), "reason": s.get("reason")}
    if sources_by_asset is not None:
        out["asset_source"] = sources_by_asset.get(s.get("asset_id"))
    if full:
        report = (s.get("diagnostics") or {}).get("tracker_report") or {}
        out["num_frames"] = report.get("num_frames")
        out["fell"] = report.get("fell")
        out["early_terminated"] = report.get("early_terminated")
    return clean(out, where)


def attempt_of(a, where):
    selected = (a.get("diagnostics") or {}).get("selected_transitions") or []
    return clean({"index": a.get("index"), "decision": a.get("decision"), "reason": a.get("reason"),
                  "selected_action_ids": [t.get("action_id") for t in selected]}, where)


def full_record(row, run, arm, sources_by_asset):
    where = f"{run}:{arm}"
    record = base_record(row, run, arm, where)
    record["boundaries"] = [boundary_of(b, True, where) for b in row.get("boundaries") or []]
    record["segments"] = [segment_of(s, True, sources_by_asset, where) for s in row.get("segments") or []]
    record["attempts"] = [attempt_of(a, where) for a in row.get("attempts") or []]
    return record


def compact_record(row, run, arm):
    where = f"{run}:{arm}"
    record = base_record(row, run, arm, where)
    record["group"] = row.get("group")
    record["intensity_mps"] = row.get("intensity_mps")
    record["boundaries"] = [boundary_of(b, False, where) for b in row.get("boundaries") or []]
    record["segments"] = [segment_of(s, False, None, where) for s in row.get("segments") or []]
    record["attempts"] = [attempt_of(a, where) for a in row.get("attempts") or []]
    record["n_perturbation_events"] = sum(
        1 for s in row.get("segments") or [] if (s.get("diagnostics") or {}).get("perturbation_event"))
    return record


def write_jsonl_gz(name: str, records: list) -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    payload = io.BytesIO()
    for record in records:
        scan(record, name)
        payload.write(json.dumps(record, separators=(",", ":"), allow_nan=False,
                                 ensure_ascii=True).encode() + b"\n")
    raw = payload.getvalue()
    path = DATA / name
    buffer = io.BytesIO()
    # mtime=0 and an empty name keep the gzip bytes reproducible for identical content.
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, compresslevel=9, mtime=0) as gz:
        gz.write(raw)
    path.write_bytes(buffer.getvalue())
    return {"path": f"data/{name}", "format": "gzip JSON Lines (one record per line)",
            "rows": len(records), "bytes": path.stat().st_size, "sha256": sha256_file(path),
            "uncompressed_bytes": len(raw), "uncompressed_sha256": sha256_bytes(raw)}


def episode_files(run_dir: Path, arm: str) -> list:
    return sorted(Path(p) for p in glob.glob(str(run_dir / "episodes" / arm / "*" / "episode.json")))


def sort_key(record):
    return (record["arm"], record.get("group") or "", record["task_id"], record["seed"],
            record.get("tracker") or "")


def dir_digest(entries):
    """sha256 over sorted 'relpath<TAB>sha256' lines of a set of manifest entries."""
    lines = sorted(f"{rel}\t{digest}" for rel, digest in entries)
    return sha256_bytes("\n".join(lines).encode())


def run_metadata(sources: Sources, run: str, names) -> dict:
    run_dir = sources.run(run)
    out = {}
    for name in names:
        path = run_dir / name
        if path.is_file():
            out[name] = sources.record(run, path)
    return out


def asset_sources(sources: Sources) -> tuple:
    assets, info = sources.read_json(RUN_V3, sources.run(RUN_V3) / "assets.json")
    by_asset = {}
    for action, entry in assets.items():
        match = re.search(r"/assets/([^/]+)/", entry.get("directory") or "")
        category = SOURCE_DIRS.get(match.group(1)) if match else None
        by_asset[entry["asset_id"]] = category
    return by_asset, info


# --------------------------------------------------------------------------- exports
def export_v3(sources: Sources, by_asset) -> tuple:
    run_dir = sources.run(RUN_V3)
    path = run_dir / "results/raw_formal_episodes.jsonl"
    info = sources.record(RUN_V3, path)
    records, skipped, rows = [], collections.Counter(), 0
    with open(path, "rb") as handle:
        for line in handle:
            row = json.loads(line)
            rows += 1
            if row.get("transition_method") != "choreo":
                skipped[row.get("transition_method")] += 1
                continue
            records.append(full_record(row, RUN_V3, "choreo", by_asset))
    info["rows"] = rows
    records.sort(key=sort_key)
    return records, {"source_files": [info], "rows_read": rows,
                     "rows_not_exported": dict(skipped),
                     "rows_not_exported_reason": (
                         "partial baseline rows of this run; the paper's Table 3/4 baseline rows "
                         "come from the transition_nogmt_study_20261105_v3/views/v3_table view "
                         "(exported separately)")}


def export_view(sources: Sources, by_asset) -> tuple:
    run_dir = sources.run(RUN_VIEW)
    path = run_dir / "views/v3_table/results/raw_formal_episodes.jsonl"
    info = sources.record(RUN_VIEW, path)
    records, skipped, origin, rows = [], collections.Counter(), collections.Counter(), 0
    with open(path, "rb") as handle:
        for line in handle:
            row = json.loads(line)
            rows += 1
            method = row.get("transition_method")
            if method not in BASELINE_METHODS:
                skipped[method] += 1
                continue
            record = full_record(row, RUN_VIEW, method, by_asset)
            record["origin_run"] = row.get("run_id")
            origin[(method, row.get("run_id"))] += 1
            records.append(record)
    info["rows"] = rows
    records.sort(key=sort_key)
    return records, {
        "source_files": [info], "rows_read": rows, "rows_not_exported": dict(skipped),
        "rows_not_exported_reason": ("the view's CHOREO rows are the outline_transition_nogmt_"
                                     "20261105_v3 rows exported in choreo_v3_episodes"),
        "rows_by_origin_run": {f"{m}|{r}": n for (m, r), n in sorted(origin.items())}}


def export_falls(sources: Sources) -> tuple:
    path = sources.run(RUN_TSA) / "results/tracker_selection_analysis_20261115_v1.json"
    report, info = sources.read_json(RUN_TSA, path)
    falls = report["C"]["fall_records"]
    info["rows"] = len(falls)
    keys = ("task_id", "seed", "length", "failure_category", "state", "onset_s", "boundary_id",
            "boundary_time", "delta_s", "transition_type", "segment_id", "segment_kind",
            "segment_action", "executing")
    records = [clean({k: f.get(k) for k in keys}, "falls") for f in falls]
    records.sort(key=lambda r: (r["task_id"], r["seed"]))
    summary = {k: report["C"][k] for k in ("choreo_failures_total", "falls", "assignment_rejects",
                                            "by_transition_type", "by_length", "by_segment_kind")}
    return records, {"source_files": [info], "rows_read": len(falls),
                     "archived_section_C_counts": summary}


def export_tsb_instructions(sources: Sources, by_asset) -> tuple:
    selection, info = sources.read_json(RUN_TSB, sources.run(RUN_TSB) / "selection.json")
    info["rows"] = len(selection["tasks"])
    records = []
    for task_id, entry in sorted(selection["tasks"].items()):
        scores = {}
        for tracker in sorted(entry["scores"]):
            s = entry["scores"][tracker]
            scores[tracker] = {k: s.get(k) for k in ("successes", "runs", "success_rate",
                                                      "mpjpe_m", "velocity_error_mps", "wilson_sum")}
        records.append(clean({
            "task_id": task_id, "sequence_length": int(entry["length"]),
            "asset_ids": list(entry["asset_ids"]),
            "asset_sources": [by_asset.get(a) for a in entry["asset_ids"]],
            "pool": list(entry["pool"]), "choreo_pick": entry["choreo"],
            "tie_set_success_only": list(entry["tie_sets"].get("success_only") or []),
            "tie_set_wilson_only": list(entry["tie_sets"].get("wilson_only") or []),
            "tie_set_random_eligible": list(entry["tie_sets"].get("random_eligible") or []),
            "scores": scores}, "selection"))
    return records, {"source_files": [info], "rows_read": info["rows"],
                     "recheck_pairs": len(selection.get("recheck") or [])}


def export_compact_dirs(sources: Sources, run: str, arms, phase="transition") -> tuple:
    run_dir = sources.run(run)
    records, skipped, per_arm = [], collections.Counter(), {}
    for arm in arms:
        files = episode_files(run_dir, arm)
        entries = []
        kept = 0
        for path in files:
            info = sources.record(run, path)
            entries.append((info["path"], info["sha256"]))
            with open(path, "rb") as handle:
                row = json.loads(handle.read())
            if row.get("phase") != phase:
                skipped[(arm, row.get("phase"))] += 1
                continue
            records.append(compact_record(row, run, arm))
            kept += 1
        per_arm[arm] = {"episode_files": len(files), "exported": kept,
                        "files_digest_sha256": dir_digest(entries)}
    records.sort(key=sort_key)
    keys = [(r["arm"], r.get("group"), r["task_id"], r["seed"], r.get("tracker")) for r in records]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"duplicate episode keys in {run}")
    return records, {"episode_glob": "episodes/<arm>/*/episode.json", "per_arm": per_arm,
                     "rows_not_exported": {f"{a}|{p}": n for (a, p), n in sorted(skipped.items())},
                     "rows_not_exported_reason": f"phase != '{phase}' (smoke checks)"}


def export_matrix_dirs(sources: Sources, run: str) -> tuple:
    arms = sorted(Path(p).name for p in glob.glob(str(sources.run(run) / "episodes" / "M_*")))
    return export_compact_dirs(sources, run, arms)


def export_table2_fixed(sources: Sources) -> tuple:
    """Per-trial outcomes of the eight fixed trackers of Tab. 2 (run RUN_V4, fixed phase).

    RUN_V4 itself is not in the archive; RUN_COVERAGE/episodes.csv keeps one row per
    episode of its fixed phase (outcome fields only).  Also returns the table4 rows'
    outcomes so that they can be compared with the exported v3 records.
    """
    run_dir = sources.run(RUN_COVERAGE)
    path = run_dir / "episodes.csv"
    info = sources.record(RUN_COVERAGE, path)
    records, skipped, table4, rows = [], collections.Counter(), {}, 0
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            if row["run"] == "table4":
                table4[(row["method"], row["task_id"], int(row["seed"]))] = row["success"] == "1"
            if row["run"] != "table2_fixed" or row["method"] == "fixed:gmt_g1":
                skipped[f"{row['run']}|{row['method']}"] += 1
                continue
            tracker = row["method"].split(":", 1)[1]
            if tracker != row["tracker"] or row["success"] not in ("0", "1"):
                raise SystemExit(f"unexpected fixed-tracker row {row['method']} {row['task_id']} {row['seed']}")
            records.append({
                "run": RUN_V4, "arm": row["method"], "tracker": tracker, "task_id": row["task_id"],
                "sequence_length": int(row["L"]), "seed": int(row["seed"]),
                "success": row["success"] == "1", "status": row["status"],
                "failure_category": row["failure_category"] or None})
    info["rows"] = rows
    records.sort(key=sort_key)
    keys = {(r["arm"], r["task_id"], r["seed"]) for r in records}
    if len(keys) != len(records) or len(records) != 8 * 2000:
        raise SystemExit("fixed-tracker outcomes are not 8 x 2,000 distinct trials")
    summary, summary_info = sources.read_json(RUN_COVERAGE, run_dir / "summary.json")
    inputs = [re.sub(r"=.*?/outputs/", "=", entry) for entry in summary.get("runs") or []]
    return records, {
        "source_files": [info, summary_info], "rows_read": rows,
        "rows_not_exported": dict(sorted(skipped.items())),
        "rows_not_exported_reason": (
            "fixed:gmt_g1 is the frozen 23-DOF GMT profile, not a Tab. 2 row; the table4 rows repeat "
            "the outcomes exported in choreo_v3_episodes and transition_baselines_v3_table_episodes"),
        "inputs_recorded_by_source_run": inputs}, table4


# --------------------------------------------------------------------------- post hoc
def post_hoc_dependence(sources: Sources, instructions: list) -> dict:
    """Instructions whose Eq. (2) pick depends on the two post-hoc SONIC exclusions.

    Re-applies the rule (max pooled validation success, then min mean MPJPE, then min
    mean velocity error, then tracker id; eligible = >=1 success on every asset) to the
    repo's pre-exclusion group-0 evidence, once with and once without the exclusions.
    The with-exclusion pass must reproduce every frozen pick before the difference is
    reported.
    """
    evidence_path = ROOT / "experiments/tracker_assignment/frozen_v3/evidence_group0_records.json"
    assignments_path = sources.run(RUN_V3) / "assignments.json"
    evidence = json.loads(evidence_path.read_bytes())
    frozen = json.loads(assignments_path.read_bytes())
    exclusions = {(e["asset_id"], e["tracker"]) for e in frozen["post_hoc_tracker_exclusions"]}
    records = collections.defaultdict(dict)
    for key, value in evidence.items():
        asset, tracker = key.split("|")
        records[asset][{"from_w1_g1": "hact_g1"}.get(tracker, tracker)] = value

    def pick(asset_ids, drop):
        candidates = []
        for tracker in sorted({t for a in asset_ids for t in records.get(a, {})}):
            rows = [records.get(a, {}).get(tracker) for a in asset_ids]
            if any(r is None or (a, tracker) in drop for a, r in zip(asset_ids, rows)):
                continue
            if any(int(r["successes"]) < 1 for r in rows):
                continue
            pooled = sum(int(r["successes"]) for r in rows) / sum(int(r["runs"]) for r in rows)
            mpjpe = sum(float(r["mpjpe_m"]) for r in rows) / len(rows)
            velocity = sum(float(r["velocity_error_mps"]) for r in rows) / len(rows)
            candidates.append((-pooled, mpjpe, velocity, tracker))
        return min(candidates)[3] if candidates else None

    mismatches, changed = [], {}
    for entry in instructions:
        with_exclusions = pick(entry["asset_ids"], exclusions)
        if with_exclusions != entry["choreo_pick"]:
            mismatches.append(entry["task_id"])
        without = pick(entry["asset_ids"], set())
        if without != with_exclusions:
            changed[entry["task_id"]] = {"frozen_pick": with_exclusions, "pick_without_exclusions": without}
    excluded_assets = {a for a, _ in exclusions}
    containing = sorted(e["task_id"] for e in instructions if excluded_assets & set(e["asset_ids"]))
    return {
        "method": ("Eq. (2) re-applied by export_paper_records.post_hoc_dependence to "
                   "experiments/tracker_assignment/frozen_v3/evidence_group0_records.json "
                   "with and without post_hoc_tracker_exclusions"),
        "evidence_file": {"path": "experiments/tracker_assignment/frozen_v3/evidence_group0_records.json",
                          "sha256": sha256_file(evidence_path), "records": len(evidence)},
        "exclusions": sorted([list(e) for e in exclusions]),
        "frozen_picks_reproduced_with_exclusions": f"{len(instructions) - len(mismatches)}/{len(instructions)}",
        "reproduction_mismatches": mismatches,
        "instructions_containing_an_excluded_asset": containing,
        "instructions_whose_pick_changes_without_exclusions": changed,
    }


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source-root", action="append", required=True,
                        help="directory containing archived run directories (repeatable)")
    parser.add_argument("--forbid", action="append", default=[], metavar="REGEX",
                        help="extra case-insensitive pattern that no exported string may match, such "
                             "as the account names in the archived paths (repeatable)")
    args = parser.parse_args(argv)
    FORBIDDEN.extend(re.compile(pattern, re.IGNORECASE) for pattern in args.forbid)
    sources = Sources(args.source_root)
    for run in (RUN_V3, RUN_VIEW, RUN_TSB, RUN_TSA, RUN_ABL, RUN_ROB, RUN_COVERAGE, RUN_RERUN):
        if sources.run(run) is None:
            raise SystemExit(f"run directory not found under --source-root: {run}")

    by_asset, assets_info = asset_sources(sources)
    files = {}
    assignment = {
        "name": "frozen v3 group-0 tracker assignment",
        "run_file": {"run": RUN_V3, **sources.record(RUN_V3, sources.run(RUN_V3) / "assignments.json")},
        "repo_copy": {"path": "experiments/tracker_assignment/frozen_v3/assignments.json",
                      "sha256": sha256_file(ROOT / "experiments/tracker_assignment/frozen_v3/assignments.json"),
                      "note": "same groups and exclusions; the two absolute path strings of the "
                              "run copy are replaced by a CHOREO_HOME placeholder"},
    }
    frozen = json.loads((sources.run(RUN_V3) / "assignments.json").read_bytes())
    assignment.update({k: frozen[k] for k in ("test_outcomes_used", "test_outcome_use",
                                               "post_hoc_tracker_exclusions", "assignment_rule")})

    def meta(run, names):
        return run_metadata(sources, run, names)

    v3_meta = meta(RUN_V3, ("manifest.json", "tasks.json", "assets.json", "harness.yaml",
                            "transitions.yaml", "decisions.json", "worktree.patch",
                            "worktree_status.txt", "results/results.json"))
    manifest = json.loads((sources.run(RUN_V3) / "manifest.json").read_bytes())
    # The manifest's own per-file hash table is keyed by absolute server paths; only its
    # size is copied here (the manifest itself is hashed in "files").
    v3_run = {"run": RUN_V3, "commit": manifest.get("commit"),
              "manifest_hash_entries": len(manifest.get("hashes") or {}),
              "test_seeds": manifest.get("test_seeds"),
              "bootstrap_seed": manifest.get("bootstrap_seed"),
              "bootstrap_iterations": manifest.get("bootstrap_iterations"),
              "randomization_iterations": manifest.get("randomization_iterations"),
              "files": v3_meta,
              "note": "the run recorded a dirty worktree; worktree.patch is hashed above"}

    exports = []

    records, extra = export_v3(sources, by_asset)
    exports.append(("choreo_v3_episodes.jsonl.gz", records, {
        "schema": "episode_full/1", "description": (
            "CHOREO trials of the paper's main run: 400 instructions x 5 seeds = 2,000 rows, "
            "including the 5 assignment_reject rows of sequence_3_089_v0."),
        "paper_use": ["Tab. 2 CHOREO row", "Tab. 3 CHOREO row", "Tab. 4 CHOREO row",
                      "Tabs. S7-S13 CHOREO rows", "Fig. 4/5 reference (CHOREO at 0 m/s)",
                      "App. H (Fig. S1, Tab. S15)", "App. J (CHOREO cells)"],
        "source_run": RUN_V3, "run_recorded": v3_run, **extra,
        "consistency": "every row is identical (as parsed JSON) to its episodes/transition/*/episode.json"}))

    records, extra = export_view(sources, by_asset)
    view_meta = meta(RUN_VIEW, ("views/v3_table/view_origin.json", "views/v3_table/results/results.json",
                                "README.md", "build_views.py", "transition_timing.py",
                                "transition_timing_v3.json", "compare_v2_v3.json",
                                "assignment_summary.json"))
    exports.append(("transition_baselines_v3_table_episodes.jsonl.gz", records, {
        "schema": "episode_full/1", "description": (
            "Direct Concatenation, Fixed Hermite, Fixed Stand Bridge and Motion Matching trials "
            "of the v3_table view (4 x 2,000 rows). origin_run gives the run that executed each row."),
        "paper_use": ["Tab. 3 baseline rows", "Tab. 4 baseline rows", "Tabs. S7-S13 baseline rows"],
        "source_run": f"{RUN_VIEW}/views/v3_table", "run_recorded": {
            "run": RUN_VIEW, "files": view_meta,
            "composition": ("symlink view built by build_views.py: CHOREO and every baseline episode "
                            "affected by the v2->v3 changes from outline_transition_nogmt_20261105_v3, "
                            "unaffected baseline episodes from outline_transition_nogmt_20261104_v2 "
                            "(view_origin.json: v2 6,375, v3 2,600, v2_overflow 1,025). All rows "
                            "record commit bc1056e657d3f440ac19eedb706cba548cbbabb7.")}, **extra}))

    records, extra = export_falls(sources)
    exports.append(("choreo_v3_fall_onsets.jsonl.gz", records, {
        "schema": "fall_onset/1", "description": (
            "One row per CHOREO fall (79). Derived records: onset frame, preceding boundary and "
            "transition type computed by scripts/tools/analyze_tracker_selection_20261115.py "
            "section C from the v3 episode.json files and their telemetry/sequence_trace.npz "
            "(frame-level fall flags), which are not in the extracted archive."),
        "paper_use": ["App. F fall attribution (72/4/3, 54/25, top actions)",
                      "Sec. 4.3 (72 of 79 falls follow a standing fallback)"],
        "source_run": RUN_TSA, "run_recorded": {
            "analysis_script": "scripts/tools/analyze_tracker_selection_20261115.py (section C)",
            "analysis_inputs": f"{RUN_V3}/episodes/transition/*/episode.json and */telemetry/sequence_trace.npz"},
        **extra}))

    instructions, extra = export_tsb_instructions(sources, by_asset)
    post_hoc = post_hoc_dependence(sources, instructions)
    changed = post_hoc["instructions_whose_pick_changes_without_exclusions"]
    for entry in instructions:
        entry["pick_without_post_hoc_exclusions"] = changed.get(entry["task_id"], {}).get(
            "pick_without_exclusions", entry["choreo_pick"])
    tsb_meta = meta(RUN_TSB, ("plan.json", "evidence_group0.json", "results/selection_baselines.json",
                              "provenance/worktree.patch", "provenance/git_status.txt"))
    plan = json.loads((sources.run(RUN_TSB) / "plan.json").read_bytes())
    tsb_run = {"run": RUN_TSB, "commit": plan["code"]["head"],
               "worktree_patch_sha256": plan["code"]["worktree_patch_sha256"],
               "source_sha256": plan["code"]["source_sha256"], "rules": plan["rules"],
               "eligible_pool": plan["eligible_pool"], "files": tsb_meta}
    exports.append(("tracker_selection_instructions.jsonl.gz", instructions, {
        "schema": "instruction_selection/1", "description": (
            "Per instruction: eligible pool, CHOREO pick, tie sets of the selection baselines and "
            "per-tracker pooled group-0 validation scores (successes/runs, mean MPJPE, mean velocity "
            "error). asset_sources is derived from the v3 assets.json directory; "
            "pick_without_post_hoc_exclusions is recomputed (see post_hoc_dependence)."),
        "paper_use": ["Tab. 2 Random eligible / Validation success rows", "Sec. 4.2 / App. C counts",
                      "App. J (Tabs. S16-S18)", "App. H planned boundary sources"],
        "source_run": RUN_TSB, "run_recorded": tsb_run, **extra,
        "extra_source_files": [{"run": RUN_V3, **assets_info}]}))

    records, extra = export_matrix_dirs(sources, RUN_TSB)
    exports.append(("tracker_selection_matrix_episodes.jsonl.gz", records, {
        "schema": "episode_compact/1", "description": (
            "Every eligible non-CHOREO (instruction, tracker, seed) cell (group 'matrix', 7,240 rows) "
            "and 100 re-executions of CHOREO picks (group 'recheck'). CHOREO's own cells are the "
            "choreo_v3_episodes rows."),
        "paper_use": ["Tab. 2 Random eligible / Validation success rows",
                      "Sec. 4.2 paired gains", "App. J (Tabs. S16-S18)"],
        "source_run": RUN_TSB, "run_recorded": tsb_run, **extra}))

    no_assignment = {"depends_on_frozen_v3_group0_assignment": False,
                     "depends_on_post_hoc_tracker_exclusions": False, "note": FIXED_TRACKER_NOTE}
    records, extra, table4 = export_table2_fixed(sources)
    exported = {(r["arm"], r["task_id"], r["seed"]): r["success"] is True
                for _, rows, _ in exports[:2] for r in rows}
    agree = sum(exported.get(key) == success for key, success in table4.items())
    exports.append(("table2_fixed_trackers_v4_outcomes.jsonl.gz", records, {
        "schema": "fixed_outcome/1", "description": (
            "Outcome (success, status, failure category) of every trial behind the eight fixed-tracker "
            "rows of Tab. 2: 8 trackers x 2,000 trials. The trials ran in outline_prepared_20261102_v4 "
            "(fixed phase), which is not in the archive; source_coverage_20261115_v1/episodes.csv keeps one "
            "row per episode of that phase without metrics, so velocity error and MPJPE are absent. That "
            "run lacked the generated wave asset (12 instructions, 60 trials per tracker blocked as "
            "'resource') and used the earlier squat_back entry rule. fixed:from_w1_g1 is the checkpoint "
            "that the v3 runs call hact_g1."),
        "paper_use": ["Tab. 2 fixed-tracker SSR columns",
                      "Abstract, Secs. 1, 2, 4.2 and 5 statements about the fixed trackers",
                      "Sec. 4.2 CHOREO minus the best fixed tracker (10.95 pp, 95% CI [7.55, 14.30])"],
        "source_run": RUN_COVERAGE, "executed_by_run": RUN_V4,
        "run_recorded": {"run": RUN_COVERAGE, "commit": None,
                         "note": "derived analysis output; it records its inputs but no commit or manifest",
                         "inputs": extra.pop("inputs_recorded_by_source_run")},
        **extra,
        "consistency": (f"the table4 rows of the same episodes.csv agree with the exported v3 outcomes in "
                        f"{agree}/{len(table4)} trials"),
        "assignment": no_assignment}))

    rerun_meta = meta(RUN_RERUN, ("plan.json", "pool_transition_status.json", "results/fixed_rows_v3.json",
                                  "results/fixed_rows_v3.md", "provenance/git_status.txt"))
    rerun_plan = json.loads((sources.run(RUN_RERUN) / "plan.json").read_bytes())
    records, extra = export_matrix_dirs(sources, RUN_RERUN)
    exports.append(("table2_fixed_trackers_v3_rerun_episodes.jsonl.gz", records, {
        "schema": "episode_compact/1", "description": (
            "The eight fixed trackers re-run with the v3 pipeline and resources on the 74 instructions "
            "that contain diffusion_wave_right_hand or squat_back (370 rows per tracker). No paper number "
            "uses it; with the v4 outcomes of the other 326 instructions it gives the fixed-tracker rows "
            "on CHOREO's inputs."),
        "paper_use": [],
        "source_run": RUN_RERUN, "run_recorded": {
            "run": RUN_RERUN, "commit": rerun_plan["code"]["head"],
            "worktree_patch_sha256": rerun_plan["code"]["worktree_patch_sha256"],
            "source_sha256": rerun_plan["code"]["source_sha256"],
            "changed_actions": rerun_plan["changed_actions"],
            "subset_instructions": len(rerun_plan["subset_task_ids"]),
            "reference_runs": {key: Path(rerun_plan[key]).name for key in ("frozen_run", "v4_run")},
            "files": rerun_meta}, **extra,
        "assignment": no_assignment}))

    abl_meta = meta(RUN_ABL, ("plan.json", "results/summary.json", "results/ablation_table.md",
                              "provenance/worktree.patch", "provenance/git_status.txt"))
    abl_plan = json.loads((sources.run(RUN_ABL) / "plan.json").read_bytes())
    records, extra = export_compact_dirs(sources, RUN_ABL, ABLATION_ARMS)
    exports.append(("ablation_episodes.jsonl.gz", records, {
        "schema": "episode_compact/1", "description": (
            "The six ablated variants of Fig. 4 (399 assignable instructions x 5 seeds = 1,995 rows "
            "each). The unassignable sequence_3_089_v0 has no rows and counts as failed."),
        "arm_labels": {"B1a": "w/o measured state", "B1b": "w/o bridge search",
                       "B1c": "w/o adaptive decision", "B1d": "w/o standing fallback",
                       "A_wo_compat": "w/o entry matching", "A_wo_continuity": "w/o continuity score"},
        "paper_use": ["Fig. 4", "Sec. 4.4", "App. G"],
        "source_run": RUN_ABL, "run_recorded": {
            "run": RUN_ABL, "commit": "bc1056e657d3f440ac19eedb706cba548cbbabb7 (per-episode commit_sha)",
            "variants": {a: abl_plan["variants"][a]["overrides"] for a in ABLATION_ARMS},
            "files": abl_meta}, **extra,
        "arms_not_exported": ("Full_check (100 smoke_check rows) and the 16 R_* arms of this run: "
                              "they force gmt_g1 on 319 instructions and are not the paper's Fig. 5 "
                              "run")}))

    rob_meta = meta(RUN_ROB, ("plan.json", "results/summary.json", "results/robustness_table.md",
                              "pool_transition_status.json", "provenance/worktree.patch",
                              "provenance/git_status.txt"))
    rob_plan = json.loads((sources.run(RUN_ROB) / "plan.json").read_bytes())
    records, extra = export_compact_dirs(sources, RUN_ROB, ROBUSTNESS_ARMS)
    errors = sorted(f"{r['arm']}|{r['task_id']}|{r['seed']}" for r in records if r["status"] == "error")
    exports.append(("robustness_episodes.jsonl.gz", records, {
        "schema": "episode_compact/1", "description": (
            "Fig. 5 grid: CHOREO, w/o measured state (B1a), Fixed Stand Bridge and Fixed Hermite at "
            "0, 0.3, 0.6 and 0.9 m/s (1,995 rows per cell) with CHOREO's per-instruction trackers."),
        "paper_use": ["Fig. 5", "Sec. 4.5", "App. G"],
        "runtime_error_rows": errors,
        "runtime_error_note": ("status 'error' rows are kept; like the archived analysis they count "
                               "as failed trials in every rate"),
        "source_run": RUN_ROB, "run_recorded": {
            "run": RUN_ROB, "commit": "bc1056e657d3f440ac19eedb706cba548cbbabb7 (per-episode commit_sha)",
            "perturbation": {a: rob_plan["variants"][a]["overrides"] for a in ROBUSTNESS_ARMS},
            "files": rob_meta}, **extra,
        "arms_not_exported": ("the six ablation arms of this run: the paper's Fig. 4 matches the "
                              "mainline400_choreov3_ablation_robustness_20261113_v1 arms; this run's "
                              "B1c has one runtime-error row (Fig. 4 would read -0.65, not -0.60)")}))

    for name, records, meta_info in exports:
        info = write_jsonl_gz(name, records)
        meta_info.setdefault("assignment", {"depends_on_frozen_v3_group0_assignment": True,
                                            "depends_on_post_hoc_tracker_exclusions": True,
                                            "note": ASSIGNMENT_NOTE})
        files[name] = {**info, **meta_info}

    sources.manifest.sort()
    scan([p for _, p, _, _ in sources.manifest], "source_file_manifest")
    lines = "run\tpath\tbytes\tsha256\n" + "".join(f"{r}\t{p}\t{b}\t{d}\n" for r, p, b, d in sources.manifest)
    raw = lines.encode()
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, compresslevel=9, mtime=0) as gz:
        gz.write(raw)
    (DATA / "source_file_manifest.tsv.gz").write_bytes(buffer.getvalue())
    manifest_info = {"path": "data/source_file_manifest.tsv.gz", "rows": len(sources.manifest),
                     "bytes": (DATA / "source_file_manifest.tsv.gz").stat().st_size,
                     "sha256": sha256_file(DATA / "source_file_manifest.tsv.gz"),
                     "uncompressed_sha256": sha256_bytes(raw),
                     "columns": ["run", "path (relative to the run directory)", "bytes", "sha256"]}

    provenance = {
        "schema_version": SCHEMA_VERSION,
        "description": ("Compact per-episode scalar records of the frozen CHOREO paper runs "
                        "(arXiv 2609.22274v2), exported for scripts/tools/recompute_paper_tables.py."),
        "export_command": ("python experiments/paper_results/export_paper_records.py "
                           "--source-root <archive>/CHOREO/outputs"
                           + "".join(" --source-root <second extraction>/CHOREO/outputs"
                                     for _ in args.source_root[1:])
                           + "".join(" --forbid <account-name pattern>" for _ in args.forbid)),
        "source_archive": ("CHOREO.tar.gz, the server archive of the outputs directory; members "
                           "extracted with tar, binaries (*.npz, *.npy, *.pt, *.onnx, media) excluded"),
        "source_roots_used": {run: f"--source-root #{i + 1}" for run, i in sorted(sources.root_index.items())},
        "export_script_sha256": sha256_file(Path(__file__).resolve()),
        "python": sys.version.split()[0],
        "transformations": [
            "whitelisted scalar fields only (see each schema); one output record per source episode",
            "dropped: prompt, planned action list, motion/reference frames, joint trajectories, telemetry, "
            "planner/tracker diagnostics (including absolute checkpoint paths), timestamps, durations, "
            "config hashes, hostnames and user names",
            "boundary edges: reference/executed joint jumps and executed window statistics kept; the "
            "per-edge sample index and reference window statistics dropped",
            "segment num_frames/fell/early_terminated copied from diagnostics.tracker_report",
            "attempt selected_action_ids copied from diagnostics.selected_transitions[].action_id",
            "segment/instruction asset_source derived from the v3 assets.json directory "
            "(assets/motion -> motion_data, assets/rl -> rl_rollout, assets/generate -> generated)",
            "non-finite floats -> null",
            "fixed-tracker outcomes (episodes.csv): success '0'/'1' -> boolean, empty failure_category -> "
            "null; the input paths recorded in summary.json are shortened to run-relative paths",
            "rows sorted by (arm, group, task_id, seed, tracker); JSON with compact separators; "
            "gzip level 9 with mtime 0",
        ],
        "nonfinite_values_nulled": dict(STATS.nonfinite),
        "gold_action_ids": "not exported; no exported table needs them",
        "tracker_assignment": assignment,
        "post_hoc_dependence": post_hoc,
        "files": files,
        "source_file_manifest": manifest_info,
    }
    scan(provenance, "provenance.json")
    PROVENANCE.write_text(json.dumps(provenance, indent=1, ensure_ascii=True) + "\n")
    total = sum(f["bytes"] for f in files.values()) + manifest_info["bytes"]
    print(json.dumps({name: {"rows": f["rows"], "bytes": f["bytes"]} for name, f in files.items()}, indent=1))
    print(f"total bytes: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
