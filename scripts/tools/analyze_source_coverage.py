#!/usr/bin/env python3
"""Count Motion / RL / Generate action sources in frozen outline-study episodes.

Read-only. For each ``--run LABEL=RAW_JSONL[@PHASE]`` it streams
``raw_formal_episodes.jsonl`` and reports, per method:

* planned action slots and executed skill / bridge segments by source;
* trials grouped by the set of sources in the instruction (single / mixed);
* success rate per group and the first failing location of every failure;
* boundary outcomes grouped by the source pair on both sides of the boundary.

Sources come from each asset's ``metadata.yaml`` (``source.type``) listed in
``--assets`` (the frozen ``assets.json`` of the run that defines the action set).
Outputs ``summary.json``, ``episodes.csv`` and ``cross_source_pairs.csv`` (one row
per action pair across a source boundary) in ``--out-dir``.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
from pathlib import Path

import yaml

SOURCE_OF_TYPE = {
    "qpos_clip": "motion",
    "teleop_demo": "motion",
    "rl_rollout": "rl",
    "text_motion_generated": "generate",
}
SOURCES = ("motion", "rl", "generate")
SEGMENT_ID = re.compile(r"^(stabilization|skill|transition)_(\d{3})_")


def load_sources(assets_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return action_id -> source and asset_id -> source from asset metadata."""
    by_action, by_asset = {}, {}
    for action_id, entry in json.loads(assets_path.read_text()).items():
        metadata = yaml.safe_load((Path(entry["directory"]) / "metadata.yaml").read_text())
        source_type = metadata["source"]["type"]
        if source_type not in SOURCE_OF_TYPE:
            raise SystemExit(f"unknown source.type {source_type!r} for {action_id}")
        source = SOURCE_OF_TYPE[source_type]
        if Path(entry["directory"]).parent.name != source:
            raise SystemExit(f"{action_id}: metadata source {source} disagrees with directory")
        by_action[action_id] = source
        by_asset[entry["asset_id"]] = source
    return by_action, by_asset


def mix_key(sources) -> str:
    return "+".join(s for s in SOURCES if s in set(sources)) or "none"


def first_failure(record: dict, action_src: list[str], asset_src: dict[str, str]) -> dict:
    """Locate the first failing point of an unsuccessful trial."""
    if record.get("status") == "blocked":
        return {
            "where": "blocked",
            "detail": f"{record.get('failure_category')}:{record.get('failure_reason') or 'no_common_tracker'}",
        }
    for segment in record.get("segments") or []:
        if segment.get("success"):
            continue
        match = SEGMENT_ID.match(segment.get("id") or "")
        index = int(match.group(2)) if match else None
        reason = segment.get("reason")
        if segment["kind"] == "stabilization":
            return {"where": "initial_stand", "detail": reason}
        if segment["kind"] == "skill":
            return {
                "where": "skill",
                "index": index,
                "source": action_src[index - 1],
                "prev_source": action_src[index - 2] if index > 1 else "start",
                "action": segment.get("action"),
                "detail": reason,
            }
        if segment["kind"] == "transition":
            part = "seam" if "_seam_" in segment["id"] else "post" if segment["id"].endswith("_post") else "bridge"
            return {
                "where": "boundary",
                "index": index,
                "pair": f"{action_src[index - 1]}->{action_src[index]}",
                "part": part,
                "bridge_source": asset_src.get(segment.get("asset_id")),
                "detail": reason,
            }
        return {"where": segment["kind"], "detail": reason}
    if not (record.get("metrics") or {}).get("tracking_pass", True):
        return {"where": "tracking_threshold", "detail": "e_max_m>0.3"}
    for boundary in record.get("boundaries") or []:
        if boundary.get("reached") and not boundary.get("transition_success"):
            k = boundary["boundary_id"]
            return {
                "where": "boundary_criterion",
                "index": k,
                "pair": f"{action_src[k - 1]}->{action_src[k]}",
                "detail": boundary.get("transition_failure_reason"),
            }
    return {"where": "other", "detail": record.get("failure_category")}


def touches_non_motion(failure: dict) -> bool:
    if failure["where"] == "skill":
        return failure["source"] != "motion" or failure["prev_source"] not in ("motion", "start")
    if failure["where"] in ("boundary", "boundary_criterion"):
        return failure["pair"] != "motion->motion"
    return False


def new_stats() -> dict:
    counter = collections.Counter
    return {
        "trials": 0,
        "success": 0,
        "planned_slots": counter(),
        "missing_slots": counter(),
        "skill_segments": counter(),
        "skill_segments_ok": counter(),
        "bridge_segments": counter(),
        "bridge_assets": counter(),
        "stabilization_segments": counter(),
        "unknown_assets": counter(),
        "skill_segments_by_tracker": counter(),
        "planned_mix": collections.defaultdict(lambda: [0, 0]),
        "planned_mix_by_L": collections.defaultdict(lambda: [0, 0]),
        "executed_mix": collections.defaultdict(lambda: [0, 0]),
        "failure_where": counter(),
        "failure_where_by_mix": counter(),
        "mixed_failure_detail": counter(),
        "boundary_pairs": collections.defaultdict(lambda: [0, 0, 0]),
        "cross_pairs": collections.defaultdict(lambda: [0, 0, 0]),
        "cross_pair_tasks": collections.defaultdict(set),
        "action_trials": collections.defaultdict(lambda: [0, 0]),
        "action_skill_ok": collections.defaultdict(lambda: [0, 0]),
    }


def analyse(label, path, phase, action_source, asset_source, scope_actions, stats, rows):
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            if phase and record.get("phase") != phase:
                continue
            method = record["method"]
            group = stats.setdefault(f"{label}|{method}", new_stats())
            actions = record["actions"]
            length = record["sequence_length"]
            action_src = [action_source[a] for a in actions]
            success = bool(record.get("success"))
            planned = mix_key(action_src)

            group["trials"] += 1
            group["success"] += success
            group["planned_slots"].update(action_src)
            group["missing_slots"].update(s for a, s in zip(actions, action_src) if a not in scope_actions)
            for key, bucket in ((planned, "planned_mix"), (f"L{length}|{planned}", "planned_mix_by_L")):
                group[bucket][key][0] += 1
                group[bucket][key][1] += success
            for action in set(actions):
                if action_source[action] != "motion":
                    group["action_trials"][action][0] += 1
                    group["action_trials"][action][1] += success

            executed = []
            for segment in record.get("segments") or []:
                source = asset_source.get(segment.get("asset_id"))
                if source is None:
                    if segment.get("asset_id"):
                        group["unknown_assets"][segment["asset_id"]] += 1
                    continue
                executed.append(source)
                if segment["kind"] == "skill":
                    report = (segment.get("diagnostics") or {}).get("tracker_report") or {}
                    group["skill_segments_by_tracker"][f"{report.get('executed_tracker')}|{source}"] += 1
                    group["skill_segments"][source] += 1
                    group["skill_segments_ok"][source] += bool(segment.get("success"))
                    if source != "motion":
                        group["action_skill_ok"][segment["action"]][0] += 1
                        group["action_skill_ok"][segment["action"]][1] += bool(segment.get("success"))
                elif segment["kind"] == "transition":
                    group["bridge_segments"][source] += 1
                    group["bridge_assets"][segment["asset_id"]] += 1
                elif segment["kind"] == "stabilization":
                    group["stabilization_segments"][source] += 1
            executed_mix = mix_key(executed) if executed else "not_executed"
            group["executed_mix"][executed_mix][0] += 1
            group["executed_mix"][executed_mix][1] += success

            for boundary in record.get("boundaries") or []:
                k = boundary["boundary_id"]
                reached, ok = bool(boundary.get("reached")), bool(boundary.get("transition_success"))
                buckets = [group["boundary_pairs"][f"{action_src[k - 1]}->{action_src[k]}"]]
                if action_src[k - 1] != action_src[k]:
                    actions_key = f"{actions[k - 1]}->{actions[k]}"
                    buckets.append(group["cross_pairs"][actions_key])
                    group["cross_pair_tasks"][actions_key].add(record["task_id"])
                for bucket in buckets:
                    bucket[0] += 1
                    bucket[1] += reached
                    bucket[2] += ok

            failure = {} if success else first_failure(record, action_src, asset_source)
            if failure:
                group["failure_where"][failure["where"]] += 1
                mixed = "mixed" if planned != "motion" else "motion_only"
                group["failure_where_by_mix"][f"{mixed}|{failure['where']}"] += 1
                if mixed == "mixed":
                    where = failure["where"]
                    if where == "skill":
                        detail = f"skill:{failure['prev_source']}->{failure['source']}:{failure['action']}"
                    elif where in ("boundary", "boundary_criterion"):
                        detail = f"{where}:{failure['pair']}:{failure.get('part', '')}"
                    else:
                        detail = f"{where}:{failure.get('detail')}"
                    group["mixed_failure_detail"][detail] += 1
            rows.append({
                "run": label,
                "method": method,
                "task_id": record["task_id"],
                "seed": record["seed"],
                "L": length,
                "tracker": record.get("assigned_tracker") or record.get("tracker"),
                "success": int(success),
                "status": record.get("status"),
                "failure_category": record.get("failure_category"),
                "planned_sources": planned,
                "executed_sources": executed_mix,
                "action_sources": " ".join(action_src),
                "fail_where": failure.get("where", ""),
                "fail_index": failure.get("index", ""),
                "fail_source_or_pair": failure.get("pair") or (
                    f"{failure['prev_source']}->{failure['source']}" if failure.get("source") else ""),
                "fail_part": failure.get("part", ""),
                "fail_touches_non_motion": int(bool(failure) and touches_non_motion(failure)),
                "fail_detail": failure.get("detail") or "",
            })


def plain(obj):
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in sorted(obj.items())}
    if isinstance(obj, set):
        return sorted(obj)
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", type=Path, required=True, help="assets.json defining every action's source")
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=RAW_JSONL[@PHASE]")
    parser.add_argument("--scope-assets", action="append", default=[], metavar="LABEL=ASSETS_JSON",
                        help="run-local assets.json; actions absent from it are counted as missing slots")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    action_source, asset_source = load_sources(args.assets)
    scopes = {}
    for item in args.scope_assets:
        label, path = item.split("=", 1)
        scopes[label] = set(json.loads(Path(path).read_text()))

    stats, rows = {}, []
    for item in args.run:
        label, rest = item.split("=", 1)
        path, _, phase = rest.partition("@")
        scope = scopes.get(label, set(action_source))
        analyse(label, Path(path), phase or None, action_source, asset_source, scope, stats, rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "assets": str(args.assets),
        "runs": args.run,
        "scope_assets": args.scope_assets,
        "action_source": action_source,
        "groups": plain(stats),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=dict))
    with (args.out_dir / "episodes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.out_dir / "cross_source_pairs.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "method", "from_action", "from_source", "to_action", "to_source",
                         "instructions", "planned", "reached", "success", "task_ids"])
        for key, group in stats.items():
            run, method = key.split("|", 1)
            for pair, (planned, reached, ok) in sorted(group["cross_pairs"].items()):
                before, after = pair.split("->")
                tasks = sorted(group["cross_pair_tasks"][pair])
                writer.writerow([run, method, before, action_source[before], after, action_source[after],
                                 len(tasks), planned, reached, ok, " ".join(tasks)])
    for key, group in stats.items():
        print(key, group["trials"], group["success"], dict(group["planned_mix"]))


if __name__ == "__main__":
    main()
