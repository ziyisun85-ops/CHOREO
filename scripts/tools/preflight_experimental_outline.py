"""Audit the November outline without loading policies or advancing simulation.

Writes plans separately from episode records: an unexecuted trial is not a result.
Run with the existing CPU Tracker environment from the repository root.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import yaml

LENGTHS = (2, 3, 5, 8)
METHODS = ("direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching", "choreo")
ASSET_MANIFEST = "outputs/source_study_20261024_v3/assets.json"
ASSET_MANIFEST_HASH = "3ac3b78d250b56c1634c925611526791a6a7d53bcfa4c59c79b81637dd61829e"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_sequences(root):
    from task_plan.lexicon_planner import plan_phrases
    ontology = yaml.safe_load((root / "experiments/main_table/data/action_ontology.yaml").read_text())
    lexicon = {a["display_name"]: a["method_mapping"]["choreo"] for a in ontology["actions"]
               if a.get("method_mapping", {}).get("choreo")}
    tasks, hashes, labels = [], {}, set()
    for length in LENGTHS:
        path = root / f"experiments/main_table/data/sequence_{length}_prompts.jsonl"
        hashes[str(path.relative_to(root))] = digest(path)
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows) != 100:
            raise ValueError(f"Expected 100 sequences: {path}")
        for row in rows:
            if row["sequence_length"] != length or len(row["gold_action_ids"]) != length:
                raise ValueError(f"Invalid evaluator task: {row['task_id']}")
            labels.update(row["gold_action_ids"])
            # Gold is used only above for input validation, never as a planner argument.
            task = {"task_id": row["task_id"], "prompt": row["prompt"], "sequence_length": length}
            try:
                task["actions"] = plan_phrases(row["prompt"], lexicon)
                if len(task["actions"]) != length:
                    raise ValueError("Prompt-only plan has the wrong length")
                task["plan_status"] = "available"
            except ValueError as exc:
                task.update(actions=[], plan_status="semantic_failure", reason=str(exc))
            tasks.append(task)
    if len({t["task_id"] for t in tasks}) != 400 or len(labels) != 100:
        raise ValueError("Expected 400 unique IDs and 100 evaluator action types")
    return tasks, hashes


def planned_trials(tasks, seeds, trackers):
    for experiment, methods in (("experiment1", [f"fixed:{t}" for t in trackers] + ["choreo"]),
                                ("experiment3", METHODS)):
        for task, seed, method in itertools.product(tasks, seeds, methods):
            yield {"trial_key": f"{experiment}|{method}|{task['task_id']}|{seed}",
                   "experiment_id": experiment, "method": method, "sequence_id": task["task_id"],
                   "seed": seed, "sequence_length": task["sequence_length"],
                   "planned_boundaries": task["sequence_length"] - 1,
                   "status": "planned", "execution_started": False}


def audit_assets(root):
    path = root / ASSET_MANIFEST
    if digest(path) != ASSET_MANIFEST_HASH:
        raise ValueError("Frozen 3,102 asset manifest hash mismatch")
    assets = [a for a in json.loads(path.read_text()) if a["valid"]]
    if len(assets) != len({a["asset_id"] for a in assets}):
        raise ValueError("Invalid frozen asset population")
    if len(assets) != 3102 or Counter(a["source"] for a in assets) != {"motion": 2950, "rl": 76, "generate": 76}:
        raise ValueError("Invalid frozen source counts")
    reports = []
    for asset in assets:
        directory = Path(asset["directory"])
        checked = []
        for name, expected in asset["sha256"].items():
            file = directory / name
            actual = digest(file) if file.is_file() else None
            checked.append({"file": str(file), "expected": expected, "actual": actual, "match": actual == expected})
        reports.append({"asset_id": asset["asset_id"], "source": asset["source"], "directory": str(directory),
                        "files": checked, "verified": bool(checked) and all(x["match"] for x in checked)})
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new empty directory; prior evidence is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    started = time.monotonic()
    commands = []

    def capture(name, argv):
        result = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True, timeout=120)
        (out / f"{name}.stdout").write_text(result.stdout)
        (out / f"{name}.stderr").write_text(result.stderr)
        commands.append({"argv": argv, "returncode": result.returncode,
                         "stdout": f"{name}.stdout", "stderr": f"{name}.stderr"})
        write(out / "commands.json", commands)
        return result.stdout.strip()

    commit = capture("commit", ["git", "rev-parse", "HEAD"])
    capture("worktree_status", ["git", "status", "--short"])
    capture("worktree_diff", ["git", "diff", "--binary"])
    capture("processes", ["ps", "-eo", "pid,ppid,etimes,pcpu,pmem,comm"])
    capture("disk", ["df", "-h", str(ROOT), "/data1", "/tmp"])
    capture("gpu", ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu", "--format=csv"])
    capture("environment", [sys.executable, "-m", "pip", "freeze"])
    config = yaml.safe_load((ROOT / "configs/studies/tracker_assignment_9trackers.yaml").read_text())
    seeds, trackers = config["rollout_seeds"], config["trackers"]
    if len(set(seeds)) != 5 or len(set(trackers)) != 9 or "gmt_g1" not in trackers:
        raise ValueError("Expected five distinct existing seeds and nine Trackers including GMT")
    tasks, hashes = load_sequences(ROOT)
    write(out / "prompt_only_tasks.json", tasks)
    counts = Counter()
    with (out / "planned_trials.jsonl").open("w") as stream:
        for row in planned_trials(tasks, seeds, trackers):
            counts[row["experiment_id"]] += 1
            stream.write(json.dumps(row) + "\n")
    write(out / "experiment2_plan.json", {
        "sequences": 400, "trackers": trackers, "independent_test_seeds": seeds,
        "independent_test_source": "experiment1 fixed-Tracker trials; no test results used for assignment",
        "assignment_repetitions": 10, "planned_assignment_decisions": 4000,
        "validation_budget_and_seed_groups": "TBD: existing config has five groups, outline requires ten",
        "offline_rollouts_executed_this_run": 0, "incremental_rollouts_executed_this_run": 0})
    assets = audit_assets(ROOT)
    write(out / "asset_hash_audit.json", assets)
    scope = {a["asset_id"]: a for a in assets}
    from task_plan.skill_registry import SkillRegistry
    from execution_runtime.skill_resolver import SkillResolver
    from execution_runtime.transition_candidate_pool import get_active_candidates
    registry, resolver = SkillRegistry.from_yaml(ROOT / "configs/skills.yaml"), SkillResolver()
    actions = {a for t in tasks for a in t["actions"]}
    bridge_actions = {c.action_id for c in get_active_candidates()} | {"stable_stand_bridge"}
    mapping = {}
    for action in sorted(actions | bridge_actions):
        try:
            record = asdict(resolver.resolve_skill(registry, action))
            asset = scope.get(record.get("asset_id"))
            record["in_frozen_asset_scope"] = asset is not None
            record["frozen_snapshot_verified"] = bool(asset and asset["verified"])
            if asset and record.get("resolved_library_root"):
                current = ROOT / record["resolved_library_root"] / record["asset_id"]
                record["runtime_file_hashes"] = {
                    str(Path(f["file"]).relative_to(asset["directory"])):
                    digest(current / Path(f["file"]).relative_to(asset["directory"]))
                    if (current / Path(f["file"]).relative_to(asset["directory"])).is_file() else None
                    for f in asset["files"]}
                record["runtime_matches_frozen_snapshot"] = all(
                    record["runtime_file_hashes"][str(Path(f["file"]).relative_to(asset["directory"]))] == f["expected"]
                    for f in asset["files"])
        except Exception as exc:
            record = {"action_id": action, "status": "resource_failure", "reason": f"{type(exc).__name__}: {exc}"}
        record["roles"] = [role for role, group in (("sequence", actions), ("bridge", bridge_actions)) if action in group]
        mapping[action] = record
    write(out / "action_asset_resolution.json", mapping)
    write(out / "sequence_asset_resolution.json", [
        {"sequence_id": t["task_id"], "actions": [mapping[a] for a in t["actions"]]} for t in tasks])
    from execution_runtime.tracker.registry import TrackerRegistry, TrackerFactory, configure_tracker_selection
    profiles = TrackerRegistry.from_directory(ROOT / "configs/trackers")
    factory = TrackerFactory(profiles, repo_root=ROOT)
    harness = yaml.safe_load((ROOT / "configs/harness.yaml").read_text())
    tracker_reports = {}
    for tracker in trackers:
        profile_path = ROOT / "configs/trackers" / f"{tracker}.yaml"
        profile = yaml.safe_load(profile_path.read_text())
        report = {"profile": profile, "resource_preflight": factory.preflight(tracker)}
        try:
            configure_tracker_selection(harness, tracker)
            report["normal_runtime_interface"] = "available"
        except ValueError as exc:
            report.update(normal_runtime_interface="incompatible", reason=str(exc))
        tracker_reports[tracker] = report
        hashes[str(profile_path.relative_to(ROOT))] = digest(profile_path)
    write(out / "tracker_preflight.json", tracker_reports)
    # This calls only the current sequence scorer, never initialize/execute/track.
    from execution_runtime.orchestrator import HarnessOrchestrator
    from task_plan.skill_plan import SkillPlan, SkillPlanItem
    router = HarnessOrchestrator(None, registry, None, None, harness)
    routing = []
    try:
        for task in tasks:
            directory = out / "routing" / task["task_id"]
            directory.mkdir(parents=True)
            try:
                router._prepare_tracker_sequence_plan(SkillPlan(task["task_id"], [
                    SkillPlanItem(skill=a) for a in task["actions"]]), directory)
                plan = router.tracker_sequence_plan
                routing.append({"sequence_id": task["task_id"], "status": "planned",
                                "tracker_path": plan["planned_tracker_path"],
                                "switches": plan["planned_switch_count"]})
            except Exception as exc:
                routing.append({"sequence_id": task["task_id"], "status": "blocked", "reason": f"{type(exc).__name__}: {exc}"})
    finally:
        router.close()
    write(out / "current_mainline_routing.json", {
        "scope": "Current mainline only; not the nine-Tracker frozen experiment assignments",
        "simulations_started": 0, "records": routing})
    for path in ["AGENTS.md", "agent.md", "Experiments/AGENTS.md", "Experiments/Experimental Outline.md",
                 "Experiments/chore sequence.md", "experiments/TRAJECTORY_SCOPE_3102.md", ASSET_MANIFEST,
                 "configs/skills.yaml", "configs/harness.yaml", "configs/transitions.yaml",
                 "configs/studies/tracker_assignment_9trackers.yaml", "experiments/main_table/data/action_ontology.yaml"]:
        hashes[path] = digest(ROOT / path)
    for directory in ("execution_runtime", "source_adapter", "task_plan"):
        for path in (ROOT / directory).rglob("*.py"):
            hashes[str(path.relative_to(ROOT))] = digest(path)
    for path in [Path(__file__), ROOT / "scripts/tools/run_assignment_study.py", ROOT / "scripts/tools/run_transition_study.py"]:
        hashes[str(path.relative_to(ROOT))] = digest(path)
    for relative in hashes:
        path = ROOT / relative
        if path.suffix in {".py", ".yaml", ".md"}:
            dest = out / "input_snapshot" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
            if digest(dest) != hashes[relative]:
                raise RuntimeError(f"Input changed while snapshotting: {relative}")
    blockers = [
        "GMT native reference/control dimensions are 23/23; normal Runtime requires 29/29; no fabricated wrist control permitted.",
        "Existing assignment runner uses per-skill assignments and five validation groups; outline requires one Tracker per sequence and ten independent assignments.",
        "Existing transition runner uses skill mean MPJPE <=0.15m and MAJE gates; outline requires frame-maximum MPJPE <=0.3m.",
        "Fall rules differ: current harness tilt 120deg / five frames; transition runner 75deg / five frames; assignment evaluator 120deg / one frame plus contacts. Shared action-aware contact rule is undefined.",
        "Freeze validation budget/seeds, common Body Links/native time alignment, transition windows, bridge scope and per-sequence assignments before formal execution."]
    invalid_assets = sum(not a["verified"] for a in assets)
    bad_actions = [a for a in sorted(actions) if mapping[a].get("status") != "available" or not mapping[a].get("in_frozen_asset_scope")]
    if invalid_assets:
        blockers.append(f"{invalid_assets} frozen asset snapshots fail file/hash verification; see asset_hash_audit.json")
    if bad_actions:
        blockers.append(f"{len(bad_actions)} task actions cannot resolve within scope: {bad_actions}")
    drifted_actions = [a for a, r in mapping.items() if r.get("runtime_matches_frozen_snapshot") is False]
    if drifted_actions:
        blockers.append(f"Runtime asset files differ from frozen snapshots for {drifted_actions}; bind verified snapshot paths before execution")
    for tracker, report in tracker_reports.items():
        if not report["resource_preflight"]["available"]:
            blockers.append(f"{tracker}: {report['resource_preflight']['missing']}")
        if report["normal_runtime_interface"] != "available":
            blockers.append(f"{tracker}: {report['reason']}")
    report = {"scope": "precheck only; experiments 1/2/3 in simulation; no Appendix", "status": "blocked_before_formal_run",
              "timestamp": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "commit": commit,
              "python": sys.executable, "platform": platform.platform(), "hashes": hashes,
              "sequences": len(tasks), "sequence_counts": dict(Counter(t["sequence_length"] for t in tasks)),
              "seeds": seeds, "trackers": trackers, "planned_trials": dict(counts),
              "experiment3_planned_boundaries_per_method": 7000, "assignment_decisions_planned": 4000,
              "asset_counts": dict(Counter(a["source"] for a in assets)), "asset_snapshots_verified": 3102-invalid_assets,
              "task_actions": len(actions), "unresolved_or_out_of_scope_actions": bad_actions,
              "current_mainline_routing_counts": dict(Counter(r["status"] for r in routing)),
              "simulations_started": 0, "gradient_updates": 0, "existing_jobs_interrupted": 0,
              "disk_free_gib": shutil.disk_usage(out).free / 2**30, "elapsed_s": time.monotonic()-started,
              "blockers": blockers, "metrics": None, "results_status": "Not evaluated"}
    write(out / "preflight.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "hashes"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
