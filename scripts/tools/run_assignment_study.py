"""Prepare, validate, freeze assignments, run and summarize the current study.

No command launches a background job. 'prepare' and 'preflight' never simulate.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout, redirect_stderr, ExitStack
import copy
import csv
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["HUMASKILL_RECORD"] = "0"
os.environ["CHOREO_TRACKER_INFERENCE_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import yaml

from execution_runtime.validation.assignment_metrics import (
    assignment_stability, body_tracking, fall_evidence, random_assignment, stable_seed, summarize)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def load(path):
    return json.loads(path.read_text())


def prepare(out, config_path):
    from task_plan.skill_registry import SkillRegistry
    from source_adapter.skill import SkillLibraryAdapter
    from execution_runtime.tracker.registry import DEFAULT_ROUTING_CONFIG, reference_fingerprint
    from execution_runtime.canonical import CanonicalReference
    if out.exists() and any(out.iterdir()):
        raise ValueError("Preparation requires a new empty output directory")
    config = yaml.safe_load(config_path.read_text())
    if (config.get("schema_version") != 1 or len(set(config["trackers"])) != len(config["trackers"]) or
            len(config["trackers"]) < 4 or
            config["validation_groups"] < 2 or not config["validation_counts"] or
            any(n < 1 for n in config["validation_counts"]) or
            sorted(set(config["validation_counts"])) != sorted(config["validation_counts"]) or
            config["base_validation_count"] not in config["validation_counts"] or
            not 0 <= config["base_validation_group"] < config["validation_groups"] or
            not np.isfinite(config["tracking_threshold_m"]) or config["tracking_threshold_m"] <= 0):
        raise ValueError("Invalid assignment study design")
    validation_seeds = [stable_seed(config["validation_seed"],g,r) % (2**31)
                        for g,r in itertools.product(range(config["validation_groups"]),range(max(config["validation_counts"])))]
    if len(set(validation_seeds)) != len(validation_seeds) or set(validation_seeds) & set(config["rollout_seeds"]):
        raise ValueError("Validation and test seeds must be disjoint")
    tasks = load(ROOT/config["tasks_file"])
    tasks = [{k: t[k] for k in ("task_id", "prompt", "sequence_length", "actions")} for t in tasks]
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task IDs")
    for length in config["lengths"]:
        subset = [t for t in tasks if t["sequence_length"] == length]
        if len(subset) != config["sequences_per_length"] or any(len(t["actions"]) != length for t in subset):
            raise ValueError(f"Invalid task count/actions for length {length}")
    if len(tasks) != len(config["lengths"])*config["sequences_per_length"]:
        raise ValueError("Unexpected sequence lengths")
    out.mkdir(parents=True, exist_ok=True)
    harness = yaml.safe_load((ROOT/config["harness_file"]).read_text())
    harness["gmt"]["device"] = "cpu"
    harness["runtime"].update(stop_on_failure=True, save_reference_frames=True)
    harness["execution_monitor"]["recovery"]["executable"] = False
    harness["tracker_routing"]["max_switches_per_sequence"] = max(config["lengths"])-1
    registry = SkillRegistry.from_yaml(ROOT/"configs/skills.yaml")
    adapter = SkillLibraryAdapter(harness["skill"]["library_root"], registry,
                                  joint_order=harness["skill"].get("joint_order", "gmt_g1_23"))
    # This study keeps its historical asset sample when the mainline no longer pins a manifest.
    asset_manifest = ROOT / (harness["asset_selection"].get("manifest_path") or "configs/production_assets.json")
    selected = load(asset_manifest)
    assets = {}
    hashes = {}
    actions = {a for t in tasks for a in t["actions"]}
    for action in sorted(actions):
        # Use the exact source chosen by the production asset manifest.
        asset_id = selected.get(action) or registry.get(action).library_entry
        adapter.select(action, asset_id)
        motion = adapter.load_skill(action)
        reference = CanonicalReference(fps=motion.fps, root_pos=motion.root_pos,
                                       root_rot=motion.root_rot, dof_pos=motion.dof_pos)
        assets[action] = {"asset_id": motion.asset_id, "fingerprint": reference_fingerprint(reference),
                          "role": motion.role.skill_type,"frames":len(motion.dof_pos),"fps":motion.fps}
    files = [ROOT/"agent.md", config_path.resolve(), ROOT/config["tasks_file"],
             ROOT/harness["trackers"]["compatibility_matrix"]]
    reference_actions = set(actions)
    stand = (harness.get("initial_stabilization") or {}).get("stand_ready_skill")
    if stand:
        reference_actions.add(stand)
    for action in reference_actions:
        spec = registry.get(action)
        asset = selected.get(action) or spec.library_entry
        base = ROOT/(getattr(spec,"library_root",None) or harness["skill"]["library_root"])/asset
        files.extend(p for p in base.rglob("*") if p.is_file())
    for directory in ("execution_runtime", "task_plan", "source_adapter", "configs"):
        files.extend(p for p in (ROOT/directory).rglob("*") if p.suffix in {".py", ".yaml", ".json"} and p.is_file())
    # Include preparation/bridge references as well as the test skills.
    files.extend(p for p in (ROOT/harness["skill"]["library_root"]).rglob("*")
                 if p.is_file() and p.suffix in {".yaml", ".json", ".npz"})
    files.extend((ROOT/"assets/robots/g1").rglob("*.xml"))
    from execution_runtime.tracker.registry import TrackerRegistry
    profiles = TrackerRegistry.from_directory(ROOT/"configs/trackers")
    for tracker in config["trackers"]:
        if tracker not in profiles.profiles:
            continue
        profile = profiles.get(tracker)
        for value in (profile.checkpoint, profile.secondary_checkpoint, profile.robot_model):
            path = ROOT/value if value else None
            if path and path.is_file():
                files.append(path)
    files.append(Path(__file__).resolve())
    for path in sorted(set(files)):
        hashes[str(path.resolve())] = digest(path)
        if path.suffix == ".py":
            destination = out/"source_snapshot"/path.resolve().relative_to(ROOT)
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,destination)
            if digest(destination) != hashes[str(path.resolve())]:
                raise ValueError(f"Source changed during freezing: {path}")
            hashes[str(destination)] = digest(destination)
    shutil.copyfile(ROOT/"configs/skills.yaml", out/"skills.yaml")
    shutil.copyfile(ROOT/"configs/transitions.yaml", out/"transitions.yaml")
    shutil.copyfile(asset_manifest, out/"production_assets.json")
    shutil.copyfile(ROOT/harness["trackers"]["compatibility_matrix"], out/"original_compatibility_matrix.json")
    (out/"profiles").mkdir()
    for path in (ROOT/"configs/trackers").glob("*.yaml"):
        shutil.copyfile(path,out/"profiles"/path.name)
        hashes[str(out/"profiles"/path.name)] = digest(out/"profiles"/path.name)
    harness["trackers"]["profiles_dir"] = str(out/"profiles")
    harness["asset_selection"]["manifest_path"] = str(out/"production_assets.json")
    (out/"harness.yaml").write_text(yaml.safe_dump(harness, sort_keys=False))
    write(out/"study.json", config)
    write(out/"tasks.json", tasks)
    write(out/"assets.json", assets)
    for path in out.iterdir():
        if path.is_file():
            hashes[str(path)] = digest(path)
    for key in ("threshold_validation_evidence", "fall_rule_evidence", "trace_alignment_evidence"):
        evidence = config.get(key)
        if evidence:
            hashes[str((ROOT/evidence["path"]).resolve())] = evidence["sha256"]
    methods = [f"fixed:{t}" for t in config["trackers"]]+["random", "choreo"]
    from execution_runtime.tracker.registry import _merge_config
    manifest = {"schema_version": 1, "scope": "current adaptive Tracker study; candidate validation precedes admitted sequence testing",
                "hashes": hashes, "methods": methods, "tasks": len(tasks),
                "planned_base_rollouts": len(tasks)*len(config["rollout_seeds"])*len(methods),
                "planned_validation_rollouts": len({a["asset_id"] for a in assets.values()})*len(config["trackers"])*config["validation_groups"]*max(config["validation_counts"]),
                "planned_sensitivity_rollouts": len(tasks)*len(config["rollout_seeds"])*len(config["validation_counts"])*config["validation_groups"] if config.get("include_sensitivity",True) else 0,
                "sensitivity_reuses_base_choreo": True,
                "validation_design": f"{config['validation_groups']} independent pools; nested prefixes {config['validation_counts']} within each pool",
                "runtime_scoring_defaults": DEFAULT_ROUTING_CONFIG,
                "effective_scoring_config": _merge_config(DEFAULT_ROUTING_CONFIG,harness["tracker_routing"]),
                "assignment_design": config.get("assignment_design", "runtime_utility"),
                "tracker_admission_rule": "execution_success_without_slip_or_joint_limit_gates",
                "initial_velocity_impulse_mps": config.get("initial_velocity_impulse_mps", .03),
                "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "python": sys.executable, "platform": platform.platform(), "command": sys.argv}
    write(out/"manifest.json", manifest)
    (out/"worktree_status.txt").write_text(subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True))
    (out/"worktree.patch").write_text(subprocess.check_output(["git", "diff"], cwd=ROOT, text=True))
    (out/"environment.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"], text=True))


def preflight(out, phase="test"):
    from execution_runtime.tracker.registry import TrackerRegistry, TrackerFactory
    config, manifest = load(out/"study.json"), load(out/"manifest.json")
    harness = yaml.safe_load((out/"harness.yaml").read_text())
    registry = TrackerRegistry.from_directory(harness["trackers"]["profiles_dir"])
    factory = TrackerFactory(registry, repo_root=ROOT)
    blockers, profiles = [], {}
    for tracker in config["trackers"]:
        if tracker not in registry.profiles:
            blockers.append(f"Missing tracker profile: {tracker}")
            continue
        profile = registry.get(tracker)
        report = factory.preflight(tracker)
        profiles[tracker] = {"status": profile.status, "resources": report,
                             "upstream_revision": profile.upstream_revision,
                             "checkpoint_sha256": profile.checkpoint_sha256,
                             "secondary_checkpoint_sha256": profile.secondary_checkpoint_sha256}
        admissible_status = {"supported", "candidate"} if phase == "validation" else {"supported"}
        if not profile.enabled or profile.status not in admissible_status:
            blockers.append(f"Tracker not admitted: {tracker} ({profile.status})")
        if not report["available"]:
            blockers.append(f"Tracker resources unavailable: {tracker}")
    for path, expected in manifest["hashes"].items():
        if not Path(path).is_file() or digest(path) != expected:
            blockers.append(f"Frozen input changed/missing: {path}")
    for key in ("threshold_validation_evidence", "fall_rule_evidence", "trace_alignment_evidence"):
        evidence = config.get(key)
        if not evidence:
            # Validation collects the physical evidence; formal comparisons require it.
            if phase == "validation":
                continue
            blockers.append(f"Unresolved protocol: {key}")
        elif str((ROOT/evidence["path"]).resolve()) not in manifest["hashes"]:
            blockers.append(f"Unfrozen evidence: {key}")
        else:
            try:
                proof = load(ROOT/evidence["path"])
                valid = proof.get("verified") is True and proof.get("test_trials_used") == 0
                if key == "threshold_validation_evidence":
                    valid = valid and proof.get("split") == "validation" and proof.get("threshold_m") == config["tracking_threshold_m"]
                else:
                    valid = valid and set(proof.get("trackers",[])) == set(config["trackers"])
                    valid = valid and bool(proof.get("illegal_contact_rule") if key == "fall_rule_evidence" else proof.get("native_timing_review"))
                if not valid:
                    blockers.append(f"Evidence contract not satisfied: {key}")
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                blockers.append(f"Invalid evidence {key}: {exc}")
    harness = yaml.safe_load((out/"harness.yaml").read_text())
    if phase != "validation" and not (out/"assignments.json").exists():
        blockers.append("Independent validation and frozen assignments are not yet available")
    if phase != "validation" and not (out/"rule_comparison.json").exists():
        blockers.append("Independent held-out rule comparison has not been frozen")
    memory = dict(line.split(":",1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(memory["MemAvailable"].split()[0])/1048576
    if available < config["minimum_available_memory_gib"]:
        blockers.append("Insufficient available memory")
    available_disk = shutil.disk_usage(out).free/2**30
    if available_disk < config.get("minimum_available_disk_gib",0):
        blockers.append(f"Insufficient local disk: {available_disk:.1f} GiB free; "
                        f"need {config['minimum_available_disk_gib']} GiB")
    processes = subprocess.check_output(["ps","-eo","pid,comm,pcpu,pmem"], text=True)
    (out/"process_snapshot.txt").write_text(processes)
    report = {"ready": not blockers, "blockers": blockers, "trackers": profiles,
              "available_memory_gib": available, "available_disk_gib":available_disk,
              "phase":phase, "simulations_started": 0,
              "planned_base_rollouts": manifest["planned_base_rollouts"]}
    write(out/"preflight.json", report)
    return report


def jobs(out, phase):
    c, assets = load(out/"study.json"), load(out/"assets.json")
    if phase == "sensitivity" and not c.get("include_sensitivity",True):
        return
    if phase == "validation":
        # Deduplicate aliases for the same SkillMotion.
        unique = {v["asset_id"]: a for a, v in sorted(assets.items())}
        for asset, action in sorted(unique.items()):
            for group, repeat, tracker in itertools.product(range(c["validation_groups"]), range(max(c["validation_counts"])), c["trackers"]):
                yield {"phase": phase, "method": f"fixed:{tracker}", "actions": [action],
                       "asset_id": asset, "group": group, "repeat": repeat,
                       "seed": stable_seed(c["validation_seed"], group, repeat) % (2**31),
                       "task_id": asset, "sequence_length": 1}
    else:
        variants = ([(m, c["base_validation_count"], c["base_validation_group"])
                     for m in load(out/"manifest.json")["methods"]] if phase == "test" else
                    [("choreo", n, g) for n, g in itertools.product(c["validation_counts"], range(c["validation_groups"]))])
        for task, seed, (method, count, group) in itertools.product(load(out/"tasks.json"), c["rollout_seeds"], variants):
            yield {**task, "phase": "test", "method": method, "seed": seed,
                   "validation_count": count, "group": group}


def key(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()


def records(out):
    rows = {}
    for path in sorted((out/"workers").glob("*/raw.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["trial_key"] in rows:
                raise ValueError(f"Duplicate raw record: {row['trial_key']}")
            rows[row["trial_key"]] = row
    return rows


def freeze_assignments(out):
    from dataclasses import replace
    from execution_runtime.tracker.registry import TrackerRegistry, _action_category
    from execution_runtime.tracker.assignment import rank_skill_trackers, summarize_skill_validation
    c, assets, rows = load(out/"study.json"), load(out/"assets.json"), records(out)
    profile_dir = yaml.safe_load((out/"harness.yaml").read_text()).get("trackers",{}).get("profiles_dir",ROOT/"configs/trackers")
    registry = TrackerRegistry.from_directory(profile_dir)
    registry.keep_enabled(c["trackers"])
    # This registry evaluates a mathematical comparator only. Its copies are
    # never passed to a factory/router and do not admit candidate controllers.
    analytical = TrackerRegistry([replace(p,status="supported") for p in registry.profiles.values()],
                                  default_tracker_id=registry.default_tracker_id)
    expected = list(jobs(out,"validation"))
    if any(key(j) not in rows for j in expected):
        raise ValueError("Independent validation is incomplete; test data are never used for assignment")
    if any(rows[key(j)].get("failure_category") in {"resource","runtime","timeout"} for j in expected):
        raise ValueError("Validation has infrastructure failures; preserve them and resolve before a new study")
    indexed = {}
    for job in expected:
        indexed.setdefault((job["asset_id"],job["method"],job["group"]),[]).append(rows[key(job)])
    assignments, matrices = {}, {}
    rules = c.get("candidate_rules",["success_then_tracking","runtime_utility"])
    routing = yaml.safe_load((out/"harness.yaml").read_text())["tracker_routing"]
    routing = {**routing,"autonomous":False}
    for count, group in itertools.product(c["validation_counts"], range(c["validation_groups"])):
        matrix = {"schema_version": 1, "skills": {}}
        by_rule = {rule:{} for rule in rules}
        compatible = {}
        for action, asset in assets.items():
            asset_id = asset["asset_id"]
            if asset_id in compatible:
                continue
            tracker_records = {}
            for tracker in c["trackers"]:
                subset = [r for r in indexed[asset_id,f"fixed:{tracker}",group] if r["repeat"] < count]
                tracker_records[tracker] = {
                    **summarize_skill_validation(subset),
                    "checkpoint_sha256": registry.get(tracker).checkpoint_sha256,
                    **{field: float(np.mean([r[field] for r in subset if r.get(field) is not None]))
                       if any(r.get(field) is not None for r in subset) else None
                       for field in ("tracking_error_mean", "foot_slip_mean_mps", "joint_limit_violation_frame_ratio")}}
            scores = analytical.score_candidates(_action_category(action), tracker_records,
                       config=routing,allowed_tracker_ids=c["trackers"],allow_unclassified=True)
            for score in scores:
                tracker_records[score["tracker_id"]]["utility"] = score["utility"]
            # Identical, measured compatibility pool for every selection method.
            compatible[asset_id] = [r["tracker_id"] for r in rank_skill_trackers(tracker_records)]
            for rule in rules:
                ranking = rank_skill_trackers(tracker_records,rule)
                by_rule[rule][asset_id] = ranking[0]["tracker_id"] if ranking else None
            matrix["skills"][asset_id] = {"action_id": action, "category": _action_category(action),
                "skill_fingerprint": asset["fingerprint"], "trackers": tracker_records}
        cost = sum(rows[key(j)]["elapsed_s"] for j in expected if j["group"] == group and j["repeat"] < count)
        random_chosen = {asset:None for asset,pool in compatible.items() if not pool}
        random_chosen.update(random_assignment({a:p for a,p in compatible.items() if p},c["random_assignment_seed"]))
        assignments[f"v{count}_g{group}"] = {"by_rule":by_rule,"random":random_chosen,
            "compatible": compatible, "validation_cost_s": cost}
        # Keep preparation/bridge evidence; test-skill assignments above use
        # only the independent validation pool, never historical test outcomes.
        auxiliary = load(out/"original_compatibility_matrix.json") if (out/"original_compatibility_matrix.json").exists() else {"skills":{}}
        auxiliary["skills"] = {**auxiliary["skills"],**matrix["skills"]}
        auxiliary["schema_version"] = 1
        matrices[out/f"matrices/v{count}_g{group}.json"] = auxiliary
    comparison = {}
    base_count = c["base_validation_count"]
    asset_ids = sorted({a["asset_id"] for a in assets.values()})
    for rule in rules:
        count, successes, rejected = 0, 0, 0
        errors = []
        for group in range(c["validation_groups"]):
            # Cyclic held-out folds: selection and evaluation seeds are disjoint.
            heldout = (group+1)%c["validation_groups"]
            for asset_id in asset_ids:
                tracker = assignments[f"v{base_count}_g{group}"]["by_rule"][rule][asset_id]
                count += max(c["validation_counts"])
                if tracker is None:
                    rejected += max(c["validation_counts"])
                    continue
                for row in indexed[asset_id,f"fixed:{tracker}",heldout]:
                    successes += bool(row["success"])
                    metric = row.get("selection_metrics",row.get("metrics",{}))
                    if metric.get("mpjpe_m") is not None and metric.get("velocity_error_mps") is not None:
                        errors.append(metric)
        comparison[rule] = {"success_rate":successes/count,"planned_skill_evaluations":count,
            "successes":successes,"rejected_selections":rejected,"tracking_evaluations":len(errors),
            "mpjpe_m":float(np.mean([m["mpjpe_m"] for m in errors])) if errors else None,
            "velocity_error_mps":float(np.mean([m["velocity_error_mps"] for m in errors])) if errors else None,
            "stability_by_count":{str(n):assignment_stability([assignments[f"v{n}_g{g}"]["by_rule"][rule]
                for g in range(c["validation_groups"])]) for n in c["validation_counts"]}}
    selected = min(rules,key=lambda rule:(-comparison[rule]["success_rate"],
        comparison[rule]["mpjpe_m"] if comparison[rule]["mpjpe_m"] is not None else float("inf"),
        comparison[rule]["velocity_error_mps"] if comparison[rule]["velocity_error_mps"] is not None else float("inf"),
        rules.index(rule)))
    for value in assignments.values():
        value.update(choreo=value["by_rule"][selected],selected_rule=selected)
    rule_report = {"selected_rule":selected,"comparison":comparison,"selection_count":base_count,
        "scope":"Held-out single-skill validation replay, not sequence SSR or extra physical rollouts",
        "decision":"Maximize held-out SR, then minimize MPJPE, then velocity; exact tie follows preregistered rule order",
        "folds":f"Select from group g prefixes; evaluate on all {max(c['validation_counts'])} repeats of group (g+1) mod {c['validation_groups']}",
        "test_results_used":False,"runtime_utility_priors":"none; source-asset records and frozen runtime weights/scales"}
    destination = out/"assignments.json"
    frozen = {destination:assignments,out/"rule_comparison.json":rule_report,**matrices}
    for path, value in frozen.items():
        if path.exists() and load(path) != value:
            raise ValueError(f"Frozen assignment input already exists and differs: {path}")
    for path, value in frozen.items():
        if not path.exists():
            write(path,value)
    hashes = {str(p):digest(p) for p in frozen}
    hashes.update({str(p):digest(p) for p in (out/"workers").glob("*/raw.jsonl")
                   if any(json.loads(line).get("phase") == "validation" for line in p.read_text().splitlines())})
    if (out/"assignment_hashes.json").exists() and load(out/"assignment_hashes.json") != hashes:
        raise ValueError("Frozen assignment hashes differ")
    if not (out/"assignment_hashes.json").exists():
        write(out/"assignment_hashes.json", hashes)


class Capture:
    """Record native physics poses and the actual references at the adapter boundary."""
    def __init__(self, harness, directory):
        import mujoco
        self.harness, self.directory, self.segments = harness, directory, []
        self.actual, self.reference, self.dts = [], [], []
        self.heights, self.tilts, self.illegal_contacts = [], [], []
        self.impulse = None
        common = mujoco.MjModel.from_xml_path(str(ROOT/"assets/robots/g1/g1.xml"))
        self.names = [mujoco.mj_id2name(common,mujoco.mjtObj.mjOBJ_BODY,i)
                      for i in range(1,common.nbody) if i == 1 or common.body_dofnum[i] > 0]
        factory_object = getattr(harness.tracker_adapter, "factory", None)
        if factory_object is None:
            self.wrap(harness.tracker_adapter)
            return
        create = factory_object.create
        wrapped = set()
        def factory(tracker):
            adapter = create(tracker)
            if id(adapter) not in wrapped:
                wrapped.add(id(adapter))
                self.wrap(adapter)
            return adapter
        harness.tracker_adapter.factory.create = factory

    def wrap(self, adapter):
        import mujoco
        from execution_runtime.tracker.gmt_runner import _ReferenceSampler
        from execution_runtime.tracker.external import reference_to_g1_29, G1_29_JOINT_NAMES
        track = adapter.track
        def capture(reference, **kwargs):
            index = len(self.segments)
            path = self.directory/f"native_{index}.npz"
            actual, target = [], []
            spec = adapter.spec
            context = kwargs.get("tracker_context") or {}
            study = (getattr(self.harness, "config", {}) or {}).get("assignment_study", {})
            if self.impulse is None and study and context.get("segment_type") == "skill":
                from dataclasses import replace
                state = adapter.get_state()
                bound = study["initial_velocity_impulse_mps"]
                delta = np.r_[np.random.default_rng(study["seed"]).uniform(-bound,bound,2),0.]
                adapter.reset(replace(state,root_lin_vel=np.asarray(state.root_lin_vel)+delta))
                self.impulse = delta.tolist()
            model = (adapter.runner.model if spec.adapter_type == "gmt" else
                     mujoco.MjModel.from_xml_path(str(ROOT/spec.robot_model)))
            ids = [mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,n) for n in self.names]
            if any(i < 0 for i in ids):
                raise ValueError(f"Common body names missing in {spec.name}")
            data, refdata = mujoco.MjData(model), mujoco.MjData(model)
            event_start = len(self.heights)
            torso = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"torso_link")
            if torso < 0:
                raise ValueError("Common torso link is missing")
            def positions(qpos, dest):
                dest.qpos[:] = qpos
                mujoco.mj_forward(model, dest)
                if dest is data:
                    self.heights.append(float(qpos[2]))
                    self.tilts.append(float(np.arccos(np.clip(dest.xmat[torso].reshape(3,3)[2,2],-1,1))))
                    illegal = False
                    feet = {"left_ankle_roll_link","right_ankle_roll_link"}
                    for contact in dest.contact[:dest.ncon]:
                        a,b = (int(model.geom_bodyid[g]) for g in (contact.geom1,contact.geom2))
                        other = b if a == 0 else a if b == 0 else -1
                        if other in ids and self.names[ids.index(other)] not in feet:
                            illegal = True
                    self.illegal_contacts.append(illegal)
                return dest.xpos[ids].copy()
            if spec.adapter_type == "gmt":
                runner = adapter.runner
                sampler = _ReferenceSampler(reference.with_joint_order("gmt_g1_23").to_reference_frames())
                previous = kwargs.get("step_callback")
                def sample(**event):
                    pos, quat, joints, _ = runner._sample_reference_at_step(sampler,event["step"])
                    qpos = runner.data.qpos.copy()
                    qpos[:3], qpos[3:7], qpos[7:] = pos, quat[[3,0,1,2]], joints
                    actual.append(positions(runner.data.qpos,data))
                    target.append(positions(qpos,refdata))
                    if previous:
                        previous(**event)
                kwargs["step_callback"] = sample
            else:
                kwargs["trajectory_output_path"] = str(path)
            try:
                result = track(reference, **kwargs)
            except Exception:
                if actual:
                    self.actual.extend(actual)
                    self.reference.extend(target)
                    self.dts.append(1/spec.control_frequency_hz)
                    np.savez_compressed(self.directory/f"bodies_{index}_partial.npz",
                        executed=actual,reference=target,dt=1/spec.control_frequency_hz,body_names=self.names)
                raise
            if spec.adapter_type != "gmt" and result.num_frames:
                native = np.load(path,allow_pickle=False)["qpos"]
                refs = reference_to_g1_29(reference, spec.control_frequency_hz)["qpos"]
                if len(native) > len(refs) or len(native) != result.num_frames:
                    raise ValueError("Native trace exceeds reference; alignment must be audited")
                joint_ids = [mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in G1_29_JOINT_NAMES]
                if any(i < 0 for i in joint_ids):
                    raise ValueError("Named native G1 joints missing")
                addresses = [int(model.jnt_qposadr[i]) for i in joint_ids]
                for qpos, ref in zip(native, refs):
                    qref = model.qpos0.copy()
                    qref[:7], qref[addresses] = ref[:7], ref[7:]
                    if len(qpos) == 36:
                        # External workers export canonical named G1-29 poses.
                        qnative = model.qpos0.copy()
                        qnative[:7], qnative[addresses] = qpos[:7], qpos[7:]
                        qpos = qnative
                    actual.append(positions(qpos,data))
                    target.append(positions(qref,refdata))
            metric = body_tracking(actual,target,1/spec.control_frequency_hz) if actual else None
            if actual:
                self.actual.extend(actual)
                self.reference.extend(target)
                self.dts.append(1/spec.control_frequency_hz)
                np.savez_compressed(self.directory/f"bodies_{index}.npz", executed=actual,reference=target,
                    dt=1/spec.control_frequency_hz,body_names=self.names,
                    root_height=self.heights[event_start:],torso_tilt_rad=self.tilts[event_start:],
                    illegal_common_body_ground_contact=self.illegal_contacts[event_start:])
            raw_metrics = ((result.diagnostics or {}).get("tracker_report") or {}).get("metrics",{})
            self.segments.append({"tracker": spec.name, "metrics": metric,
                "segment_type": context.get("segment_type"),
                "success": result.success, "reason": result.failed_reason,
                "native_metrics": (vars(result.metrics) if result.metrics else {})
                                  if spec.adapter_type == "gmt" else raw_metrics})
            return result
        adapter.track = capture


def episode(out, job, directory, validation_factory=None):
    from execution_runtime.orchestrator import HarnessOrchestrator
    from execution_runtime.tracker.registry import configure_tracker_selection
    from execution_runtime.tracker.assignment import SkillAssignmentRouter
    from execution_runtime.tracker.assignment import FixedTrackerValidationAdapter, AssignmentRejected
    from execution_runtime.tracker.registry import TrackerRegistry, TrackerFactory
    from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
    from task_plan.skill_plan import SkillPlan, SkillPlanItem
    from task_plan.skill_registry import SkillRegistry
    from execution_runtime.transition.registry import TransitionRegistry
    c = load(out/"study.json")
    config = yaml.safe_load((out/"harness.yaml").read_text())
    config["runtime"]["output_root"] = str(directory/"runtime")
    method = job["method"]
    validating = job["phase"] == "validation"
    if validating:
        # Explicit candidate evidence collection; production routing stays closed.
        config["tracker_routing"].update(enabled=False,autonomous=False)
        config["trackers"]["default_tracker_id"] = method.split(":",1)[1]
    else:
        config = configure_tracker_selection(config,method.split(":",1)[1] if method.startswith("fixed:") else "auto")
    config["assignment_study"] = {"seed":job["seed"],
        "initial_velocity_impulse_mps":c.get("initial_velocity_impulse_mps",.03)}
    group = f"v{job.get('validation_count',c['base_validation_count'])}_g{job['group']}"
    config["trackers"]["compatibility_matrix"] = str(out/(f"matrices/{group}.json" if job["phase"] == "test" else "original_compatibility_matrix.json"))
    runner = None
    harness = None
    started = time.monotonic()
    row = {**job, "trial_key":key(job), "success":False,"completed":False,"fall":False,"metrics":{},
           "scope":"independent offline validation; candidate engineering evidence" if validating else "paired sequence test",
           "tracking_threshold_m":c["tracking_threshold_m"],
           "success_threshold_status":"candidate_pending_independent_review" if validating else "frozen"}
    previous = signal.getsignal(signal.SIGALRM)
    def timeout(*args):
        raise TimeoutError("Frozen episode wall-clock budget exceeded")
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(c["episode_timeout_s"])
    capture = None
    owned_adapter = None
    try:
        random.seed(job["seed"])
        np.random.seed(job["seed"])
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(job["seed"])
        if not method.startswith("fixed:"):
            config["trackers"]["enabled_tracker_ids"] = c["trackers"]
        needs_gmt = (method == "fixed:gmt_g1" if validating else "gmt_g1" in config["trackers"]["enabled_tracker_ids"])
        if needs_gmt and validation_factory is None:
            runner = GMTTrackingRunner(gmt_root=ROOT,robot="g1",device="cpu",
                model_path=ROOT/config["gmt"]["model_path"],policy_path=ROOT/config["gmt"]["policy_path"],
                fall_config=config["fall_detection"],render=False)
        if validating:
            if validation_factory is None:
                catalog = TrackerRegistry.from_directory(config["trackers"]["profiles_dir"])
                factory = TrackerFactory(catalog,repo_root=ROOT,gmt_runner=runner,worker_log_root=directory/"workers")
            else:
                factory = validation_factory
            native = factory.create(method.split(":",1)[1])
            owned_adapter = FixedTrackerValidationAdapter(native,purpose="offline_skill_validation")
        harness = HarnessOrchestrator(runner,SkillRegistry.from_yaml(out/"skills.yaml"),
            TransitionRegistry.from_yaml(out/"transitions.yaml"),None,config,tracker_adapter=owned_adapter)
        if owned_adapter:
            from execution_runtime.canonical import CanonicalReference
            stand = harness.skill_adapter.load_skill(config["initial_stabilization"]["stand_ready_skill"])
            owned_adapter.initial_reference = CanonicalReference(fps=stand.fps,root_pos=stand.root_pos,
                root_rot=stand.root_rot,dof_pos=stand.dof_pos).to_reference_frames()
        if not method.startswith("fixed:"):
            old = harness.tracker_adapter
            router = SkillAssignmentRouter(old.registry,old.factory,old.matrix,
                      assignments=load(out/"assignments.json")[group][method],
                      routing_config=old.routing_config,handoff_config=old.handoff_config)
            harness.tracker_adapter = router
        write(directory/"effective_config.json",config)
        capture = Capture(harness,directory)
        results = harness.execute(SkillPlan(task_id=key(job),sequence=[SkillPlanItem(skill=a) for a in job["actions"]]))
        reasons = [str(r.failed_reason or "") for r in results if not r.success]
        skill_results = [r for r in results if r.segment_type == "skill"]
        row["completed"] = (bool(results) and all(r.success for r in results)
                            and [r.skill_name for r in skill_results] == job["actions"])
        assets = load(out/"assets.json")
        if any(r.asset_id != assets[r.skill_name]["asset_id"] for r in skill_results):
            raise ValueError("Executed asset differs from the frozen SkillMotion")
        from execution_runtime.tracker.registry import reference_fingerprint
        from execution_runtime.canonical import CanonicalReference
        for result in skill_results:
            motion = harness.skill_adapter.load_skill(result.skill_name)
            fingerprint = reference_fingerprint(CanonicalReference(
                fps=motion.fps,root_pos=motion.root_pos,root_rot=motion.root_rot,dof_pos=motion.dof_pos))
            if fingerprint != assets[result.skill_name]["fingerprint"]:
                raise ValueError("Executed SkillMotion content differs from the frozen input")
        row["fall_evidence"] = fall_evidence(capture.heights,capture.tilts,capture.illegal_contacts)
        row["fall"] = row["fall_evidence"]["fall"]
        if capture.actual:
            if len(set(capture.dts)) != 1:
                raise ValueError("Mixed sampling frequencies require explicit resampling")
            row["metrics"] = body_tracking(capture.actual,capture.reference,capture.dts[0])
        row["success"] = row["completed"] and not row["fall"] and bool(row["metrics"]) and row["metrics"]["e_max_m"] <= c["tracking_threshold_m"]
        row["failure_category"] = None if row["success"] else "physical" if row["fall"] else "semantic"
        row["failure_reasons"] = reasons
        skill_metrics = [s["metrics"] for s in capture.segments
                         if s["segment_type"] == "skill" and s["metrics"]]
        count_frames = sum(m["frames"] for m in skill_metrics)
        if count_frames:
            count_vel = sum(m["velocity_frames"] for m in skill_metrics)
            row["selection_metrics"] = {"mpjpe_m":sum(m["mpjpe_m"]*m["frames"] for m in skill_metrics)/count_frames,
                "velocity_error_mps":sum((m["velocity_error_mps"] or 0)*m["velocity_frames"] for m in skill_metrics)/count_vel if count_vel else None}
        for result in results:
            report = (result.diagnostics or {}).get("tracker_report") or {}
            classes = [a.get("failure_class") for a in report.get("attempts", [])]+[report.get("failure_class")]
            if "resource" in classes:
                row.update(success=False,failure_category="resource")
                break
            if "runtime" in classes:
                row.update(success=False,failure_category="runtime")
        native = [s["native_metrics"] for s in capture.segments]
        for dest, source in (("tracking_error_mean","maje"),("foot_slip_mean_mps","foot_sliding_mean_mps"),("joint_limit_violation_frame_ratio","joint_limit_violation_frame_ratio")):
            values = [m[source] for m in native if source in m]
            row[dest] = float(np.mean(values)) if values else None
    except Exception as exc:
        row.update(failure_category="semantic" if isinstance(exc,AssignmentRejected) else "resource" if isinstance(exc,(FileNotFoundError,MemoryError,ModuleNotFoundError)) else "timeout" if isinstance(exc,TimeoutError) else "runtime",
                   error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc())
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,previous)
        if capture:
            row["initial_velocity_impulse_mps"] = capture.impulse
            row["fall_evidence"] = fall_evidence(capture.heights,capture.tilts,capture.illegal_contacts)
            row["fall"] = row["fall_evidence"]["fall"]
            if capture.actual and not row["metrics"] and len(set(capture.dts)) == 1:
                try:
                    row["metrics"] = body_tracking(capture.actual,capture.reference,capture.dts[0])
                except ValueError as exc:
                    row["partial_metrics_error"] = str(exc)
            write(directory/"segments.json",capture.segments)
            row["executed_trackers"] = [s["tracker"] for s in capture.segments]
        try:
            if harness:
                harness.close()
            if owned_adapter and validation_factory is None:
                owned_adapter.close()
            elif not harness and runner:
                runner.close()
        except Exception as exc:
            row.update(success=False,failure_category="runtime",cleanup_error=f"{type(exc).__name__}: {exc}")
    row["elapsed_s"] = time.monotonic()-started
    write(directory/"episode.json",row)
    return row


def run(out, phase, shards, shard):
    report = preflight(out,phase)
    if not report["ready"]:
        raise ValueError("Study blocked; see preflight.json (no simulation started)")
    if phase != "validation":
        for path, expected in load(out/"assignment_hashes.json").items():
            if digest(path) != expected:
                raise ValueError(f"Frozen assignment input changed: {path}")
    # One worker per study/host; sharding partitions deterministic jobs, not permission to oversubscribe.
    with (out/"run.lock").open("a") as lock, ExitStack() as cleanup:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        worker = out/f"workers/{phase}_{shards}_{shard}"
        worker.mkdir(parents=True,exist_ok=True)
        validation_factory = None
        if phase == "validation":
            from execution_runtime.tracker.registry import TrackerFactory, TrackerRegistry
            from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
            config = yaml.safe_load((out/"harness.yaml").read_text())
            runner = GMTTrackingRunner(gmt_root=ROOT,robot="g1",device="cpu",
                model_path=ROOT/config["gmt"]["model_path"],policy_path=ROOT/config["gmt"]["policy_path"],
                fall_config=config["fall_detection"],render=False)
            validation_factory = TrackerFactory(
                TrackerRegistry.from_directory(config["trackers"]["profiles_dir"]),repo_root=ROOT,
                gmt_runner=runner,worker_log_root=worker/"native_workers")
            cleanup.callback(validation_factory.close)
        done = records(out)
        planned = sum(1 for _ in jobs(out,phase))
        def status():
            subset = [r for r in done.values() if r["phase"] == ("validation" if phase == "validation" else "test")]
            write(worker/"status.json",{"phase":phase,"planned_phase_jobs":planned,"recorded":len(subset),
                "successes":sum(r["success"] for r in subset),"falls":sum(r["fall"] for r in subset),
                "by_method":{method:{"recorded":sum(r["method"] == method for r in subset),
                    "successes":sum(r["success"] for r in subset if r["method"] == method)}
                    for method in sorted({r["method"] for r in subset})}})
        status()
        for job in jobs(out,phase):
            trial_key = key(job)
            if int(trial_key,16)%shards != shard or trial_key in done:
                continue
            if int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")))/1048576 < load(out/"study.json")["minimum_available_memory_gib"]:
                raise MemoryError("Available memory below study budget; no episode launched")
            directory = out/"episodes"/trial_key
            directory.mkdir(parents=True,exist_ok=True)
            # Recover a completed atomic episode after an interrupted JSONL append.
            if (directory/"episode.json").exists():
                row = load(directory/"episode.json")
            else:
                if any(directory.iterdir()):
                    raise ValueError(f"Interrupted episode evidence retained: {directory}; choose a new study, do not overwrite")
                with (directory/"stdout.log").open("w") as stdout, (directory/"stderr.log").open("w") as stderr:
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        row = episode(out,job,directory,validation_factory=validation_factory)
            with (worker/"raw.jsonl").open("a") as stream:
                stream.write(json.dumps(row,allow_nan=False)+"\n")
                stream.flush()
                os.fsync(stream.fileno())
            done[trial_key] = row
            if len(done) <= 10 or len(done)%25 == 0:
                status()
            if row.get("failure_category") in {"resource","runtime","timeout"}:
                status()
                raise RuntimeError(f"Worker stopped after recorded infrastructure failure: {trial_key}")
        status()


def aggregate(out):
    c, rows = load(out/"study.json"), records(out)
    base_jobs = list(jobs(out,"test"))
    tables = []
    for method, length in itertools.product(load(out/"manifest.json")["methods"], c["lengths"]):
        expected = [j for j in base_jobs if j["method"] == method and j["sequence_length"] == length]
        subset = [rows[key(j)] for j in expected if key(j) in rows]
        tables.append({"method":method,"length":length,**summarize(subset,len(expected))})
    sensitivity = []
    assignments = load(out/"assignments.json") if (out/"assignments.json").exists() else None
    sensitivity_jobs = list(jobs(out,"sensitivity"))
    for count in c["validation_counts"] if c.get("include_sensitivity",True) else []:
        expected = [j for j in sensitivity_jobs if j["validation_count"] == count]
        subset = [rows[key(j)] for j in expected if key(j) in rows]
        groups = [assignments[f"v{count}_g{g}"] for g in range(c["validation_groups"])] if assignments else []
        sensitivity.append({"validation_count":count,**summarize(subset,len(expected)),
            "assignment_stability": assignment_stability([g["choreo"] for g in groups]) if groups else None,
            "validation_cost_s":sum(g["validation_cost_s"] for g in groups) if groups else None})
    overall = []
    for method in load(out/"manifest.json")["methods"]:
        expected = [j for j in base_jobs if j["method"] == method]
        overall.append({"method":method,**summarize([rows[key(j)] for j in expected if key(j) in rows],len(expected))})
    report = {"base":tables,"overall":overall,"sensitivity":sensitivity,"oracle_gap_pp":None,
              "oracle_status":"Optional independent oracle not computed",
              "validation_records":sum(r["phase"] == "validation" for r in rows.values())}
    write(out/"results/summary.json",report)
    fields = ["method","length","planned","recorded","missing","complete","ssr_percent","mpjpe_m","velocity_error_mps","fall_rate_percent","tracking_episodes"]
    with (out/"results/base.csv").open("w") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(tables)
    with (out/"results/tracking.csv").open("w") as stream:
        writer = csv.DictWriter(stream,fieldnames=[f for f in fields if f != "length"],extrasaction="ignore")
        writer.writeheader()
        writer.writerows(overall)
    with (out/"results/ssr.csv").open("w") as stream:
        fields = ["method",*[f"SSR@{length}" for length in c["lengths"]]]
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows({"method":method,**{f"SSR@{r['length']}":r["ssr_percent"] if r["complete"] else "pending"
                         for r in tables if r["method"] == method}} for method in load(out/"manifest.json")["methods"])
    with (out/"results/sensitivity.csv").open("w") as stream:
        fields = ["validation_count","planned","recorded","complete","ssr_percent","mpjpe_m","fall_rate_percent","validation_cost_s","assignment_stability"]
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sensitivity)
    lines = ["实验 2：Tracker Assignment", "",
        f"基础六组记录 {sum(r['recorded'] for r in overall)}/{sum(r['planned'] for r in overall)}。",
        "未完成时 summary.json 中的比例仅为已记录成功/跌倒数除以计划总数，不是最终实验结果。",
        "MPJPE 与速度误差按每次 rollout 已观测前缀计算，再做 episode 等权平均；失败前缀保留，缺失数量单列。",
        "共同评价具名 G1 body link，Root 定义原点但不纳入 J，不做朝向对齐。准备段和转场均纳入。",
        "敏感性实验共 40000 次，复用基础 CHOREO 的 2000 次，基础与敏感性合计 50000 次唯一 rollout。",
        "独立验证为每个 SkillMotion–Tracker 组合 5×20=100 次，各组内 V3/5/10 使用同一池的嵌套前缀。",
        "验证成本为实际 episode 墙钟秒数（含初始化），不是 GPU 时间；各 V 的前缀成本不能相加当总成本。",
        "Oracle 未运行，Gap 留空。方法由独立验证比较冻结，不预设分层规则或加权评分更优。"]
    (out/"results/evaluation.txt").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["prepare","preflight","validation","calibrate","assign","test","sensitivity","aggregate"])
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/studies/tracker_assignment.yaml")
    parser.add_argument("--num-shards",type=int,default=1)
    parser.add_argument("--shard-id",type=int,default=0)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        parser.error("Need 0 <= shard-id < positive num-shards")
    os.chdir(ROOT)
    out = args.output_dir.resolve()
    if args.mode in {"validation","calibrate","test","sensitivity"}:
        import tempfile
        (out/"tmp").mkdir(parents=True,exist_ok=True)
        os.environ["TMPDIR"] = str(out/"tmp")
        tempfile.tempdir = str(out/"tmp")
        os.environ["CHOREO_TRACKER_SOURCE_ROOT"] = str(out/"source_snapshot")
    if args.mode == "prepare":
        prepare(out,args.config)
        print(json.dumps(preflight(out),ensure_ascii=False,indent=2))
    elif args.mode == "preflight":
        report = preflight(out)
        print(json.dumps(report,ensure_ascii=False,indent=2))
        return 0 if report["ready"] else 2
    elif args.mode == "assign":
        freeze_assignments(out)
    elif args.mode == "aggregate":
        aggregate(out)
    elif args.mode == "calibrate":
        run(out,"validation",args.num_shards,args.shard_id)
        freeze_assignments(out)
        aggregate(out)
    else:
        run(out,args.mode,args.num_shards,args.shard_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
