#!/usr/bin/env python
"""Mainline-400 transition ablation and robustness study on CHOREO v3.

Everything here follows the CHOREO v3 row of the paper: frozen
``outputs/outline_transition_nogmt_20261105_v3`` inputs (the 8-tracker,
no-GMT run whose CHOREO arm is 1916/2000 = 95.80%), the same 400 mainline
sequences, seeds 11/23/37/53/71, and the frozen group-0 Tracker assignment.
Full CHOREO is reused from that run; every other arm is executed here.

  ablation    reused: Full = v3 ``episodes/transition`` choreo rows
              new: B1a, B1b, B1c, B1d, A_wo_compat, A_wo_continuity
              tasks: the 399 sequences with a v3 assigned Tracker
  robustness  new: R_<method>_<0p0|0p3|0p6|0p9>, method in
              choreo, B1a, fixed_stand_bridge, fixed_hermite
              tracker: the frozen v3 group-0 assignment, i.e. CHOREO's
              normal per-sequence routing; every tracker worker applies
              the same mid-segment velocity schedule
              tasks: the 399 v3-assigned sequences x 5 seeds = 1995 executed;
              the analyzer adds the one sequence without an eligible tracker
              (Eq. (2) empty pool) as a failure in every arm, so each
              method/intensity is reported over 400 x 5 = 2000 trials

Each trial is one ``run_transition_ablation.py episode`` process, so trial
semantics are identical to Part B.  This module adds the variant table, the
input snapshot and a CPU/GPU job pool.

Commands: prepare | pool | status
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_transition_ablation as rta  # noqa: E402
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # noqa: E401,E402
from choreo_paths import OUTPUTS  # noqa: E402

ROOT = rta.ROOT
# CHOREO v3: the 8-tracker, no-GMT run whose CHOREO row is the paper's v3 row.
# Resolved under $CHOREO_OUTPUTS (default <repo>/outputs); see choreo_paths.py.
FROZEN = OUTPUTS / "outline_transition_nogmt_20261105_v3"
# Earlier v4 provenance (GMT-inclusive). Kept only for the historical
# 'gmt_v3' / 'gmt_assigned' scopes, which no formal variant uses: every
# ablation and robustness arm runs on the 'assigned' scope with CHOREO's
# frozen v3 group-0 tracker assignment, and the velocity perturbation is
# applied by every tracker worker (external.py / gmt_runner.py).
V4_REFERENCE = OUTPUTS / "outline_prepared_20261102_v4"
SEEDS, LENGTHS = rta.SEEDS, rta.LENGTHS
# History:
#   ..._20261113_v3  v4-provenance run (reused v4 Full, 327 assigned tasks)
#   this protocol    CHOREO v3 provenance (reused v3 Full, 399 assigned tasks)
PROTOCOL = "mainline400_choreo_routing_ablation_robustness_20261114_v1"
DEFAULT_ROOT = OUTPUTS / PROTOCOL
RUNNER = ROOT / "scripts/tools/run_transition_ablation.py"
INTENSITIES = (0.3, 0.6, 0.9)
PERTURBATION_SEED = 20261110  # same kick schedule as Part B B2
ROBUST_METHODS = ("choreo", "B1a", "fixed_stand_bridge", "fixed_hermite")
ABLATION_OVERRIDES = {
    # Same switches as final_93p8_scoring_validation_ablation_v1 (20260909):
    # controller_compatibility_score=false -> MotionMatcher static path.
    "A_wo_compat": {"matching": {"mode": "static"}},
    "A_wo_continuity": {"transition_planner": {
        "ablation_component_switches": {"motion_continuity_score": False}}},
}
B1_OVERRIDES = {
    "B1a": {"transition_planner": {"nominal_state_transition": True}},
    "B1b": {"transition_planner": {"bridge_search_enabled": False}},
    "B1c": {"transition_planner": {"adaptive_decision_enabled": False}},
    "B1d": {"transition_planner": {"stand_fallback_enabled": False}},
}
# Reused arm: v3 stores the CHOREO episodes under episodes/transition, not
# episodes/adaptive as the v4 run did.  All CPU, frozen group-0 assignment.
REFERENCES = {
    "ref_full": (FROZEN / "episodes/transition", {"transition_method": "choreo"}),
}
# Final ablation table rows: label key -> arm (reference or executed variant).
ABLATION_ROWS = {
    "Full": "ref_full", "B1a": "B1a", "B1b": "B1b", "B1c": "B1c",
    "B1d": "B1d", "wo_compat": "A_wo_compat", "wo_continuity": "A_wo_continuity",
}
# v3 ``skills.yaml`` already aliases this legacy ID to the TEXEDO wave asset
# (alias_of wave_right_hand), and v3 ``assets.json`` contains the asset, so no
# wave mapping may be applied on top of the v3 inputs.
WAVE_ACTION, WAVE_SOURCE, WAVE_ASSET = (
    "diffusion_wave_right_hand", "wave_right_hand", "sm_ed99b7c46f84")
EPISODE_TIMEOUT_S = 900
GPU_LAUNCH_ESTIMATE_MIB = 700  # charged against the cached free-memory reading per launch


def assignments() -> dict:
    return {task: (record or {}).get("tracker")
            for task, record in rta.load(FROZEN / "assignments.json")["groups"][0].items()}


def gmt_assignment() -> dict:
    """Mainline v4 group-0 tracker assignment, used only to identify GMT tasks."""
    return {task: (record or {}).get("tracker")
            for task, record in rta.load(V4_REFERENCE / "assignments.json")["groups"][0].items()}


def task_scope(scope: str) -> list:
    """Sorted task IDs of a scope.

    'assigned' (399): sequences with an Eq. (2) tracker in the frozen v3
    group-0 assignment. All formal ablation and robustness variants use it.
    'gmt_v3' / 'gmt_assigned' are historical v4-provenance scopes kept for
    reproducing superseded runs; no paper table uses them.
    """
    tracker = assignments()
    gmt = gmt_assignment()
    tasks = rta.load(FROZEN / "tasks.json")
    keep = {
        "assigned": lambda t: tracker.get(t["task_id"]) is not None,
        "gmt_v3": lambda t: tracker.get(t["task_id"]) is not None
        and gmt.get(t["task_id"]) == "gmt_g1",
        "gmt_assigned": lambda t: tracker.get(t["task_id"]) == "gmt_g1",
    }[scope]
    return sorted(t["task_id"] for t in tasks if keep(t))


def variant_table() -> dict:
    variants = {}
    for name, overrides in {**B1_OVERRIDES, **ABLATION_OVERRIDES}.items():
        variants[name] = {
            "group": "B1" if name in B1_OVERRIDES else "ablation",
            "transition_method": "choreo", "intensity_mps": 0.0,
            "overrides": copy.deepcopy(overrides), "task_scope": "assigned",
        }
    # Full re-check: a stratified subset run with the current code and compared
    # bit-for-bit with the frozen v3 Full rows.  It is not part of the formal
    # table; run it with --phase smoke_check, which the analyzer ignores.
    variants["Full_check"] = {
        "group": "check", "transition_method": "choreo", "intensity_mps": 0.0,
        "overrides": {}, "task_scope": "assigned",
    }
    # 0 m/s is a fresh variant, not a reused result: the whole robustness
    # table must share one code/config version and the normal CHOREO routing.
    for intensity in (0.0, *INTENSITIES):
        for method in ROBUST_METHODS:
            overrides = {"experiment_perturbation_schedule": {
                "enabled": True, "magnitude": float(intensity), "seed": PERTURBATION_SEED}}
            if method == "B1a":
                overrides["transition_planner"] = {"nominal_state_transition": True}
            variants[f"R_{method}_{str(intensity).replace('.', 'p')}"] = {
                "group": "robustness", "robust_method": method,
                "transition_method": "choreo" if method in {"choreo", "B1a"} else method,
                "intensity_mps": float(intensity), "overrides": overrides,
                "task_scope": "assigned",
            }
    for spec in variants.values():
        spec.update(
            tracker="assignment",
            lengths=list(LENGTHS),
            planned_trials=len(task_scope(spec["task_scope"])) * len(SEEDS),
        )
    return variants


VARIANTS = variant_table()
# Robustness grid: (method, intensity) -> freshly executed variant.  0 m/s is
# executed too, so no v4/Part B row enters the v3 robustness table.
ROBUST_GRID = {
    (method, intensity): f"R_{method}_{str(intensity).replace('.', 'p')}"
    for method in ROBUST_METHODS for intensity in (0.0, *INTENSITIES)
}


def load_reference(name: str) -> dict:
    """Reused arm rows keyed by (sequence_id, seed); excludes no row."""
    directory, match = REFERENCES[name]
    rows = {}
    for path in sorted(directory.glob("*/episode.json")):
        row = json.loads(path.read_text())
        if all(row.get(key) == value for key, value in match.items()):
            rows[(row["sequence_id"], int(row["seed"]))] = row
    return rows


def reference_digest(rows: dict) -> str:
    """Stable digest of the outcome fields a reused arm contributes."""
    payload = sorted((k[0], k[1], r.get("status"), bool(r.get("success")), bool(r.get("fall")),
                      r.get("tracker") or r.get("assigned_tracker")) for k, r in rows.items())
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wave_mapping(skills: dict, assets: dict, config: dict, scratch: Path):
    """Apply the mainline ``alias_of`` entry for the legacy wave ID.

    Verified through both the runtime SkillResolver (which enforces asset
    ownership; only alias entries may borrow another action's asset) and the
    SkillLibraryAdapter used for reference frames.
    """
    import yaml
    from execution_runtime.canonical import CanonicalReference
    from execution_runtime.skill_resolver import SkillResolver
    from execution_runtime.tracker.registry import reference_fingerprint
    from source_adapter.skill import SkillLibraryAdapter
    from task_plan.skill_registry import SkillRegistry

    entries = skills["skills"]
    before = copy.deepcopy(entries[WAVE_ACTION])
    source = entries[WAVE_SOURCE]
    if [item.get("asset_id") for item in source["sources"]] != [WAVE_ASSET]:
        raise ValueError("wave_right_hand no longer resolves to the TEXEDO asset")
    mainline = yaml.safe_load((ROOT / "configs/skills.yaml").read_text())["skills"][WAVE_ACTION]
    if mainline.get("alias_of") != WAVE_SOURCE:
        raise ValueError("mainline configs/skills.yaml no longer aliases the wave ID")
    after = copy.deepcopy(mainline)
    entries[WAVE_ACTION] = after
    scratch.write_text(yaml.safe_dump(skills, sort_keys=False))
    try:
        registry = SkillRegistry.from_yaml(scratch)
        resolved = SkillResolver(library_root=str(config["skill"]["library_root"])).resolve_skill(
            registry, WAVE_ACTION, strategy=str(config["asset_selection"]["strategy"]))
        adapter = SkillLibraryAdapter(config["skill"]["library_root"], registry, joint_order="g1_29")
        motion = adapter.load_skill(WAVE_ACTION)
    finally:
        scratch.unlink()
    if resolved.status != "available" or resolved.asset_id != WAVE_ASSET:
        raise ValueError(f"{WAVE_ACTION} runtime resolution: {resolved.status} {resolved.message}")
    if motion.asset_id != WAVE_ASSET:
        raise ValueError(f"{WAVE_ACTION} resolved to {motion.asset_id}")
    directory = Path(source["sources"][0]["skills_root"]) / WAVE_ASSET
    reference = CanonicalReference(
        fps=motion.fps, root_pos=motion.root_pos, root_rot=motion.root_rot,
        dof_pos=motion.dof_pos, dof_order=motion.dof_order)
    assets = {**assets, WAVE_ACTION: {
        "asset_id": motion.asset_id, "fingerprint": reference_fingerprint(reference),
        "frames": motion.num_frames, "fps": motion.fps, "roles": ["sequence"],
        "directory": str(directory)}}
    record = {
        "action_id": WAVE_ACTION, "source_action_id": WAVE_SOURCE,
        "before": before, "after": after, "asset": assets[WAVE_ACTION],
        "asset_files_sha256": {
            path.name: sha256_file(path) for path in sorted(directory.iterdir()) if path.is_file()},
        "basis": "configs/skills.yaml alias_of since 20261104 (user-approved TEXEDO wave mapping)",
    }
    return skills, assets, record


def provenance(run_root: Path) -> dict:
    out = run_root / "provenance"
    out.mkdir()

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout

    (out / "worktree.patch").write_text(git("diff", "HEAD"))
    (out / "git_status.txt").write_text(git("status", "--short"))
    files = [
        "scripts/tools/run_transition_ablation.py", "scripts/tools/run_mainline400_ablation.py",
        "scripts/tools/analyze_mainline400_ablation.py",
        "execution_runtime/orchestrator.py", "execution_runtime/transition/planner.py",
        "execution_runtime/transition/baselines.py",
        "execution_runtime/validation/sequence_execution.py",
        "execution_runtime/tracker/gmt_runner.py", "assets/trackers/gmt_g1/pretrained.pt",
    ]
    return {
        "head": git("rev-parse", "HEAD").strip(),
        "worktree_patch_sha256": sha256_file(out / "worktree.patch"),
        "source_sha256": {name: sha256_file(ROOT / name) for name in files},
        "python": sys.executable,
    }


def materialize(run_root: Path, name: str, spec: dict, config: dict) -> None:
    import yaml

    vdir = rta.variant_dir(run_root, name)
    vdir.mkdir(parents=True)
    for filename in ("skills.yaml", "assets.json"):
        shutil.copyfile(run_root / "inputs" / filename, vdir / filename)
    for filename in ("transitions.yaml", "tasks.json"):
        shutil.copyfile(FROZEN / filename, vdir / filename)
    variant_config = copy.deepcopy(config)
    rta.deep_update(variant_config, spec["overrides"])
    (vdir / "harness.yaml").write_text(yaml.safe_dump(variant_config, sort_keys=False))
    manifest = rta.load(FROZEN / "manifest.json")
    manifest.update(
        run_id=f"{PROTOCOL}:{name}",
        scope="mainline-400 transition ablation/robustness in simulation; CHOREO v3 resources",
        runtime_code="current working tree; see plan.json code and provenance/",
    )
    rta.write(vdir / "manifest.json", manifest)
    rta.write(vdir / "variant.json", spec)


def extend(run_root: Path) -> None:
    """Materialize variants added after prepare; existing variant inputs are never touched."""
    import yaml

    plan = rta.load(run_root / "plan.json")
    config = yaml.safe_load((FROZEN / "harness.yaml").read_text())
    if (run_root / "profiles").exists():
        config.setdefault("trackers", {})["profiles_dir"] = str(run_root / "profiles")
    added = [name for name in VARIANTS if not rta.variant_dir(run_root, name).exists()]
    for name in added:
        materialize(run_root, name, VARIANTS[name], config)
    plan.setdefault("extensions", []).append({
        "at": rta.now(), "added_variants": added,
        "run_mainline400_ablation_sha256": sha256_file(Path(__file__))})
    plan.update(variants=VARIANTS, total_planned_trials=sum(
        spec["planned_trials"] for spec in VARIANTS.values() if spec["group"] != "check"))
    rta.write(run_root / "plan.json", plan)
    print(json.dumps({"added": added, "variants": len(VARIANTS)}))


GUARDED_TREES = ("execution_runtime", "task_plan", "source_adapter")
GUARDED_FILES = ("scripts/tools/run_transition_ablation.py", "assets/trackers/gmt_g1/pretrained.pt",
                 "assets/robots/g1/g1.xml")


def code_snapshot() -> dict:
    """Every file an episode process loads from the repository, by SHA256."""
    paths = [ROOT / name for name in GUARDED_FILES]
    for tree in GUARDED_TREES:
        paths.extend(sorted((ROOT / tree).rglob("*.py")))
    files = {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"digest": digest, "files": files}


def prepare(run_root: Path, apply_wave_mapping: bool) -> None:
    import yaml

    if run_root.exists() and any(run_root.iterdir()):
        raise ValueError("Preparation requires a new run root")
    if apply_wave_mapping:
        raise ValueError("CHOREO v3 inputs already alias diffusion_wave_right_hand; "
                         "do not apply the v4 wave mapping")
    run_root.mkdir(parents=True, exist_ok=True)
    # Runtime profiles are per-run so the robustness arms can resolve the
    # frozen v3 tracker assignment without touching the frozen directory.
    # All profiles are copied verbatim from the v3 snapshot.
    profiles = run_root / "profiles"
    profiles.mkdir()
    for source in sorted((FROZEN / "profiles").glob("*.yaml")):
        shutil.copyfile(source, profiles / source.name)
    config = yaml.safe_load((FROZEN / "harness.yaml").read_text())
    config.setdefault("trackers", {})["profiles_dir"] = str(profiles)
    skills = yaml.safe_load((FROZEN / "skills.yaml").read_text())
    assets, tasks = rta.load(FROZEN / "assets.json"), rta.load(FROZEN / "tasks.json")
    inputs = run_root / "inputs"
    inputs.mkdir()
    (inputs / "skills.yaml").write_text(yaml.safe_dump(skills, sort_keys=False))
    rta.write(inputs / "assets.json", assets)
    blocked = sorted(t["task_id"] for t in tasks if any(a not in assets for a in t["actions"]))
    scopes = {
        scope: task_scope(scope)
        for scope in sorted({spec["task_scope"] for spec in VARIANTS.values()})
    }
    if set(blocked) & set(scopes["assigned"]):
        raise ValueError("an assigned task lacks a frozen asset")
    for name, spec in VARIANTS.items():
        materialize(run_root, name, spec, config)
    references = {}
    for name, (directory, match) in REFERENCES.items():
        rows = load_reference(name)
        references[name] = {
            "directory": str(directory), "match": match, "rows": len(rows),
            "executable": sum(r.get("status") != "blocked" for r in rows.values()),
            "successes": sum(r.get("success") is True for r in rows.values()),
            "outcome_digest": reference_digest(rows),
        }
    planned = sum(spec["planned_trials"] for spec in VARIANTS.values()
                  if spec["group"] != "check")
    rta.write(run_root / "plan.json", {
        "protocol": PROTOCOL, "created_at": rta.now(), "frozen_run": str(FROZEN),
        "tasks": len(tasks), "seeds": list(SEEDS), "device": "cpu (pool --cpu-workers)",
        "tracker": "v3 frozen group-0 assignment (CHOREO routing)",
        "task_scopes": {scope: len(ids) for scope, ids in scopes.items()},
        "wave_mapping_applied": False, "blocked_tasks": blocked,
        "references": references, "ablation_rows": ABLATION_ROWS,
        "robust_grid": {f"{m}@{i}": arm for (m, i), arm in ROBUST_GRID.items()},
        "variants": VARIANTS,
        "total_planned_trials": planned,
        "code": provenance(run_root),
    })
    print(json.dumps({"run_root": str(run_root), "variants": len(VARIANTS),
                      "planned": planned,
                      "scopes": {s: len(v) for s, v in scopes.items()},
                      "references": {k: (v["rows"], v["successes"]) for k, v in references.items()}}))


def job_list(run_root: Path, variant: str, phase: str, task_ids=None, seeds=SEEDS) -> list:
    spec = VARIANTS[variant]
    tracker = assignments()
    explicit = spec.get("tracker", "assignment")
    scope = set(task_scope(spec["task_scope"]))
    assets = rta.load(rta.variant_dir(run_root, variant) / "assets.json")
    tasks = sorted(rta.load(FROZEN / "tasks.json"),
                   key=lambda task: (task["sequence_length"], task["task_id"]))
    jobs = []
    for task in tasks:
        if task["task_id"] not in scope:
            continue
        if task_ids is not None and task["task_id"] not in task_ids:
            continue
        for seed in seeds:
            jobs.append({
                **task,
                "missing_actions": [a for a in task["actions"] if a not in assets],
                "phase": phase, "variant": variant, "sequence_id": task["task_id"],
                "method": variant,
                "tracker": (tracker[task["task_id"]] if explicit == "assignment" else explicit),
                "seed": int(seed),
                "transition_method": spec["transition_method"], "protocol": PROTOCOL,
                "group": spec["group"], "intensity_mps": spec["intensity_mps"],
                "task_scope": spec["task_scope"],
            })
    return jobs


def episode_dir(run_root: Path, job: dict) -> Path:
    digest = hashlib.sha256(rta.job_key(job).encode()).hexdigest()[:24]
    return run_root / "episodes" / job["variant"] / digest


def ordered_jobs(run_root: Path, phase: str, variants, task_ids=None, seeds=SEEDS) -> list:
    """Seed-major, longest sequences first, variants interleaved per (task, seed).

    Every prefix of the queue therefore covers the same (task, seed) pairs in
    all requested variants, which keeps partial results paired.
    """
    buckets: dict = {}
    for variant in variants:
        for job in job_list(run_root, variant, phase, task_ids, seeds):
            key = (list(seeds).index(job["seed"]), -job["sequence_length"], job["task_id"])
            buckets.setdefault(key, []).append(job)
    return [job for key in sorted(buckets) for job in buckets[key]]


def gpu_free_mib() -> dict:
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30).stdout
        return {int(index): int(free) for index, free in
                (line.split(",") for line in output.strip().splitlines())}
    except Exception:  # keep the previous reading; never launch blind on failure
        return {}


def disk_free_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / 2**30


def execute_job(run_root: Path, job: dict, worker: Path, gpu) -> dict:
    """Process contract of run_transition_ablation.run, plus a physical-GPU pin."""
    directory = episode_dir(run_root, job)
    directory.mkdir(parents=True, exist_ok=True)
    job = {**job, "device": "cpu" if gpu is None else "cuda:0", "physical_gpu": gpu}
    rta.write(directory / "job.json", job)
    argv = [sys.executable, str(RUNNER), "episode", "--run-root", str(run_root),
            "--job-dir", str(directory), "--no-traces", "--compact"]
    rta.write(directory / "command.json",
              {"argv": argv, "started_at": rta.now(), "physical_gpu": gpu})
    env = dict(
        os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
        HUMASKILL_RECORD="0", HUMASKILL_RENDER="0", CHOREO_TRACKER_INFERENCE_THREADS="1",
        TMPDIR=str(run_root / "tmp"),
    )
    started = time.monotonic()
    with (directory / "stdout.log").open("w") as stdout, \
            (directory / "stderr.log").open("w") as stderr:
        process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=stdout, stderr=stderr,
                                   start_new_session=True)
        try:
            rc = process.wait(timeout=EPISODE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                rc = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                rc = process.wait()
            rta.write(directory / "timeout.json",
                      {"trial_key": rta.job_key(job), "timeout": True, "time": rta.now()})
    if not (directory / "episode.json").exists():
        rta.write(directory / "episode.json", {
            **job, "trial_key": rta.job_key(job), "success": False, "status": "error",
            "failure_category": "timeout" if (directory / "timeout.json").exists() else "runtime",
            "returncode": rc, "observed_frames": None, "metrics": {},
            "scope": "incomplete worker prefix; inspect stderr.log",
        })
    row = rta.load(directory / "episode.json")
    rta.write(directory / "process_result.json", {
        "returncode": rc, "wall_duration_s": time.monotonic() - started,
        "finished_at": rta.now(), "physical_gpu": gpu})
    with (worker / "raw_episodes.jsonl").open("a") as raw:
        raw.write(json.dumps(row, allow_nan=False) + "\n")
        raw.flush()
        os.fsync(raw.fileno())
    return row


def pool(run_root: Path, phase: str, variants, gpus, per_gpu: int, cpu_workers: int,
         min_free_gib: float, gpu_reserve_mib: int, task_ids=None, seeds=SEEDS,
         max_load: float = 0.0, stagger_s: float = 0.0) -> dict:
    todo = [job for job in ordered_jobs(run_root, phase, variants, task_ids, seeds)
            if not (episode_dir(run_root, job) / "episode.json").exists()]
    (run_root / "tmp").mkdir(exist_ok=True)
    code = code_snapshot()
    rta.write(run_root / "code" / f"{code['digest'][:16]}.json", code)
    todo = [{**job, "code_digest": code["digest"]} for job in todo]
    pending: queue.Queue = queue.Queue()
    for job in todo:
        pending.put(job)
    lock, stop, began = threading.Lock(), threading.Event(), time.monotonic()
    free = gpu_free_mib()
    state = {
        "phase": phase, "queued": len(todo), "done": 0, "success": 0, "errors": 0,
        "running": 0, "started_at": rta.now(), "stop_reason": None,
        "slots": {"gpus": list(gpus), "per_gpu": per_gpu, "cpu_workers": cpu_workers,
                  "max_load": max_load, "stagger_s": stagger_s},
        "code_digest": code["digest"], "code_changed_files": [],
        "per_variant": {v: {"done": 0, "success": 0, "errors": 0} for v in variants},
    }

    def report(final: bool = False) -> dict:
        with lock:
            elapsed = time.monotonic() - began
            rate = state["done"] / elapsed if elapsed else 0.0
            snapshot = {
                **copy.deepcopy(state), "elapsed_s": elapsed, "episodes_per_s": rate,
                "eta_s": (state["queued"] - state["done"]) / rate if rate else None,
                "disk_free_gib": disk_free_gib(run_root), "gpu_free_mib": dict(free),
                "updated_at": rta.now(), "final": final,
            }
        rta.write(run_root / f"pool_{phase}_status.json", snapshot)
        return snapshot

    def refresh() -> None:
        while not stop.wait(20):
            reading = gpu_free_mib()
            if reading:
                with lock:
                    free.clear()
                    free.update(reading)

    def reporter() -> None:
        while not stop.wait(30):
            # Episodes import the runtime afresh, so a source edit would mix
            # code versions inside one paired comparison: stop launching.
            now_files = code_snapshot()["files"]
            changed = sorted(name for name in set(code["files"]) | set(now_files)
                             if code["files"].get(name) != now_files.get(name))
            if changed:
                with lock:
                    state["code_changed_files"] = changed
                    state["stop_reason"] = f"guarded source changed: {changed[:5]}"
                stop.set()
            snap = report()
            print(json.dumps({k: snap[k] for k in (
                "done", "queued", "running", "errors", "episodes_per_s", "eta_s",
                "disk_free_gib")}, ensure_ascii=False) + f" load={os.getloadavg()[0]:.0f}",
                flush=True)

    def worker(index: int, gpu) -> None:
        wdir = run_root / "workers" / f"{phase}_{index:03d}_{'cpu' if gpu is None else f'gpu{gpu}'}"
        wdir.mkdir(parents=True, exist_ok=True)
        # Staggered start lets the 1-minute load average register earlier launches.
        if stop.wait(index * stagger_s):
            return
        while not stop.is_set() and not pending.empty():
            # Each episode pins one CPU thread for MuJoCo, GPU or not; the
            # shared host's thread count is the real capacity limit.  A
            # <run_root>/max_load file overrides the CLI value at runtime.
            limit = max_load
            try:
                limit = float((run_root / "max_load").read_text().strip())
            except (OSError, ValueError):
                pass
            if limit and os.getloadavg()[0] > limit:
                time.sleep(15)
                continue
            if (run_root / "STOP").exists():
                state["stop_reason"] = "STOP file present"
                stop.set()
                break
            if disk_free_gib(run_root) < min_free_gib:
                state["stop_reason"] = f"disk free below {min_free_gib} GiB"
                stop.set()
                break
            if gpu is not None:
                # Never push another user's GPU below the reserve.
                with lock:
                    room = free.get(gpu, 0) >= gpu_reserve_mib + GPU_LAUNCH_ESTIMATE_MIB
                    if room:
                        free[gpu] = free.get(gpu, 0) - GPU_LAUNCH_ESTIMATE_MIB
                if not room:
                    time.sleep(15)
                    continue
            try:
                job = pending.get_nowait()
            except queue.Empty:
                job = None
            if job is None:
                if gpu is not None:
                    with lock:
                        free[gpu] = free.get(gpu, 0) + GPU_LAUNCH_ESTIMATE_MIB
                return
            with lock:
                state["running"] += 1
            try:
                row = execute_job(run_root, job, wdir, gpu)
            finally:
                with lock:
                    state["running"] -= 1
                    if gpu is not None:
                        free[gpu] = free.get(gpu, 0) + GPU_LAUNCH_ESTIMATE_MIB
            with lock:
                bucket = state["per_variant"][job["variant"]]
                for target in (state, bucket):
                    target["done"] += 1
                    target["success"] += row.get("success") is True
                    target["errors"] += row.get("status") == "error"

    helpers = [threading.Thread(target=refresh, daemon=True),
               threading.Thread(target=reporter, daemon=True)]
    slots = [gpu for gpu in gpus for _ in range(per_gpu)] + [None] * cpu_workers
    workers = [threading.Thread(target=worker, args=(i, gpu)) for i, gpu in enumerate(slots)]
    for thread in helpers + workers:
        thread.start()
    for thread in workers:
        thread.join()
    if state["stop_reason"] is None and not pending.empty():
        state["stop_reason"] = "workers exited with queued jobs"
    stop.set()
    final = report(final=True)
    final["state"] = "complete" if final["stop_reason"] is None else "stopped"
    rta.write(run_root / f"pool_{phase}_status.json", final)
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    prep.add_argument("--wave-mapping", action="store_true",
                      help="opt-in; v3 keeps the frozen inputs of the reused arms")
    run = sub.add_parser("pool")
    run.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    run.add_argument("--phase", default="transition",
                     help="formal phase is 'transition'; any 'smoke*' phase is debug-scoped")
    run.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    run.add_argument("--gpus", type=int, nargs="*", default=list(range(8)))
    run.add_argument("--per-gpu", type=int, default=6)
    run.add_argument("--cpu-workers", type=int, default=0)
    run.add_argument("--min-free-gib", type=float, default=15.0)
    run.add_argument("--gpu-reserve-mib", type=int, default=3072)
    run.add_argument("--tasks", nargs="*", default=None)
    run.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    run.add_argument("--max-load", type=float, default=0.0,
                     help="pause launches while the 1-minute load average exceeds this")
    run.add_argument("--stagger-s", type=float, default=0.0)
    ext = sub.add_parser("extend")
    ext.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    status = sub.add_parser("status")
    status.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    status.add_argument("--phase", default="transition")
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    if args.command == "prepare":
        prepare(run_root, args.wave_mapping)
    elif args.command == "extend":
        extend(run_root)
    elif args.command == "pool":
        if args.phase != "transition" and not args.phase.startswith("smoke"):
            raise ValueError("phase must be 'transition' or start with 'smoke'")
        result = pool(run_root, args.phase, args.variants, args.gpus, args.per_gpu,
                      args.cpu_workers, args.min_free_gib, args.gpu_reserve_mib,
                      set(args.tasks) if args.tasks else None, tuple(args.seeds),
                      args.max_load, args.stagger_s)
        print(json.dumps({k: result[k] for k in ("state", "done", "queued", "errors", "stop_reason")}))
    elif args.command == "status":
        print(json.dumps(rta.load(run_root / f"pool_{args.phase}_status.json"), indent=2))


if __name__ == "__main__":
    main()
