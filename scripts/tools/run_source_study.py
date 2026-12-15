"""Freeze and execute all current heterogeneous SkillMotion assets, five seeds each.

Existing SkillMotion load/structure checks are not raw-source conversion CSR.
No generation, training, transition, controller switching or post-failure retry.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout, redirect_stderr
import fcntl
import hashlib
import json
import os
from pathlib import Path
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
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
ROOT = Path(os.environ.get("CHOREO_SOURCE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
import numpy as np
import yaml

SEEDS = [11, 23, 37, 53, 71]


def load(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def tree_hashes(path):
    return {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob("*")) if p.is_file()}


def reference_for(skill):
    from execution_runtime.canonical import CanonicalReference
    return CanonicalReference(fps=skill.fps, root_pos=skill.root_pos, root_rot=skill.root_rot,
                              dof_pos=skill.dof_pos, dof_order=skill.dof_order,
                              feature_channels=skill.features)


def check_skill(skill):
    if not np.isfinite(skill.fps) or skill.fps <= 0 or skill.num_frames < 2:
        raise ValueError("Need positive finite fps and at least two frames")
    if skill.robot != "g1" or skill.units != "meters_radians":
        raise ValueError("Not the G1 SI-unit contract")
    if not np.isfinite(skill.qpos).all() or not np.isfinite(skill.qvel).all():
        raise ValueError("Non-finite qpos or qvel")
    if not np.allclose(np.linalg.norm(skill.root_rot, axis=1), 1, atol=.01, rtol=0):
        raise ValueError("Root quaternion is not normalized")
    for name in ("left_foot_contact", "right_foot_contact"):
        value = np.asarray(skill.features.get(name, []))
        if value.shape != (skill.num_frames,) or not np.isfinite(value).all():
            raise ValueError(f"Missing/invalid contact feature {name}")
    for value in skill.features.values():
        if np.issubdtype(np.asarray(value).dtype, np.number) and not np.isfinite(value).all():
            raise ValueError("Non-finite feature")
    if skill.source.metadata.get("synthetic_fixture") or skill.source.metadata.get("placeholder"):
        raise ValueError("Placeholder/synthetic fixture excluded from physical evidence")


def make_router(out, config, runner=None):
    from execution_runtime.tracker.registry import TrackerRegistry, TrackerFactory, CompatibilityMatrix, TrackerRouter
    registry = TrackerRegistry.from_config(config, repo_root=ROOT)
    factory = TrackerFactory(registry, repo_root=ROOT, gmt_runner=runner,
                             worker_log_root=out / "worker_native_logs")
    matrix = CompatibilityMatrix(out / "compatibility_matrix.json", read_only=True)
    return TrackerRouter(registry, factory, matrix, routing_config=config["tracker_routing"],
                         handoff_config=config["handoff"])


def make_episode_tracker(out, config, manifest, runner):
    if not manifest.get("offline_skill_validation"):
        return make_router(out, config, runner)
    from execution_runtime.tracker.registry import TrackerRegistry, TrackerFactory
    from execution_runtime.tracker.assignment import FixedTrackerValidationAdapter
    catalog = TrackerRegistry.from_directory(config["trackers"]["profiles_dir"])
    factory = TrackerFactory(catalog, repo_root=ROOT, gmt_runner=runner,
                             worker_log_root=out / "worker_native_logs")
    native = factory.create(manifest["fixed_tracker"])
    return FixedTrackerValidationAdapter(native, purpose="offline_skill_validation")


def prepare(out):
    from source_adapter.skill import load_skill
    from execution_runtime.orchestrator import HarnessOrchestrator
    from execution_runtime.tracker.registry import reference_fingerprint
    from types import SimpleNamespace
    if (out / "manifest.json").exists():
        raise ValueError("Manifest already exists; choose run to resume")
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.load((ROOT / "configs/harness.yaml").read_text(), Loader=yaml.CSafeLoader)
    shutil.copyfile(ROOT / "assets/trackers/compatibility_matrix.json", out / "compatibility_matrix.json")
    shutil.copytree(ROOT / "configs/trackers", out / "profiles", dirs_exist_ok=True)
    config["trackers"]["profiles_dir"] = str(out / "profiles")
    config["trackers"]["compatibility_matrix"] = str(out / "compatibility_matrix.json")
    config["tracker_routing"].update(freeze_validation_db=True, canonical_joint_order="g1_29",
        active_skill_library_root=str(ROOT / "assets/actions/skills"))
    config["gmt"]["device"] = "cpu"
    config["fall_detection"] = dict(enabled=True, min_root_height=.20, max_body_tilt=75., consecutive_frames=5)
    resources = {}
    for tracker in config["trackers"]["enabled_tracker_ids"]:
        path = out / "profiles" / (tracker + ".yaml")
        profile = yaml.load(path.read_text(), Loader=yaml.CSafeLoader)
        for field in ("checkpoint", "secondary_checkpoint"):
            original = ROOT / profile[field] if profile.get(field) else None
            if original and original.is_file():
                target = out / "resources" / tracker / original.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)
                resources[str(target)] = digest(target)
                profile[field] = str(target)
        model = ROOT / profile["robot_model"]
        if model.exists():
            resources[str(model)] = digest(model)
        path.write_text(yaml.safe_dump(profile, sort_keys=False))
        resources[str(path)] = digest(path)
    # Canonical G1 model and its meshes are an immutable run-local copy.
    shutil.copytree(ROOT / "assets/robots/g1", out / "g1_model", dirs_exist_ok=True)
    profile_path = out / "profiles/gmt_g1.yaml"
    profile = yaml.safe_load(profile_path.read_text())
    profile["robot_model"] = str(out / "g1_model/g1.xml")
    profile_path.write_text(yaml.safe_dump(profile, sort_keys=False))
    resources[str(profile_path)] = digest(profile_path)
    config["gmt"].update(model_path=profile["robot_model"], policy_path=profile["checkpoint"])
    (out / "harness.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    router = make_router(out, config)
    preflight = {p.name: router.factory.preflight(p.name) for p in router.registry.enabled_trackers()}
    write(out / "resource_preflight.json", preflight)
    # Union by asset ID; mainline is authoritative for post-inventory representations.
    candidates = {}
    for group in ("rl", "motion", "generate"):
        for path in sorted((ROOT / "assets/actions/library" / group).iterdir()):
            if path.is_dir():
                if path.name in candidates:
                    raise ValueError(f"Duplicate classified asset ID {path.name}")
                candidates[path.name] = (group, path)
    missing_classification = []
    generated_models = {}
    for path in (ROOT / "configs/sources").glob("*.yaml"):
        source_config = yaml.load(path.read_text(), Loader=yaml.CSafeLoader) or {}
        if (source_config.get("generation") or {}).get("entrypoint") and (source_config.get("model") or {}).get("name"):
            generated_models[str(source_config["model"]["name"]).lower()] = str(path)
    for path in sorted((ROOT / "assets/actions/skills").iterdir()):
        if not path.is_dir():
            continue
        if path.name not in candidates:
            metadata = yaml.load((path / "metadata.yaml").read_text(), Loader=yaml.CSafeLoader)
            model = str(metadata["source"].get("metadata", {}).get("source_model", "")).lower()
            if model in generated_models:
                candidates[path.name] = ("generate", path)
            else:
                missing_classification.append(path.name)
        else:
            candidates[path.name] = (candidates[path.name][0], path)
    if missing_classification:
        raise ValueError(f"Unclassified new mainline assets: {missing_classification}")
    assets = []
    for index, (asset_id, (group, source)) in enumerate(sorted(candidates.items()), 1):
        started = time.monotonic()
        target = out / "assets" / group / asset_id
        before = tree_hashes(source)
        shutil.copytree(source, target)
        after = tree_hashes(source)
        if before != tree_hashes(target) or before != after:
            raise RuntimeError(f"Concurrent asset modification during snapshot: {source}")
        row = dict(asset_id=asset_id, source=group, original_directory=str(source),
                   directory=str(target), sha256=before, valid=False, selected_tracker=None)
        try:
            skill = load_skill(str(target.parent), asset_id, joint_order="g1_29")
            check_skill(skill)
            reference = reference_for(skill)
            fingerprint = reference_fingerprint(reference)
            probe = SimpleNamespace(skill_name=skill.action_id or skill.name, segment_type="skill", transition_type=None,
                metadata={"motion_source": {"action_id": skill.action_id or skill.name, "asset_id": asset_id,
                    "role": {"skill_type": skill.role.skill_type, "recovery_tag": skill.role.recovery_tag}}})
            context = HarnessOrchestrator._tracker_context(SimpleNamespace(_pending_target_tracker=None,
                _pending_tracker_plan_detail=None, _planned_skill_details=[], _active_tracker_plan_index=None,
                _current_task_id="source_study", _previous_skill_asset_id=None, _pending_target_asset_id=None), probe)
            row.update(valid=True, category=context["category"], action_id=skill.action_id,
                frames=skill.num_frames, fps=skill.fps, duration_s=(skill.num_frames - 1) / skill.fps,
                reference_fingerprint=fingerprint, original_asset=skill.source.original_asset,
                raw_path_resolves=Path(skill.source.original_asset).exists())
            try:
                plan = router.plan_sequence([dict(asset_id=asset_id, content_fingerprint=fingerprint,
                    category=context["category"], action_id=skill.action_id,
                    preferred_tracker=skill.tracking.recommended_tracker)])
                row.update(selected_tracker=plan["planned_tracker_path"][0], tracker_plan=plan)
            except RuntimeError as exc:
                row.update(routing_blocker=str(exc))
        except Exception as exc:
            row.update(structure_error=f"{type(exc).__name__}: {exc}")
        row["structure_check_s"] = time.monotonic() - started
        assets.append(row)
        if index % 100 == 0:
            print(json.dumps({"prepared":index,"total":len(candidates),"valid":sum(a['valid'] for a in assets)}),flush=True)
    router.close()
    write(out / "assets.json", assets)
    if not any(a["valid"] for a in assets):
        raise ValueError("No valid assets; see assets.json, no physics launched")
    for folder in ("execution_runtime", "source_adapter", "task_plan"):
        for path in (ROOT / folder).rglob("*.py"):
            target = out / "source_snapshot" / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    target = out / "source_snapshot/scripts/tools/run_source_study.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, target)
    resources.update({str(p):digest(p) for p in (out / "source_snapshot").rglob("*.py")})
    resources.update({str(p):digest(p) for p in (out / "g1_model").rglob("*") if p.is_file()})
    resources.update({str(out / name):digest(out / name) for name in
                     ("assets.json", "compatibility_matrix.json", "harness.yaml")})
    manifest = dict(protocol="heterogeneous_skill_execution_20261024_v1", seeds=SEEDS,
        scope="Formal full-library single-skill execution; separate structural verification; no raw-source conversion experiment",
        source_counts=dict(Counter(a["source"] for a in assets)), valid_assets=sum(a["valid"] for a in assets),
        planned_rollouts=5 * sum(a["valid"] for a in assets), assets=len(assets),
        tracking_threshold_m=.3, threshold_status="candidate from user protocol; held-out calibration not established",
        initialization="Reference first pose and recorded first root/joint velocities, plus seed-fixed root-velocity N(0,0.01m/s) xy noise; no preparation or inter-skill transition",
        fall_rule="root height <0.20m or root tilt >75deg for five consecutive recorded control steps; native termination separately retained; contacts retained as diagnostic",
        body_links="23 named articulated canonical G1 links, root excluded from J; world-axis root-relative errors; no yaw alignment",
        error_scope="Observed prefixes including failures; full completion and coverage reported separately",
        csr=None, csr_status="Not measured: existing SkillMotion cannot establish raw-source conversion denominator or timing",
        conversion_time_s=None, structure_time_scope="Snapshot and load/structure validation only, not conversion time",
        worker_count=1, threads=1, device="cpu", gradients=0, episode_timeout_s=600,
        minimum_free_disk_gib=5, minimum_available_memory_gib=5,
        physics="Native frozen tracker XML/control rates differ; common named evaluation links, initial state and evaluation rules",
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        environment=dict(python=sys.version, executable=sys.executable), hashes=resources)
    write(out / "manifest.json", manifest)
    (out / "worktree_status.txt").write_text(subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True))
    (out / "worktree.patch").write_text(subprocess.check_output(["git","diff","--","source_adapter","execution_runtime","task_plan","configs"],cwd=ROOT,text=True))
    (out / "environment.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True))
    print(json.dumps({k:v for k,v in manifest.items() if k != "hashes"},ensure_ascii=False),flush=True)


def episode(out, asset, seed, config, manifest):
    from source_adapter.skill import load_skill
    from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
    from execution_runtime.canonical import CanonicalRobotState
    from execution_runtime.validation.skill_execution import SkillTrajectory, expected_control_steps
    trial_key = hashlib.sha256(f"{asset['source']}|{asset['asset_id']}|{seed}".encode()).hexdigest()[:24]
    directory = out / "episodes" / asset["source"] / asset["asset_id"] / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "episode.json").exists():
        return load(directory / "episode.json")
    row = dict(trial_key=trial_key, source=asset["source"], asset_id=asset["asset_id"], seed=seed,
        selected_tracker=asset["selected_tracker"], success=False, completed=False, fall=None,
        metrics={}, evidence_dir=str(directory), failure_category=None)
    started = time.monotonic()
    router = capture = None
    previous = signal.getsignal(signal.SIGALRM)
    def timeout(*args):
        raise TimeoutError("Episode exceeded frozen 600-second wall-clock limit")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(manifest["episode_timeout_s"])
    try:
        if not asset["selected_tracker"]:
            row.update(failure_category="incompatible", failure_reason=asset.get("routing_blocker"))
            return row
        random.seed(seed)
        np.random.seed(seed)
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        source = Path(asset["directory"])
        if tree_hashes(source) != asset["sha256"]:
            raise ValueError("Frozen asset snapshot changed")
        skill = load_skill(str(source.parent), asset["asset_id"], joint_order="g1_29")
        reference = reference_for(skill)
        runner = GMTTrackingRunner(gmt_root=ROOT, robot="g1", device="cpu", render=False,
            model_path=config["gmt"]["model_path"], policy_path=config["gmt"]["policy_path"],
            fall_config=config["fall_detection"],
            tracker_spec_path=out / "profiles/gmt_g1.yaml")
        router = make_episode_tracker(out, config, manifest, runner)
        router.active_tracker_id = asset["selected_tracker"]
        router.initialize()
        active = router.native if manifest.get("offline_skill_validation") else router.active
        noise = np.random.default_rng(seed).normal(0, .01, 2).astype(np.float32)
        velocity = skill.qvel[0, :3].copy()
        velocity[:2] += noise
        state = CanonicalRobotState(root_pos=skill.root_pos[0].copy(),
            root_quat=skill.root_rot[0][[3,0,1,2]].copy(), dof_pos=skill.dof_pos[0].copy(),
            root_lin_vel=velocity, root_ang_vel=skill.qvel[0,3:6].copy(),
            dof_vel=skill.qvel[0,6:].copy(), dof_order="g1_29")
        router.reset(state)
        row["initial_xy_velocity_noise_mps"] = noise.tolist()
        capture = SkillTrajectory(active, reference, ROOT, directory)
        kwargs = capture.kwargs()
        if manifest.get("evaluation_fall_config") is not None:
            kwargs["evaluation_fall_config"] = manifest["evaluation_fall_config"]
        result = router.track(reference, tracker_context=dict(asset_id=asset["asset_id"],
            action_id=asset["action_id"], category=asset["category"], segment_type="skill",
            content_fingerprint=asset["reference_fingerprint"], planned_tracker=asset["selected_tracker"],
            candidate_trackers=[asset["selected_tracker"]]), future_reference_end_behavior="hold", **kwargs)
        capture.finish_external()
        row["metrics"] = capture.save()
        qpos = np.asarray(capture.qpos)
        bad = ((qpos[:,2] < .2) | (np.degrees(np.arccos(np.clip(
            1-2*(qpos[:,4]**2+qpos[:,5]**2),-1,1))) > 75)) if len(qpos) else []
        streak = 0
        fell = False
        for value in bad:
            streak = streak + 1 if value else 0
            fell = fell or streak >= 5
        reason = str(result.failed_reason or "")
        native_fall = any(word in reason.lower() for word in ("fall","fell"))
        row.update(fall=bool(fell or native_fall) if len(qpos) else None,
            native_success=bool(result.success), native_failure_reason=reason,
            native_num_frames=int(result.num_frames), tracker_report=(result.diagnostics or {}).get("tracker_report"),
            native_metrics=vars(result.metrics) if result.metrics else None)
        expected = expected_control_steps(reference, active.spec)
        row.update(expected_control_steps=expected, observed_control_steps=len(qpos),
            coverage=min(1.,len(qpos)/expected), completed=bool(result.success and len(qpos)==expected))
        row["success"] = bool(row["completed"] and not row["fall"] and row["metrics"]
            and row["metrics"]["e_max_m"] <= manifest["tracking_threshold_m"])
        if not row["success"]:
            row["failure_category"] = "physical" if row["fall"] else "tracking" if row["completed"] else "execution"
        report = (result.diagnostics or {}).get("tracker_report") or {}
        for attempt in report.get("attempts",[]):
            if attempt.get("failure_class") in {"resource","runtime"}:
                row["failure_category"] = attempt["failure_class"]
    except Exception as exc:
        row.update(failure_category="resource" if isinstance(exc,(FileNotFoundError,MemoryError,ModuleNotFoundError))
            else "timeout" if isinstance(exc,TimeoutError) else "runtime",
            error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,previous)
        try:
            if capture and not row["metrics"]:
                row["metrics"] = capture.save()
        except Exception as exc:
            row.update(success=False, failure_category="runtime", trace_error=str(exc))
        try:
            if router:
                router.close()
        except Exception as exc:
            row.update(success=False, failure_category="runtime", cleanup_error=str(exc))
        row["elapsed_s"] = time.monotonic()-started
        write(directory / "episode.json",row)
    return row


def aggregate(out):
    manifest, assets = load(out/"manifest.json"), load(out/"assets.json")
    rows = [load(path) for path in (out/"episodes").glob("*/*/*/episode.json")]
    groups = {}
    for group in ("motion","rl","generate"):
        candidates = [a for a in assets if a["source"]==group]
        trials = [r for r in rows if r["source"]==group]
        per_asset = []
        for asset in candidates:
            records = [r for r in trials if r["asset_id"]==asset["asset_id"]]
            if not records:
                continue
            values = {key:float(np.mean([r["metrics"][key] for r in records if r["metrics"].get(key) is not None]))
                      for key in ("mpjpe_m","global_mpjpe_m","velocity_error_mps")
                      if any(r["metrics"].get(key) is not None for r in records)}
            per_asset.append(dict(asset_id=asset["asset_id"],recorded=len(records),metrics=values))
        planned = 5*sum(a["valid"] for a in candidates)
        complete = len(trials)==planned
        metric_means = {key:float(np.mean([a["metrics"][key] for a in per_asset if key in a["metrics"]]))
                        for key in ("mpjpe_m","global_mpjpe_m","velocity_error_mps")
                        if any(key in a["metrics"] for a in per_asset)}
        groups[group] = dict(candidates=len(candidates),structure_valid=sum(a["valid"] for a in candidates),
            csr=None,planned_rollouts=planned,recorded=len(trials),complete=complete,
            esr_percent=100*sum(r["success"] for r in trials)/planned if complete and planned else None,
            observed_falls=sum(r["fall"] is True for r in trials),unobserved_falls=sum(r["fall"] is None for r in trials),
            fall_rate_percent=100*sum(r["fall"] is True for r in trials)/planned if complete and planned and all(r["fall"] is not None for r in trials) else None,
            action_balanced_observed_prefix_metrics=metric_means,
            failure_counts=dict(Counter(r["failure_category"] for r in trials if not r["success"])),
            tracker_counts=dict(Counter(r["selected_tracker"] for r in trials)), per_asset=per_asset)
    write(out/"summary.json",dict(protocol=manifest["protocol"],groups=groups,
        csr_status=manifest["csr_status"],threshold_status=manifest["threshold_status"]))
    return len(rows)


def run(out, shards, shard):
    manifest = load(out/"manifest.json")
    for path, expected in manifest["hashes"].items():
        if digest(path) != expected:
            raise ValueError(f"Frozen input changed: {path}")
    sys.path.insert(0,str(out/"source_snapshot"))
    config = yaml.safe_load((out/"harness.yaml").read_text())
    assets = load(out/"assets.json")
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        worker = out/f"workers/{shard}_of_{shards}"
        worker.mkdir(parents=True,exist_ok=True)
        for seed in SEEDS:
            # Interleave sources and include recent actions early without changing cohort.
            ordered = sorted([a for a in assets if a["valid"]],key=lambda a:(a["source"],a["asset_id"]))
            batches = {group:[a for a in ordered if a["source"]==group] for group in ("rl","generate","motion")}
            ordered = [batches[g][i] for i in range(max(map(len,batches.values())))
                       for g in batches if i<len(batches[g])]
            for asset in ordered:
                jobkey = hashlib.sha256(f"{asset['source']}|{asset['asset_id']}|{seed}".encode()).hexdigest()[:24]
                if int(jobkey,16)%shards != shard:
                    continue
                directory=out/"episodes"/asset["source"]/asset["asset_id"]/str(seed)
                if (directory/"episode.json").exists():
                    continue
                free=shutil.disk_usage(out).free/1024**3
                mem=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))/1024**2
                if free<manifest['minimum_free_disk_gib'] or mem<manifest['minimum_available_memory_gib']:
                    write(out/"blocker.json",dict(kind="resource",free_disk_gib=free,available_memory_gib=mem))
                    raise RuntimeError("Resource reserve reached; evidence retained")
                if directory.exists() and any(directory.iterdir()):
                    raise ValueError(f"Interrupted episode evidence retained: {directory}; no overwrite")
                directory.mkdir(parents=True,exist_ok=True)
                with (directory/"stdout.log").open("w") as stdout,(directory/"stderr.log").open("w") as stderr:
                    with redirect_stdout(stdout),redirect_stderr(stderr):
                        row=episode(out,asset,seed,config,manifest)
                with (worker/"raw.jsonl").open("a") as stream:
                    stream.write(json.dumps(row,allow_nan=False)+"\n");stream.flush();os.fsync(stream.fileno())
                print(json.dumps({k:row[k] for k in ('trial_key','source','asset_id','seed','success','failure_category','elapsed_s')}),flush=True)
                if row['failure_category'] in {'resource','runtime','timeout'}:
                    write(out/"blocker.json",row)
                    aggregate(out)
                    raise RuntimeError("Recorded infrastructure failure; worker stopped without retry")
        aggregate(out)
        write(out/"completed.json",dict(completed=True,planned_rollouts=manifest['planned_rollouts']))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','run','aggregate'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--shard',type=int,default=0)
    args=parser.parse_args();out=args.out.resolve()
    if not 0<=args.shard<args.shards:
        parser.error('Require 0 <= shard < shards')
    os.chdir(ROOT)
    if args.mode=='prepare':prepare(out)
    elif args.mode=='run':run(out,args.shards,args.shard)
    else:aggregate(out)


if __name__=='__main__':
    main()
