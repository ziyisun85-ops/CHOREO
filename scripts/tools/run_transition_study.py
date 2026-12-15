"""Current-mainline paired transition study; historical data are read-only inputs.

prepare freezes 400 prompt-only plans and resources. run executes one CPU worker.
Each run invocation is resumable and may select task/seed subsets for preflight.
"""
from __future__ import annotations

import argparse
import copy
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

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["HUMASKILL_RECORD"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import yaml

METHODS = ("direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching", "choreo")
SEEDS = (11, 23, 37, 53, 71)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    temporary.replace(path)


def append(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+"\n")
        stream.flush()
        os.fsync(stream.fileno())


def prepare(out, tracker="auto", base_config=None):
    from task_plan.lexicon_planner import plan_phrases
    from task_plan.skill_registry import SkillRegistry
    from execution_runtime.transition_candidate_pool import get_active_candidates
    from execution_runtime.orchestrator import HarnessOrchestrator
    from execution_runtime.tracker.registry import configure_tracker_selection
    if (out/"manifest.json").exists():
        raise ValueError("Manifest exists; use run to resume, or choose a new directory")
    out.mkdir(parents=True, exist_ok=True)
    ontology_path = ROOT/"experiments/main_table/data/action_ontology.yaml"
    ontology = yaml.safe_load(ontology_path.read_text())
    lexicon = {a["display_name"]: a["method_mapping"]["choreo"] for a in ontology["actions"]
               if a.get("method_mapping", {}).get("choreo")}
    tasks, hashes = [], {}
    for length in (2, 3, 5, 8):
        path = ROOT/f"experiments/main_table/data/sequence_{length}_prompts.jsonl"
        hashes[str(path.relative_to(ROOT))] = digest(path)
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        assert len(rows) == 100
        for row in rows:
            # Evaluator-only labels are deliberately never passed to the planner or methods.
            actions = plan_phrases(row["prompt"], lexicon)
            assert len(actions) == length
            tasks.append(dict(task_id=row["task_id"], prompt=row["prompt"],
                              sequence_length=length, actions=actions))
    registry = SkillRegistry.from_yaml(ROOT/"configs/skills.yaml")
    config_path = Path(base_config) if base_config else ROOT/"configs/harness.yaml"
    config = configure_tracker_selection(yaml.safe_load(config_path.read_text()), tracker)
    config["gmt"]["device"] = "cpu"
    config["runtime"].update(stop_on_failure=True, save_reference_frames=False)
    config["execution_monitor"]["recovery"]["executable"] = False
    config["fall_detection"].update(min_root_height=0.20, max_body_tilt=75., consecutive_frames=5)
    config["transition_planner"]["profile"] = "adaptive_v1"
    config["transition_planner"]["pair_contracts"] = []
    # No policy is loaded or physics advanced during preparation.
    harness = HarnessOrchestrator(None, registry, None, None, config)
    candidates = sorted({c.action_id for c in get_active_candidates()
                         if harness.transition_planner._validated_motion(c.action_id) is not None}
                        | {"stable_stand_bridge"})
    windows = {action: {side: list(harness.transition_planner._window(
        harness.skill_adapter.load_skill(action), side)) for side in ("entry", "exit")}
        for action in candidates}
    harness.close()
    requested_library = config["transition_planner"].get("transition_library")
    if requested_library is not None:
        unknown = set(requested_library) - set(candidates)
        if unknown:
            raise ValueError(f"transition_library includes unavailable candidates: {sorted(unknown)}")
    config["transition_planner"]["transition_library"] = (
        [candidate for candidate in candidates if candidate in requested_library]
        if requested_library is not None else candidates
    )
    shutil.copyfile(ROOT/"assets/trackers/compatibility_matrix.json", out/"compatibility_matrix.json")
    config["trackers"]["compatibility_matrix"] = str((out/"compatibility_matrix.json").resolve())
    profiles_dir = out/"tracker_profiles"
    profiles_dir.mkdir()
    for tracker_id in config["trackers"]["enabled_tracker_ids"]:
        shutil.copyfile(ROOT/"configs/trackers"/(tracker_id+".yaml"), profiles_dir/(tracker_id+".yaml"))
    config["trackers"]["profiles_dir"] = str(profiles_dir.resolve())
    # Keep a local registry snapshot; candidate selection and all method inputs are frozen together.
    shutil.copyfile(ROOT/"configs/skills.yaml", out/"skills.yaml")
    production = ROOT/"configs/production_assets.json"
    shutil.copyfile(production, out/"production_assets.json")
    config["asset_selection"]["manifest_path"] = str((out/"production_assets.json").resolve())
    (out/"harness.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    write(out/"tasks.json", tasks)
    actions = {a for t in tasks for a in t["actions"]} | set(candidates)
    selected = json.loads(production.read_text())
    assets, missing = {}, []
    for action in sorted(actions):
        if not registry.has(action):
            missing.append(action)
            continue
        asset = selected.get(action) or registry.get(action).asset_id
        if not asset:
            missing.append(action)
            continue
        sources = [s for s in registry.get(action).source_candidates() if s.get("asset_id") == asset]
        base = ROOT/str((sources[0] if sources else {}).get("skills_root") or "assets/actions/skills")/asset
        files = sorted(p for p in base.rglob("*") if p.is_file())
        if not files:
            missing.append(action)
        assets[action] = {"asset_id": asset, "files": {str(p.relative_to(ROOT)): digest(p) for p in files}}
    for path in [ontology_path, ROOT/"agent.md", ROOT/"assets/trackers/gmt_g1/pretrained.pt",
                 ROOT/"configs/trackers/gmt_g1.yaml", *sorted((ROOT/"assets/robots/g1").rglob("*.xml")),
                 out/"skills.yaml", out/"harness.yaml", out/"tasks.json", out/"production_assets.json",
                 out/"compatibility_matrix.json"]:
        hashes[str(path.resolve().relative_to(ROOT))] = digest(path)
    for directory in ("execution_runtime", "task_plan", "source_adapter"):
        for path in sorted((ROOT/directory).rglob("*.py")):
            hashes[str(path.relative_to(ROOT))] = digest(path)
    for path in profiles_dir.glob("*.yaml"):
        hashes[str(path.relative_to(ROOT))] = digest(path)
        profile = yaml.safe_load(path.read_text())
        for key in ("checkpoint", "secondary_checkpoint", "robot_model"):
            if profile.get(key):
                resource = (ROOT/profile[key]).resolve()
                if resource.is_file():
                    try:
                        resource_key = str(resource.relative_to(ROOT))
                    except ValueError:
                        resource_key = str(resource)
                    hashes[resource_key] = digest(resource)
    hashes[str(Path(__file__).resolve().relative_to(ROOT))] = digest(__file__)
    manifest = dict(protocol="transition_study_20261026_tracker_v1", methods=METHODS, seeds=SEEDS,
                    tracker_selection=tracker, tracker_assignment_scope="identical_policy_for_all_five_methods",
                    admitted_handoff_route_count=len(config["tracker_routing"].get("validated_handoff_routes") or []),
                    tasks=400, planned_rollouts=10000, planned_boundaries_per_method=7000,
                    candidates=candidates, candidate_windows=windows, assets=assets, missing_actions=missing,
                    hashes=hashes, commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    entry_maje_threshold_rad=.30, entry_mpjpe_threshold_m=.15,
                    skill_mean_maje_threshold_rad=.30, skill_mean_mpjpe_threshold_m=.15,
                    episode_timeout_s=600,
                    saved_trace_precision="float32; metrics computed before trace conversion",
                    boundary_half_window_s=.20, transition_window="A tail 0.2s + inserted segments + B head 0.2s",
                    randomization="At each boundary, seed-fixed horizontal velocity impulse, magnitude U(0,0.03) m/s",
                    inference=f"frozen Trackers, selection={tracker}, CPU, one worker, one thread, zero test-time gradients",
                    scope="Paired transition evaluation with shared prompt-only lexicon plan; not an LLM benchmark",
                    fall_definition="root<0.20m or torso tilt>75deg for 5 consecutive control frames; raw contacts retained",
                    body_links="23 articulated body origins; root-relative world-axis positions; no yaw alignment")
    write(out/"manifest.json", manifest)
    (out/"worktree_status.txt").write_text(subprocess.check_output(["git", "status", "--short"], text=True))
    (out/"worktree.patch").write_text(subprocess.check_output(
        ["git", "diff", "--", "execution_runtime", "task_plan", "source_adapter", "configs"], text=True))
    for path in hashes:
        source = ROOT/path
        if source.suffix == ".py":
            destination = out/"source_snapshot"/path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    (out/"environment.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"], text=True))
    print(json.dumps({"manifest":str(out/"manifest.json"), "missing_actions":missing,
                      "candidates":candidates, "rollouts":10000}), flush=True)


class Recorder:
    def __init__(self, runner, harness):
        import mujoco
        from execution_runtime.tracker.gmt_runner import _ReferenceSampler, _estimate_body_tilt_degrees
        self.samples, self.segments, self.attempts = [], [], []
        self.runner = runner
        self.body_ids = [i for i in range(2, runner.model.nbody) if runner.model.body_dofnum[i] > 0
                         if mujoco.mj_id2name(runner.model, mujoco.mjtObj.mjOBJ_BODY, i)]
        self.body_names = [mujoco.mj_id2name(runner.model, mujoco.mjtObj.mjOBJ_BODY, i) for i in self.body_ids]
        ref_data = mujoco.MjData(runner.model)
        exec_data = mujoco.MjData(runner.model)
        execute_segment, track, plan = harness._execute_segment, runner.track, harness.transition_planner.plan
        self.context = None

        def execute(segment, *args, **kwargs):
            self.context = segment
            start = len(self.samples)
            result = execute_segment(segment, *args, **kwargs)
            self.segments.append(dict(id=segment.segment_id, kind=segment.segment_type,
                                      action=segment.skill_name, start=start, end=len(self.samples),
                                      success=result.success, reason=result.failed_reason,
                                      asset_id=result.asset_id,
                                      tracker_report=(result.diagnostics or {}).get("tracker_report", {})))
            return result

        def planning(*args, **kwargs):
            index = len(self.attempts)+1
            record = dict(index=index, decision="runtime_failure", sample_index=len(self.samples))
            self.attempts.append(record)
            result = plan(*args, **kwargs)
            record.update(decision=result.decision, reason=result.reason, diagnostics=result.diagnostics)
            return result

        def tracking(frames, **kwargs):
            sampler = _ReferenceSampler(frames)
            segment = self.context
            prior = kwargs.get("step_callback")

            def capture(**event):
                pos, rot, q, _ = runner._sample_reference_at_step(sampler, event["step"])
                ref_data.qpos[:] = runner.data.qpos
                ref_data.qpos[:3], ref_data.qpos[3:7], ref_data.qpos[-runner.num_dofs:] = pos, rot[[3,0,1,2]], q
                mujoco.mj_forward(runner.model, ref_data)
                exec_data.qpos[:] = runner.data.qpos
                mujoco.mj_forward(runner.model, exec_data)
                ground_mask = 0
                for contact in runner.data.contact[:runner.data.ncon]:
                    a, b = (int(runner.model.geom_bodyid[g]) for g in (contact.geom1,contact.geom2))
                    if a == 0 or b == 0:
                        ground_mask |= 1 << (b if a == 0 else a)
                self.samples.append(dict(
                    p=(exec_data.xpos[self.body_ids]-exec_data.xpos[1]).copy(),
                    ref_p=(ref_data.xpos[self.body_ids]-ref_data.xpos[1]).copy(),
                    q=runner.data.qpos[-runner.num_dofs:].copy(),
                    dq=runner.data.qvel[-runner.num_dofs:].copy(), ref_q=q.copy(),
                    ref_dq=sampler.sample(np.array([event["step"]*runner.control_dt]))[-1][0].copy(),
                    kind=segment.segment_type, segment=segment.segment_id, tracker_id="gmt_g1",
                    time=(len(self.samples)+1)*.02, root_height=float(runner.data.qpos[2]),
                    root_tilt_deg=_estimate_body_tilt_degrees(runner.data.qpos[3:7]),
                    contacts=int(runner.data.ncon), ground_contact_body_mask=ground_mask))
                if prior:
                    prior(**event)
            kwargs["step_callback"] = capture
            return track(frames, **kwargs)
        factory = harness.tracker_adapter.factory
        original_create = factory.create
        self.native_trace_count = 0
        def create(tracker_id):
            adapter = original_create(tracker_id)
            if adapter.spec.adapter_type == "gmt" or getattr(adapter, "_study_recorder", None) is self:
                return adapter
            adapter._study_recorder = self
            original_track = adapter.track
            def external_track(reference, **kwargs):
                from execution_runtime.tracker.trajectory import aligned_g1_trace
                path = kwargs.get("trajectory_output_path")
                if not path:
                    path = harness.output_root/"native_telemetry"/f"{self.native_trace_count:06d}.npz"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    kwargs["trajectory_output_path"] = str(path)
                self.native_trace_count += 1
                result = original_track(reference, **kwargs)
                if int(result.num_frames) == 0:
                    return result
                if not Path(path).is_file():
                    raise RuntimeError("External playback telemetry missing; refusing GMT stand-in metrics")
                with np.load(path) as trace:
                    aligned = aligned_g1_trace(trace)
                for i in range(len(aligned["q"])):
                    exec_data.qpos[:] = aligned["qpos"][i]
                    ref_data.qpos[:] = aligned["reference_qpos"][i]
                    mujoco.mj_forward(runner.model, exec_data)
                    mujoco.mj_forward(runner.model, ref_data)
                    self.samples.append(dict(
                        p=(exec_data.xpos[self.body_ids]-exec_data.xpos[1]).copy(),
                        ref_p=(ref_data.xpos[self.body_ids]-ref_data.xpos[1]).copy(),
                        q=aligned["q"][i], dq=aligned["dq"][i], ref_q=aligned["ref_q"][i],
                        ref_dq=aligned["ref_dq"][i], kind=self.context.segment_type,
                        segment=self.context.segment_id, time=(len(self.samples)+1)*.02,
                        tracker_id=tracker_id,
                        root_tilt_deg=_estimate_body_tilt_degrees(aligned["qpos"][i,3:7]),
                        root_height=float(aligned["qpos"][i,2]), contacts=-1, ground_contact_body_mask=-1))
                return result
            adapter.track = external_track
            return adapter
        harness._execute_segment, runner.track, harness.transition_planner.plan = execute, tracking, planning
        factory.create = create


def mean(values):
    return float(np.mean(values)) if len(values) else None


def evaluate(recorder, actions, manifest):
    from execution_runtime.validation.transition_metrics import tracking_errors, seam_metrics, fall_events
    samples = recorder.samples
    if samples:
        arrays = {key: np.array([s[key] for s in samples]) for key in
                  ("p", "ref_p", "q", "dq", "ref_q", "ref_dq", "time", "root_height", "root_tilt_deg", "contacts", "ground_contact_body_mask", "tracker_id")}
        arrays["fall_detected"] = fall_events(arrays["root_height"], arrays["root_tilt_deg"])
        position, velocity = tracking_errors(arrays["p"], arrays["ref_p"], .02)
        ref_dq = arrays["ref_dq"]
    else:
        arrays, position, velocity, ref_dq = {}, np.array([]), np.array([]), np.empty((0,23))
    skills = [s for s in recorder.segments if s["kind"] == "skill"]
    boundaries, transition_mask = [], np.zeros(len(samples), dtype=bool)
    for index in range(1, len(actions)):
        attempt = next((a for a in recorder.attempts if a["index"] == index), None)
        target = skills[index] if len(skills) > index else None
        start = attempt["sample_index"] if attempt else None
        entered = bool(target and target["end"] > target["start"])
        entry = target["start"] if entered else None
        rejected = bool(attempt and attempt["decision"] == "reject")
        error = float(np.abs(arrays["q"][entry]-arrays["ref_q"][entry]).mean()) if entered else None
        mpjpe = float(position[entry]) if entered else None
        between = [s for s in recorder.segments if start is not None and s["start"] >= start
                   and s["kind"] == "transition" and (entry is None or s["start"] < entry)]
        success = bool(attempt and not rejected and entered and target["action"] == actions[index]
                       and all(s["success"] for s in between)
                       and not np.any(arrays["fall_detected"][start:entry+1])
                       and error <= manifest["entry_maje_threshold_rad"]
                       and mpjpe <= manifest["entry_mpjpe_threshold_m"])
        edges = []
        if start is not None:
            stop = min(len(samples), entry+10 if entry is not None else len(samples))
            transition_mask[max(0,start-10):stop] = True
            edge_indices = sorted({start, *[s["start"] for s in between], *([entry] if entered else [])})
            for edge in edge_indices:
                edges.append(dict(sample_index=edge,
                                  executed=seam_metrics(arrays["q"], arrays["dq"], edge,.02),
                                  reference=seam_metrics(arrays["ref_q"],ref_dq,edge,.02)) if arrays else {})
        boundaries.append(dict(index=index, attempted=attempt is not None, success=success,
                               rejected=rejected, entered_target=entered, entry_maje_rad=error,
                               entry_mpjpe_m=mpjpe, edges=edges))
    # Exclude initial preparation from sequence errors. Failed prefixes remain visible.
    valid = np.array([s["kind"] in {"skill", "transition"} for s in samples], dtype=bool)
    metrics = dict(sequence_mpjpe_m=mean(position[valid]),
                   transition_mpjpe_m=mean(position[transition_mask]),
                   sequence_velocity_error_m_s=mean(velocity[valid[1:] & valid[:-1]]),
                   transition_velocity_error_m_s=mean(velocity[transition_mask[1:] & transition_mask[:-1]]),
                   observed_frames=int(valid.sum()), transition_frames=int(transition_mask.sum()))
    for skill in skills:
        start, end = skill["start"], skill["end"]
        skill["mean_mpjpe_m"] = mean(position[start:end])
        skill["mean_maje_rad"] = float(np.abs(arrays["q"][start:end]-arrays["ref_q"][start:end]).mean()) if end>start else None
        skill["tracking_pass"] = bool(end>start
            and skill["mean_mpjpe_m"] <= manifest["skill_mean_mpjpe_threshold_m"]
            and skill["mean_maje_rad"] <= manifest["skill_mean_maje_threshold_rad"])
    success = (len(skills) == len(actions) and [s["action"] for s in skills] == actions
               and all(s["tracking_pass"] for s in skills)
               and all(s["success"] for s in recorder.segments) and all(b["success"] for b in boundaries))
    return bool(success), boundaries, metrics, arrays


def trial(out, manifest, task, method, seed):
    from execution_runtime.orchestrator import HarnessOrchestrator
    from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
    from execution_runtime.transition.baselines import BaselineTransitionPlanner
    from execution_runtime.transition.registry import TransitionSpec
    from task_plan.skill_plan import SkillPlan, SkillPlanItem
    from task_plan.skill_registry import SkillRegistry
    key = f"{method}|{task['task_id']}|{seed}"
    trial_dir = out/"episodes"/method/task["task_id"]/str(seed)
    trial_dir.mkdir(parents=True, exist_ok=True)
    row = dict(trial_key=key, method=method, task_id=task["task_id"], seed=seed,
               sequence_length=task["sequence_length"], success=False, fall=False,
               failure_category=None, metrics={}, boundaries=[dict(index=i,attempted=False,success=False)
                       for i in range(1,task["sequence_length"])])
    started = time.monotonic()
    harness = None
    recorder = None
    previous_handler = signal.getsignal(signal.SIGALRM)
    def timeout(signum, frame):
        raise TimeoutError("episode exceeded frozen 600-second wall-clock budget")
    try:
        signal.signal(signal.SIGALRM,timeout)
        signal.alarm(manifest["episode_timeout_s"])
        random.seed(seed)
        np.random.seed(seed)
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        config = yaml.safe_load((out/"harness.yaml").read_text())
        config["runtime"]["output_root"] = str(trial_dir/"runtime")
        config["matching"].update(mode="pose_search" if method in {"choreo","motion_matching"} else "static")
        rng = np.random.default_rng(seed)
        initial_perturbations = [p for p in config.get("experiment_perturbations",[]) if p.get("boundary_index")==0]
        config["experiment_perturbations"] = initial_perturbations + [dict(boundary_index=i,kind="velocity",
            magnitude=float(rng.uniform(0,.03)), direction=[float(np.cos(angle)),float(np.sin(angle)),0.])
            for i,angle in enumerate(rng.uniform(-np.pi,np.pi,task["sequence_length"]-1),1)]
        write(trial_dir/"effective_config.json", config)
        registry = SkillRegistry.from_yaml(out/"skills.yaml")
        class Pairs:
            def get(self, source, target):
                return TransitionSpec(source,target,mode="interpolation")
        runner = GMTTrackingRunner(gmt_root=ROOT, robot="g1", device="cpu",
                    model_path=ROOT/config["gmt"]["model_path"], policy_path=ROOT/config["gmt"]["policy_path"],
                    fall_config=config["fall_detection"], render=False)
        harness = HarnessOrchestrator(runner,registry,Pairs(),None,config)
        if method != "choreo":
            harness.transition_planner = BaselineTransitionPlanner(method,harness.skill_adapter,
                                      manifest["candidates"], windows=manifest["candidate_windows"])
        runner.initialize()
        recorder = Recorder(runner,harness)
        results = harness.execute(SkillPlan(task_id=key, sequence=[SkillPlanItem(skill=a) for a in task["actions"]]))
        success, boundaries, metrics, arrays = evaluate(recorder, task["actions"], manifest)
        for segment in recorder.segments:
            if segment["kind"] == "skill" and segment["asset_id"] != manifest["assets"][segment["action"]]["asset_id"]:
                raise RuntimeError(f"Frozen asset mismatch: {segment}")
        np.savez_compressed(trial_dir/"trace.npz", **{k:v.astype(np.float32) if v.dtype.kind=="f" else v
                                                     for k,v in arrays.items()})
        write(trial_dir/"transition_plans.json", recorder.attempts)
        write(trial_dir/"segments.json", recorder.segments)
        row.update(success=success, boundaries=boundaries, metrics=metrics,
                   body_links=recorder.body_names, perturbations=config["experiment_perturbations"],
                   fall=bool(np.any(arrays.get("fall_detected", []))) or any(
                       any(word in str(r.failed_reason).lower() for word in ("fall", "fell")) for r in results),
                   elapsed_s=time.monotonic()-started)
        reports = [segment["tracker_report"] for segment in recorder.segments]
        row["success"] = bool(row["success"] and not row["fall"])
        row["tracker_selection"] = manifest.get("tracker_selection", "gmt_g1")
        row["planned_tracker_path"] = harness.tracker_sequence_plan.get("planned_tracker_path", [])
        row["actual_tracker_path"] = [report.get("executed_tracker") for report in reports]
        observed = [sample["tracker_id"] for sample in recorder.samples]
        row["observed_tracker_path"] = [t for i,t in enumerate(observed) if i==0 or t!=observed[i-1]]
        row["observed_tracker_switch_count"] = max(0, len(row["observed_tracker_path"])-1)
        row["tracker_switches_completed"] = sum(bool(report.get("switch_completed")) for report in reports)
        row["tracker_switches_requested"] = sum(bool(report.get("switch_requested")) for report in reports)
        row["telemetry_contract"] = "native playback at 50Hz evaluation; external contact fields=-1 (unobserved)"
        failures = [r.failed_reason for r in results if not r.success]
        if not row["success"]:
            row["failure_category"] = "physical" if row["fall"] else "transition_or_tracking"
            row["failure_reasons"] = failures
    except Exception as exc:
        category = ("timeout" if isinstance(exc,TimeoutError) else
                    "resource" if isinstance(exc,(FileNotFoundError,MemoryError)) else "runtime")
        row.update(failure_category=category,
                   error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        if recorder:
            _, boundaries, metrics, arrays = evaluate(recorder, task["actions"], manifest)
            row.update(boundaries=boundaries, metrics=metrics)
            np.savez_compressed(trial_dir/"partial_trace.npz", **{k:v.astype(np.float32) if v.dtype.kind=="f" else v
                                                                 for k,v in arrays.items()})
            write(trial_dir/"transition_plans.json", recorder.attempts)
            write(trial_dir/"segments.json", recorder.segments)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,previous_handler)
        if harness:
            harness.close()
    row["elapsed_s"] = time.monotonic()-started
    row["evidence_dir"] = str(trial_dir)
    write(trial_dir/"episode.json",row)
    return row


def aggregate(out, manifest):
    rows = [json.loads(p.read_text()) for p in (out/"episodes").glob("*/*/*/episode.json")]
    summary = []
    for method in METHODS:
        for length in (2,3,5,8):
            group = [r for r in rows if r["method"]==method and r["sequence_length"]==length]
            attempted = [b for r in group for b in r["boundaries"] if b["attempted"]]
            edges = [e for b in attempted for e in b.get("edges", [])]
            summary.append(dict(method=method,length=length,completed=len(group),planned=500,
                successful=sum(r["success"] for r in group),
                ssr_planned=sum(r["success"] for r in group)/500,
                falls=sum(r["fall"] for r in group),fr_planned=sum(r["fall"] for r in group)/500,
                attempted_transitions=len(attempted),
                successful_transitions=sum(b["success"] for b in attempted),
                tsr=mean([b["success"] for b in attempted]),
                not_reached=sum(not b["attempted"] for r in group for b in r["boundaries"]),
                pending_boundaries=(500-len(group))*(length-1),
                boundary_metrics={trajectory:{key:dict(
                    mean=mean([e[trajectory][key] for e in edges if e.get(trajectory) and e[trajectory].get(key) is not None]),
                    n=sum(bool(e.get(trajectory)) and e[trajectory].get(key) is not None for e in edges))
                    for key in ("position_jump_rad","velocity_jump_rad_s","window_max_abs_velocity_rad_s",
                                "window_mean_abs_acceleration_rad_s2","window_max_abs_acceleration_rad_s2")}
                    for trajectory in ("executed","reference")},
                failures={kind:sum(r["failure_category"]==kind for r in group)
                          for kind in ("resource","runtime","timeout","physical","transition_or_tracking")},
                metrics={key:dict(mean=mean([r["metrics"][key] for r in group
                                      if r["metrics"].get(key) is not None]),
                                  n=sum(r["metrics"].get(key) is not None for r in group))
                    for key in ("sequence_mpjpe_m","transition_mpjpe_m","sequence_velocity_error_m_s",
                                "transition_velocity_error_m_s")}))
    write(out/"summary.json",dict(status="complete" if len(rows)==10000 else "incomplete",
                                 completed=len(rows),planned=10000,results=summary,
                                 note="Partial planned-denominator rates are lower bounds, not final results. Errors measure observed prefixes."))
    if len(rows)==10000:
        paired_statistics(out, rows)


def paired_statistics(out, rows):
    """Sequence-clustered paired bootstrap and sign randomization for primary SSR."""
    task_ids = sorted({r["task_id"] for r in rows})
    lookup = {(r["method"],r["task_id"],r["seed"]):r["success"] for r in rows}
    rng = np.random.default_rng(20261022)
    comparisons=[]
    for baseline in METHODS[:-1]:
        delta = np.array([np.mean([int(lookup["choreo",t,s])-int(lookup[baseline,t,s])
                                  for s in SEEDS]) for t in task_ids])
        draws=[]
        # Stratify by length; keep five seeds together as one sequence cluster.
        for _ in range(2000):
            indices=np.concatenate([rng.choice(np.arange(i,i+100),100,replace=True) for i in range(0,400,100)])
            draws.append(float(delta[indices].mean()))
        signs=rng.choice([-1.,1.],size=(10000,len(delta)))
        p=(1+np.count_nonzero(np.abs((signs*delta).mean(axis=1)) >= abs(delta.mean())-1e-12))/10001
        comparisons.append(dict(baseline=baseline,ssr_difference=float(delta.mean()),
                                 ci95=np.quantile(draws,[.025,.975]).tolist(),p_two_sided=float(p)))
    running=0.
    for rank,item in enumerate(sorted(comparisons,key=lambda x:x["p_two_sided"])):
        running=max(running,min(1.,(4-rank)*item["p_two_sided"]))
        item["holm_adjusted_p"]=running
        item["choreo_superior_on_primary_ssr"]=bool(item["ssr_difference"]>0 and running<.05 and item["ci95"][0]>0)
    write(out/"paired_statistics.json",dict(primary="SSR across 400 sequence clusters, five paired seeds",
          bootstrap_iterations=2000,randomization_iterations=10000,comparisons=comparisons,
          all_four_superiority_tests_pass=all(x["choreo_superior_on_primary_ssr"] for x in comparisons)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["prepare","run","aggregate","audit-routing"])
    parser.add_argument("--tracker", help="prepare defaults to auto for all five methods; run uses frozen selection")
    parser.add_argument("--config", type=Path, help="base harness for a new preparation only")
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    parser.add_argument("--task-limit",type=int)
    parser.add_argument("--seed-limit",type=int)
    parser.add_argument("--num-shards",type=int,default=1)
    parser.add_argument("--shard-id",type=int,default=0)
    args=parser.parse_args()
    out=args.output_dir.resolve()
    if args.mode=="prepare":
        prepare(out, tracker=args.tracker or "auto", base_config=args.config)
        return
    if args.config is not None:
        parser.error("--config is preparation-only; execution uses its frozen harness")
    manifest=json.loads((out/"manifest.json").read_text())
    if args.tracker is not None and args.tracker != manifest.get("tracker_selection", "gmt_g1"):
        parser.error("Tracker choice is frozen; prepare a new output directory to change it")
    if args.mode=="aggregate":
        aggregate(out,manifest)
        return
    assert 0 <= args.shard_id < args.num_shards
    for path,expected in manifest["hashes"].items():
        if digest(ROOT/path)!=expected:
            raise ValueError(f"Frozen input changed: {path}; use a new study directory")
    for asset in manifest["assets"].values():
        for path,expected in asset["files"].items():
            if digest(ROOT/path)!=expected:
                raise ValueError(f"Frozen asset changed: {path}")
    tasks=json.loads((out/"tasks.json").read_text())
    if args.mode=="audit-routing":
        from execution_runtime.orchestrator import HarnessOrchestrator
        from task_plan.skill_plan import SkillPlan, SkillPlanItem
        from task_plan.skill_registry import SkillRegistry
        config=yaml.safe_load((out/"harness.yaml").read_text())
        harness=HarnessOrchestrator(None,SkillRegistry.from_yaml(out/"skills.yaml"),None,None,config)
        plans=[]
        try:
            for task in tasks:
                directory=out/"routing_audit"/task["task_id"]
                directory.mkdir(parents=True,exist_ok=True)
                try:
                    harness._prepare_tracker_sequence_plan(SkillPlan(task["task_id"],
                        [SkillPlanItem(skill=a) for a in task["actions"]]),directory)
                    plan=harness.tracker_sequence_plan
                    plans.append(dict(task_id=task["task_id"],path=plan["planned_tracker_path"],
                                      switches=plan["planned_switch_count"]))
                except Exception as exc:
                    plans.append(dict(task_id=task["task_id"],error=f"{type(exc).__name__}: {exc}"))
        finally:
            harness.close()
        result=dict(scope="read-only planning audit, no policies initialized or physics stepped",
                    tracker_selection=manifest.get("tracker_selection","gmt_g1"),
                    admitted_handoff_routes=manifest.get("admitted_handoff_route_count",0),
                    sequences_with_planned_switches=sum(p.get("switches",0)>0 for p in plans),
                    blocked_sequences=sum("error" in p for p in plans),plans=plans)
        write(out/"routing_audit.json",result)
        print(json.dumps({k:v for k,v in result.items() if k!="plans"}),flush=True)
        return
    if args.task_limit:
        tasks=[t for length in (2,3,5,8) for t in [x for x in tasks if x["sequence_length"]==length][:args.task_limit]]
    worker=out/"workers"/str(args.shard_id)
    worker.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (worker/"run.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        completed=0
        for i,(task,seed,method) in enumerate((t,s,m) for t in tasks
                for s in manifest["seeds"][:args.seed_limit] for m in args.methods):
            if i%args.num_shards != args.shard_id:
                continue
            path=out/"episodes"/method/task["task_id"]/str(seed)/"episode.json"
            if path.exists():
                continue
            if shutil.disk_usage(out).free < 5*1024**3:
                raise RuntimeError("Disk below 5 GiB; stop without deleting evidence")
            row=trial(out,manifest,task,method,seed)
            append(worker/"raw_trials.jsonl",row)
            completed+=1
            print(json.dumps({k:row.get(k) for k in ("trial_key","success","fall","failure_category","elapsed_s","error")}),flush=True)
            write(worker/"status.json",dict(last_trial=row["trial_key"],completed_this_invocation=completed,
                                           failure_category=row["failure_category"],pid=os.getpid()))
            if completed%25==0 or row["failure_category"] in {"resource","runtime"}:
                aggregate(out,manifest)
            if row["failure_category"] in {"resource","runtime"}:
                raise RuntimeError("Infrastructure failure recorded; resolve before continuing")
        aggregate(out,manifest)


if __name__=="__main__":
    main()
