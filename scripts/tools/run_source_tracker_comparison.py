"""Paired fixed SONIC/MimicLite supplement to the completed GMT source study."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import yaml
from scripts.tools import run_source_study as study

TRACKERS = ("sonic_g1", "mimiclite_g1")


def prepare(out, baseline, trackers=TRACKERS, profiles_dir=None, offline_candidates=False, native_termination=False):
    from execution_runtime.tracker.registry import configure_tracker_selection, TrackerRegistry, TrackerFactory
    if (out/"comparison.json").exists():
        raise FileExistsError(out/"comparison.json")
    out.mkdir(parents=True, exist_ok=True)
    base_manifest, assets = study.load(baseline/"manifest.json"), study.load(baseline/"assets.json")
    if not study.load(baseline/"completed.json")["completed"]:
        raise ValueError("GMT baseline must be complete")
    preflights = {}
    if len(set(trackers)) != len(trackers) or not trackers:
        raise ValueError("Tracker list must be nonempty and unique")
    for tracker in trackers:
        if not tracker.replace("_", "").isalnum():
            raise ValueError("Invalid Tracker ID")
        target = out/tracker
        target.mkdir()
        shutil.copytree(baseline/"profiles", target/"profiles")
        if profiles_dir is not None:
            shutil.copyfile(profiles_dir/(tracker+".yaml"),target/"profiles"/(tracker+".yaml"))
        profile_path=target/"profiles"/(tracker+".yaml")
        profile=yaml.safe_load(profile_path.read_text())
        candidate=profile.get("status")=="candidate"
        if candidate and not offline_candidates:
            raise ValueError("Candidate requires explicit offline validation scope")
        for field in ("checkpoint","secondary_checkpoint"):
            if not profile.get(field):continue
            original=Path(profile[field]);original=original if original.is_absolute() else ROOT/original
            if original.is_file():
                frozen=target/"resources"/tracker/original.name;frozen.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(original,frozen);profile[field]=str(frozen)
                if field=="checkpoint" and profile.get("adapter_type")=="holomotion":
                    shutil.copyfile(original.parent/"config.yaml",frozen.parent/"config.yaml")
        profile_path.write_text(yaml.safe_dump(profile,sort_keys=False))
        shutil.copyfile(baseline/"compatibility_matrix.json", target/"compatibility_matrix.json")
        config = yaml.safe_load((baseline/"harness.yaml").read_text())
        config["trackers"]["profiles_dir"] = str(target/"profiles")
        config["trackers"]["compatibility_matrix"] = str(target/"compatibility_matrix.json")
        if not candidate:
            config = configure_tracker_selection(config, tracker)
        (target/"harness.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        fixed_assets = [{**a, "selected_tracker":tracker if a["valid"] else None,
                         "selection_rule":"explicit fixed Tracker, no fallback"} for a in assets]
        study.write(target/"assets.json", fixed_assets)
        for folder in ("execution_runtime", "source_adapter", "task_plan"):
            for p in (ROOT/folder).rglob("*.py"):
                dest=target/"source_snapshot"/p.relative_to(ROOT)
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(p,dest)
        for name in ("run_source_study.py", "run_source_tracker_comparison.py"):
            dest=target/"source_snapshot/scripts/tools"/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/"scripts/tools"/name,dest)
        manifest={k:v for k,v in base_manifest.items() if k not in {"hashes"}}
        manifest.update(protocol="fixed_tracker_source_supplement_20261026_v1",fixed_tracker=tracker,
            baseline=str(baseline),scope="Fixed-controller standalone test on exactly the GMT input assets and five seeds",
            evaluation_fall_config=None if native_termination else config["fall_detection"],offline_skill_validation=candidate,
            termination_contract="Frozen native termination; common fall classification on saved frames" if native_termination else "Explicit evaluation fall contract",
            original_profile_status=profile.get("status"),
            comparison_limits="Native G1 XML, PD gains and physics rates differ; compare full reported system paths, not isolated policies in identical dynamics")
        # Keep all source-run frozen hashes, replacing only evaluator snapshots.
        hashes={p:h for p,h in base_manifest["hashes"].items() if "/source_snapshot/" not in p}
        for p in (target/"source_snapshot").rglob("*.py"):
            hashes[str(p)]=study.digest(p)
        for p in (target/"profiles").glob("*.yaml"):
            hashes[str(p)]=study.digest(p)
        for p in (target/"resources").rglob("*"):
            if p.is_file():hashes[str(p)]=study.digest(p)
        model=ROOT/profile["robot_model"]
        if model.is_file():hashes[str(model)]=study.digest(model)
        for name in ("assets.json","harness.yaml","compatibility_matrix.json"):
            hashes[str(target/name)]=study.digest(target/name)
        manifest["hashes"]=hashes
        study.write(target/"manifest.json",manifest)
        catalog=TrackerRegistry.from_directory(target/"profiles")
        factory=TrackerFactory(catalog,repo_root=ROOT)
        preflights[tracker]=factory.preflight(tracker)
        factory.close()
        study.write(target/"resource_preflight.json",preflights[tracker])
    study.write(out/"comparison.json",dict(trackers=list(trackers),baseline=str(baseline),seeds=base_manifest["seeds"],
        valid_assets=base_manifest["valid_assets"],rollouts_per_tracker=base_manifest["planned_rollouts"],
        planned_new_rollouts=len(trackers)*base_manifest["planned_rollouts"],execution="serial, one CPU worker, no post-failure controller retry",
        preflights=preflights))
    if not all(p["available"] for p in preflights.values()):
        raise RuntimeError("Tracker resources unavailable; see resource_preflight.json")
    print(json.dumps(study.load(out/"comparison.json")),flush=True)


def preflight(out):
    for tracker in study.load(out/"comparison.json")["trackers"]:
        target=out/tracker
        config=yaml.safe_load((target/"harness.yaml").read_text())
        manifest=study.load(target/"manifest.json")
        assets=study.load(target/"assets.json")
        # Native workers import the frozen controller adapter source, not live edits.
        os.environ["CHOREO_TRACKER_SOURCE_ROOT"]=str(target/"source_snapshot")
        for source in ("rl","generate","motion"):
            asset=next(a for a in assets if a["source"]==source and a["valid"])
            destination=out/"engineering_preflight"/tracker/source
            destination.mkdir(parents=True)
            # Reuse the exact episode implementation, isolated from formal records.
            scratch=destination/"run"
            scratch.mkdir()
            for name in ("assets.json","manifest.json","harness.yaml","compatibility_matrix.json"):
                shutil.copyfile(target/name,scratch/name)
            shutil.copytree(target/"profiles",scratch/"profiles")
            with (destination/"stdout.log").open("w") as stdout,(destination/"stderr.log").open("w") as stderr:
                with redirect_stdout(stdout),redirect_stderr(stderr):
                    row=study.episode(scratch,asset,11,config,manifest)
            study.write(destination/"check.json",row)
            print(json.dumps({k:row.get(k) for k in ("selected_tracker","source","success","fall","failure_category","error")}),flush=True)
            if row["failure_category"] in {"resource","runtime","timeout"} or not row["metrics"]:
                raise RuntimeError(f"Interface/recording preflight blocked for {tracker}/{source}")
    study.write(out/"preflight_complete.json",dict(complete=True,episodes=3*len(study.load(out/"comparison.json")["trackers"]),scope="Engineering only, excluded from formal data"))


def run(out):
    if not (out/"preflight_complete.json").exists():
        raise ValueError("Engineering interface/trace checks required before formal execution")
    comparison=study.load(out/"comparison.json")
    for tracker in comparison["trackers"]:
        target=out/tracker
        if (target/"completed.json").exists():
            continue
        os.environ["CHOREO_TRACKER_SOURCE_ROOT"]=str(target/"source_snapshot")
        command=[sys.executable,"-u",str(target/"source_snapshot/scripts/tools/run_source_study.py"),
                 "run","--out",str(target)]
        with (target/"run.stdout.log").open("ab") as stdout,(target/"run.stderr.log").open("ab") as stderr:
            result=subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr)
        if result.returncode:
            study.write(out/"queue_blocker.json",dict(tracker=tracker,returncode=result.returncode,
                note="Other trackers not automatically retried or substituted"))
            raise RuntimeError(f"{tracker} stopped; original failure retained")
    summaries={}
    for tracker in ("gmt_g1",*comparison["trackers"]):
        source=Path(comparison["baseline"]) if tracker=="gmt_g1" else out/tracker
        summaries[tracker]=study.load(source/"summary.json")
    study.write(out/"tracker_comparison_results.json",summaries)
    study.write(out/"completed.json",dict(complete=True,new_rollouts=comparison["planned_new_rollouts"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","preflight","run"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--baseline",type=Path,default=ROOT/"outputs/source_study_20261024_v3")
    parser.add_argument("--trackers",nargs="+",default=list(TRACKERS))
    parser.add_argument("--profiles-dir",type=Path)
    parser.add_argument("--offline-candidates",action="store_true")
    parser.add_argument("--native-termination",action="store_true")
    args=parser.parse_args()
    if args.mode=="prepare":prepare(args.out.resolve(),args.baseline.resolve(),args.trackers,args.profiles_dir,args.offline_candidates,args.native_termination)
    elif args.mode=="preflight":preflight(args.out.resolve())
    else:run(args.out.resolve())
