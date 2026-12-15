"""Resume frozen source-study episodes with disjoint CPU shards and job locks."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def _cpu_set():
    """CPUs this process may use (Linux affinity; all CPUs elsewhere)."""
    getter = getattr(os, "sched_getaffinity", None)
    return set(getter(0)) if getter else set(range(os.cpu_count() or 1))



def shard_for(source, asset_id, seed, shards):
    value=hashlib.sha256(f"{source}|{asset_id}|{seed}".encode()).hexdigest()[:24]
    return int(value,16)%shards


def run(out,tracker,shards,shard,cpu):
    if not 0<=shard<shards:
        raise ValueError("Invalid shard")
    if tracker not in json.loads((out/"comparison.json").read_text())["trackers"]:
        raise ValueError("Tracker is absent from the frozen comparison plan")
    if cpu is not None and hasattr(os,"sched_setaffinity"):
        os.sched_setaffinity(0,{cpu})
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
        CHOREO_TRACKER_INFERENCE_THREADS="1",SIM2REAL_ORT_NUM_THREADS="1",HF_HUB_OFFLINE="1")
    root=Path(__file__).resolve().parents[2]
    os.environ["CHOREO_SOURCE_ROOT"]=str(root)
    target=out/tracker;snapshot=target/"source_snapshot"
    os.environ["CHOREO_TRACKER_SOURCE_ROOT"]=str(snapshot)
    spec=importlib.util.spec_from_file_location("frozen_source_study",snapshot/"scripts/tools/run_source_study.py")
    study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)
    sys.path.insert(0,str(snapshot))
    import yaml
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest=study.load(target/"manifest.json")
    stop_path=(target if manifest.get("tracker_local_stop") else out)/"stop_requested.json"
    config=yaml.safe_load((target/"harness.yaml").read_text())
    assets=[a for a in study.load(target/"assets.json") if a["valid"]]
    worker=target/f"workers/parallel_{shard}_of_{shards}";worker.mkdir(parents=True,exist_ok=True)
    # Distinct shards may run together; duplicate launches of one shard cannot.
    with (worker/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        done={json.loads(line)["trial_key"] for line in (worker/"raw.jsonl").read_text().splitlines()} if (worker/"raw.jsonl").exists() else set()
        completed=0
        for seed in manifest["seeds"]:
            groups={g:[a for a in assets if a["source"]==g] for g in ("rl","generate","motion")}
            ordered=[groups[g][i] for i in range(max(map(len,groups.values()))) for g in groups if i<len(groups[g])]
            for asset in ordered:
                if shard_for(asset["source"],asset["asset_id"],seed,shards)!=shard:continue
                directory=target/"episodes"/asset["source"]/asset["asset_id"]/str(seed)
                if (directory/"episode.json").exists():continue
                key=hashlib.sha256(f"{asset['source']}|{asset['asset_id']}|{seed}".encode()).hexdigest()[:24]
                joblock=target/"job_locks"/(key+".lock");joblock.parent.mkdir(exist_ok=True)
                with joblock.open("a") as claim:
                    fcntl.flock(claim,fcntl.LOCK_EX)
                    if (directory/"episode.json").exists():continue
                    if stop_path.exists():return
                    import shutil
                    free=min(shutil.disk_usage(out).free,shutil.disk_usage(target/"episodes").free)/1024**3
                    memory=int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))/1024**2
                    if free<manifest["minimum_free_disk_gib"] or memory<manifest["minimum_available_memory_gib"]:
                        raise MemoryError("Parallel worker resource reserve reached")
                    if directory.exists() and any(directory.iterdir()):
                        raise RuntimeError(f"Partial evidence retained; refusing overwrite: {directory}")
                    directory.mkdir(parents=True,exist_ok=True)
                    with (directory/"stdout.log").open("w") as stdout,(directory/"stderr.log").open("w") as stderr:
                        with redirect_stdout(stdout),redirect_stderr(stderr):
                            row=study.episode(target,asset,seed,config,manifest)
                    row["execution_schedule"]={"epoch":"parallel_v2","inference_threads":1,"cpu_affinity":sorted(_cpu_set()),
                                               "shard":shard,"shards":shards}
                    study.write(directory/"episode.json",row)
                    if row["trial_key"] in done:raise ValueError("Duplicate local trial key")
                    with (worker/"raw.jsonl").open("a") as stream:
                        stream.write(json.dumps(row,allow_nan=False)+"\n");stream.flush();os.fsync(stream.fileno())
                    done.add(row["trial_key"]);completed+=1
                    print(json.dumps({k:row[k] for k in ("trial_key","source","asset_id","seed","success","failure_category","elapsed_s")}),flush=True)
                    if row["failure_category"] in {"resource","runtime","timeout"}:
                        study.write(worker/"blocker.json",row)
                        study.write(stop_path,dict(reason="Recorded infrastructure failure",tracker=tracker,shard=shard,trial_key=key))
                        raise RuntimeError("Recorded infrastructure failure; parallel workers drain without retry")
        study.write(worker/"completed.json",dict(completed=True,new_episodes=completed))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--tracker",required=True)
    parser.add_argument("--shards",type=int,required=True);parser.add_argument("--shard",type=int,required=True)
    parser.add_argument("--cpu",type=int)
    args=parser.parse_args();run(args.out.resolve(),args.tracker,args.shards,args.shard,args.cpu)
