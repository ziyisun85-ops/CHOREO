"""Run a prepared fixed-Tracker comparison with a shared 24-worker CPU pool."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def _cpu_set():
    """CPUs this process may use (Linux affinity; all CPUs elsewhere)."""
    getter = getattr(os, "sched_getaffinity", None)
    return set(getter(0)) if getter else set(range(os.cpu_count() or 1))


ROOT=Path(__file__).resolve().parents[2]


def plan_shards(trackers, shards=24):
    return [(tracker, shard) for shard in range(shards) for tracker in trackers]


def write(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def run(out):
    with (out/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'pool_launch.json').exists():
            raise ValueError('Pool already launched; inspect existing workers before resuming')
        assert json.loads((out/'preflight_complete.json').read_text())['complete']
        comparison=json.loads((out/'comparison.json').read_text());trackers=comparison['trackers']
        hashes={}
        for t in trackers:hashes.update(json.loads((out/t/'manifest.json').read_text())['hashes'])
        for p,expected in hashes.items():
            if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=expected:
                raise ValueError('Frozen input changed: '+p)
        cpus=sorted(_cpu_set());workers=24
        assert len(cpus)>=workers
        cores=[cpus[i*len(cpus)//workers] for i in range(workers)]
        env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'',
             'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1',
             'CHOREO_TRACKER_INFERENCE_THREADS':'1','SIM2REAL_ORT_NUM_THREADS':'1','HF_HUB_OFFLINE':'1'}
        python=ROOT/'third_party/GMR/.venv/bin/python'
        script=out/'parallel_source_study.py';shutil.copy2(ROOT/'scripts/tools/parallel_source_study.py',script)
        processes=[];started=time.time();pending=plan_shards(trackers)
        for t in trackers:
            manifest=json.loads((out/t/'manifest.json').read_text())
            manifest.update(tracker_local_stop=True,worker_count=24,worker_limit_scope='shared pool across all Trackers')
            write(out/t/'manifest.json',manifest)
            logs=out/t/'pool_logs';logs.mkdir(exist_ok=True)
        def launch_pending():
            busy={p['cpu'] for p in processes if p['process'].poll() is None}
            for cpu in cores:
                if cpu in busy:continue
                while pending and (out/pending[0][0]/'stop_requested.json').exists():pending.pop(0)
                if not pending:break
                t,shard=pending.pop(0);logs=out/t/'pool_logs'
                command=[str(python),'-u',str(script),'--out',str(out),'--tracker',t,'--shards','24','--shard',str(shard),'--cpu',str(cpu)]
                with (logs/f'{shard}.stdout.log').open('ab') as stdout,(logs/f'{shard}.stderr.log').open('ab') as stderr:
                    p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,start_new_session=True)
                processes.append(dict(tracker=t,shard=shard,cpu=cpu,pid=p.pid,command=command,process=p))
                time.sleep(.15)
        def receipt():
            write(out/'pool_launch.json',dict(started_at=datetime.datetime.fromtimestamp(started).astimezone().isoformat(),coordinator_pid=os.getpid(),
                workers=[{k:v for k,v in p.items() if k!='process'} for p in processes],threads=1,planned=comparison['planned_new_rollouts'],pending_shards=len(pending),maximum_workers=24))
        launch_pending();receipt()
        aggregated=set()
        while True:
            launch_pending();receipt()
            groups={};total=0
            for t in trackers:
                rows=[]
                for f in (out/t).glob('workers/*/raw.jsonl'):
                    for line in f.open():
                        try:rows.append(json.loads(line))
                        except json.JSONDecodeError:pass
                assert len(rows)==len({r['trial_key'] for r in rows})
                groups[t]=dict(recorded=len(rows),planned=15510,successes=sum(r['success'] for r in rows),falls=sum(r.get('fall') is True for r in rows))
                total+=len(rows)
                own=[p['process'] for p in processes if p['tracker']==t]
                if t not in aggregated and not any(job[0]==t for job in pending) and all(p.poll() is not None for p in own):
                    if len(rows)==15510 and all(p.returncode==0 for p in own):
                        cmd=[str(python),str(out/t/'source_snapshot/scripts/tools/run_source_study.py'),'aggregate','--out',str(out/t)]
                        subprocess.run(cmd,cwd=ROOT,env={**env,'CHOREO_SOURCE_ROOT':str(ROOT)},check=True)
                        write(out/t/'completed.json',dict(completed=True,planned_rollouts=15510))
                    aggregated.add(t)
            elapsed=time.time()-started;rate=total/elapsed if elapsed else 0
            failures=[dict(tracker=p['tracker'],shard=p['shard'],code=p['process'].returncode) for p in processes if p['process'].poll() not in (None,0)]
            running=sum(p['process'].poll() is None for p in processes)
            status=dict(updated_at=datetime.datetime.now().astimezone().isoformat(),groups=groups,total_recorded=total,
                planned=comparison['planned_new_rollouts'],running_workers=running,failed_workers=failures,pending_shards=len(pending),
                records_per_s=rate,rough_remaining_s=(comparison['planned_new_rollouts']-total)/rate if rate else None)
            write(out/'pool_status.json',status)
            if not running and not pending:break
            time.sleep(15)
        if total==comparison['planned_new_rollouts'] and not failures:
            sources={t:out/t for t in trackers}
            sources.update(gmt_g1=Path(comparison['baseline']),
                sonic_g1=ROOT/'outputs/source_tracker_comparison_20261026_parallel_v2/sonic_g1',
                mimiclite_g1=ROOT/'outputs/source_tracker_comparison_20261026_parallel_v2/mimiclite_g1')
            summaries={t:json.loads((p/'summary.json').read_text()) for t,p in sources.items()}
            write(out/'tracker_comparison_results.json',summaries)
            import csv
            table=[]
            for t,summary in summaries.items():
                for source,g in summary['groups'].items():
                    table.append(dict(tracker=t,source=source,trials=g['recorded'],esr_percent=g['esr_percent'],
                        fall_rate_percent=g['fall_rate_percent'],**g['action_balanced_observed_prefix_metrics']))
            with (out/'all_tracker_results.csv').open('w',newline='',encoding='utf-8-sig') as stream:
                writer=csv.DictWriter(stream,list(table[0]));writer.writeheader();writer.writerows(table)
            write(out/'completed.json',dict(completed=True,rollouts=total))
        else:write(out/'pool_blocker.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out.resolve())
