"""Independent frozen-Tracker calibration, real directed handoffs, then evaluation.

This is engineering validation, not a benchmark result. Production autonomous
routing retains its admission checks. Explicit forced pairs are used only to
measure unadmitted handoffs, and only all-seed quality passes are published.
"""
from __future__ import annotations
import argparse
import collections
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
os.environ.update(CUDA_VISIBLE_DEVICES="",JAX_PLATFORMS="cpu",XLA_PYTHON_CLIENT_PREALLOCATE="false")
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import yaml
from scripts.tools import run_transition_study as study
from execution_runtime.canonical import CanonicalReference
from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.tracker.registry import CompatibilityMatrix,TrackerFactory,TrackerRegistry,configure_tracker_selection,reference_fingerprint
from task_plan.skill_registry import SkillRegistry


def _cpu_set():
    """CPUs this process may use (Linux affinity; all CPUs elsewhere)."""
    getter = getattr(os, "sched_getaffinity", None)
    return set(getter(0)) if getter else set(range(os.cpu_count() or 1))


SEEDS=(101,211,307)


def handoff_key(pair):
    identity={key:pair[key] for key in ('source_asset','target_asset','source_action',
              'target_action','source_tracker','target_tracker')}
    return hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]


def worker_initialize(cores):
    index=multiprocessing.current_process()._identity[-1]-1
    if cores and hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{cores[index % len(cores)]})


def evaluate_case(spec,guard,log_root):
    """One process owns one trial lock and native controller state at a time."""
    import fcntl
    for path,digest in guard.items():
        if study.digest(path)!=digest:raise RuntimeError(f'Runtime source changed: {path}')
    case=Path(spec['case']);task=spec['task'];seed=spec['seed']
    locks=case/'trial_locks'
    try:locks.mkdir(parents=True,exist_ok=True)
    except FileExistsError:pass  # concurrent workers / some sandboxed FS shims
    with (locks/(task['task_id']+'_'+str(seed)+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=case/'episodes/choreo'/task['task_id']/str(seed)/'episode.json'
        created=not path.exists()
        if created:
            row=study.trial(case,json.loads((case/'manifest.json').read_text()),task,'choreo',seed)
        else:row=json.loads(path.read_text())
    worker=Path(log_root)/str(os.getpid());worker.mkdir(parents=True,exist_ok=True)
    if not (worker/'metadata.json').exists():
        study.write(worker/'metadata.json',dict(pid=os.getpid(),cpu_affinity=sorted(_cpu_set()),
            CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),JAX_PLATFORMS=os.environ.get('JAX_PLATFORMS'),
            OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'),OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS')))
    if created:study.append(worker/'raw_trials.jsonl',row)
    for source,digest in guard.items():
        if study.digest(source)!=digest:raise RuntimeError(f'Runtime source changed during playback: {source}')
    segments=Path(row['evidence_dir'])/'segments.json'
    return row,json.loads(segments.read_text()) if segments.exists() else [],created


def timestamp():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def quality(row,segments,*,handoff=False):
    attempts=[a for s in segments for a in s.get('tracker_report',{}).get('attempts',[]) if a.get('real_playback')]
    return bool(row['success'] and not row['fall'] and attempts
                and all(a.get('quality_admitted') is True for a in attempts)
                and (not handoff or row.get('tracker_switches_completed',0)>0))


class Commissioning:
    def __init__(self,out,workers=4):
        self.workers=workers
        self._case_cache={}
        allowed=sorted(_cpu_set())
        self.cores=allowed[:workers]
        self.out=out;out.mkdir(parents=True,exist_ok=True)
        self.base=out/'base'
        if not (self.base/'manifest.json').exists():study.prepare(self.base,tracker='auto')
        self.manifest=json.loads((self.base/'manifest.json').read_text())
        self.config=yaml.safe_load((self.base/'harness.yaml').read_text())
        self.registry=TrackerRegistry.from_config(self.config,repo_root=ROOT)
        self.trackers=list(self.config['trackers']['enabled_tracker_ids'])
        self.matrix_path=out/'independent_validation_matrix.json'
        if not self.matrix_path.exists():study.write(self.matrix_path,dict(schema_version=1,skills={}))
        self.matrix=CompatibilityMatrix(self.matrix_path)
        self.state=dict(phase='initializing',started_at=timestamp(),scope='engineering check / not a benchmark',
                        workers=workers,worker_cpu_cores=self.cores,threads_per_worker=1,GPU_enabled=False,
                        seeds=SEEDS,trackers=self.trackers,models_frozen=True,test_time_gradient_updates=0)
        self.assets={}
        harness=HarnessOrchestrator(None,SkillRegistry.from_yaml(self.base/'skills.yaml'),None,None,self.config)
        try:
            for action,entry in self.manifest['assets'].items():
                asset=entry['asset_id']
                if asset in self.assets:continue
                motion=harness.skill_adapter.load_entry(asset)
                reference=CanonicalReference(fps=motion.fps,root_pos=motion.root_pos,root_rot=motion.root_rot,dof_pos=motion.dof_pos)
                self.assets[asset]=dict(action=action,asset=asset,fingerprint=reference_fingerprint(reference))
        finally:harness.close()
        self.guard={ROOT/k:v for k,v in self.manifest['hashes'].items() if k.endswith('.py')}
        self.guard[Path(__file__).resolve()]=study.digest(__file__)
        self.status(calibration_planned=len(self.assets)*len(self.trackers)*len(SEEDS))

    def status(self,**updates):
        self.state.update(updates,updated_at=timestamp())
        study.write(self.out/'status.json',self.state)

    def record_row(self,row):
        path=self.out/'raw_validation_trials.jsonl'
        if not hasattr(self,'_recorded_trial_keys'):
            self._recorded_trial_keys={json.loads(line)['trial_key'] for line in path.read_text().splitlines() if line} if path.exists() else set()
        if row['trial_key'] not in self._recorded_trial_keys:
            study.append(path,row)
            self._recorded_trial_keys.add(row['trial_key'])

    def unchanged(self):
        for path,digest in self.guard.items():
            if study.digest(path)!=digest:raise RuntimeError(f'Runtime source changed during validation: {path}')

    def case(self,source,seed,target=None):
        cache_key=(source,seed,target)
        if cache_key in self._case_cache:return self._case_cache[cache_key]
        name=f'{source}_to_{target}' if target else source
        case=self.out/('handoffs' if target else 'calibration')/name/str(seed)
        case.mkdir(parents=True,exist_ok=True)
        config=configure_tracker_selection(self.config,source)
        config['trackers']['compatibility_matrix']=str(self.matrix_path)
        if target:
            config['trackers']['enabled_tracker_ids']=list(dict.fromkeys([source,target]))
            routing=config['tracker_routing']
            routing.update(enabled=True,autonomous=False,mode='sequence_risk_aware',
                           execution_protocol='one_shot',freeze_validation_db=True,
                           forced_tracker_path=[source,target])
            routing.pop('single_tracker_id',None)
        rng=np.random.default_rng(seed)
        angle=float(rng.uniform(-np.pi,np.pi))
        config['experiment_perturbations']=[dict(boundary_index=0,kind='velocity',
            magnitude=float(rng.uniform(.005,.02)),direction=[np.cos(angle).item(),np.sin(angle).item(),0.])]
        for filename in ('skills.yaml','production_assets.json'):
            if not (case/filename).exists():shutil.copyfile(self.base/filename,case/filename)
        (case/'harness.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
        manifest=dict(self.manifest,tracker_selection=f'validation:{name}',scope='independent engineering validation')
        study.write(case/'manifest.json',manifest)
        self._case_cache[cache_key]=(case,manifest)
        return case,manifest

    def run_trials(self,jobs,consume):
        workers=getattr(self,'workers',1)
        if workers==1:
            for job in jobs:
                case=Path(job['case']);manifest=json.loads((case/'manifest.json').read_text())
                row,segments=self.episode(case,manifest,job['task'],job['seed'])
                consume(job,row,segments)
            return
        iterator=iter(jobs)
        # Keep only one in-flight trial per worker so an error cannot queue
        # the entire remaining experiment behind a failed infrastructure check.
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
                initializer=worker_initialize,initargs=(self.cores,)) as pool:
            pending={}
            def submit():
                job=next(iterator,None)
                if job is None:return
                future=pool.submit(evaluate_case,job,self.guard,str(self.out/'workers'))
                pending[future]=job
            for _ in range(workers):submit()
            try:
                while pending:
                    done,_=wait(pending,return_when=FIRST_COMPLETED)
                    for future in done:
                        job=pending.pop(future)
                        row,segments,created=future.result()
                        self.record_row(row)
                        if row['failure_category'] in {'resource','runtime'}:
                            raise RuntimeError(f"Recorded infrastructure failure: {row.get('error')}; {row['evidence_dir']}")
                        print(json.dumps({k:row.get(k) for k in ('trial_key','success','fall','failure_category','observed_tracker_path')}),flush=True)
                        consume(job,row,segments)
                        submit()
            finally:
                for future in pending:future.cancel()

    def episode(self,case,manifest,task,seed):
        self.unchanged()
        path=case/'episodes/choreo'/task['task_id']/str(seed)/'episode.json'
        if path.exists():row=json.loads(path.read_text())
        else:
            row=study.trial(case,manifest,task,'choreo',seed)
        self.record_row(row)
        self.unchanged()
        segments_path=Path(row['evidence_dir'])/'segments.json'
        segments=json.loads(segments_path.read_text()) if segments_path.exists() else []
        print(json.dumps({k:row.get(k) for k in ('trial_key','success','fall','failure_category','error','observed_tracker_path')}),flush=True)
        if row['failure_category'] in {'resource','runtime'}:
            raise RuntimeError(f"Recorded infrastructure failure: {row.get('error')}; see {row['evidence_dir']}")
        return row,segments

    def calibrate(self):
        self.status(phase='independent_action_validation')
        # Rebuild from preserved per-episode results on resume; never double-count.
        study.write(self.matrix_path,dict(schema_version=1,skills={}))
        self.matrix=CompatibilityMatrix(self.matrix_path)
        jobs=[]
        for asset,item in sorted(self.assets.items()):
            for tracker in self.trackers:
                profile=self.registry.get(tracker)
                for seed in SEEDS:
                    case,manifest=self.case(tracker,seed)
                    task=dict(task_id=f'calibration_{tracker}_{asset}',sequence_length=1,
                              actions=[item['action']],prompt='Independent registered SkillMotion validation')
                    jobs.append(dict(case=str(case),task=task,seed=seed,asset=asset,tracker=tracker))
        completed=[0]
        def consume(job,row,segments):
                    item=self.assets[job['asset']];profile=self.registry.get(job['tracker'])
                    skill=next((s for s in segments if s['kind']=='skill'),{})
                    attempts=skill.get('tracker_report',{}).get('attempts',[])
                    observed=attempts[-1] if attempts else {}
                    self.matrix.update(asset_id=job['asset'],action_id=item['action'],fingerprint=item['fingerprint'],
                        profile=profile,report=dict(quality_admitted=quality(row,segments),
                            completed=row['success'],fell=row['fall'],failure_reason=row.get('error') or str(row.get('failure_reasons')),
                            tracking_error_mean=skill.get('mean_maje_rad'),
                            foot_slip_mean_mps=observed.get('foot_slip_mean_mps'),
                            joint_limit_violation_frame_ratio=observed.get('joint_limit_violation_frame_ratio')))
                    completed[0]+=1
                    self.status(calibration_completed=completed[0],last_trial=row['trial_key'])
        self.run_trials(jobs,consume)

    def proposals(self):
        config=copy.deepcopy(self.config);config['trackers']['compatibility_matrix']=str(self.matrix_path)
        harness=HarnessOrchestrator(None,SkillRegistry.from_yaml(self.base/'skills.yaml'),None,None,config)
        best={};scores={}
        try:
            for asset,item in self.assets.items():
                records=self.matrix.records(asset,item['fingerprint'])
                category=(self.matrix._load()['skills'].get(asset) or {}).get('category','unknown')
                candidates=harness.tracker_adapter._candidate_scores(asset_id=asset,fingerprint=item['fingerprint'],category=category)
                eligible=[c for c in candidates if (records.get(c['tracker_id']) or {}).get('admitted_runs')==len(SEEDS)
                          and (records.get(c['tracker_id']) or {}).get('runs')==len(SEEDS)]
                if eligible:best[asset]=eligible[0]['tracker_id'];scores[asset]={c['tracker_id']:c['utility'] for c in eligible}
        finally:harness.close()
        pairs={}
        for task in json.loads((self.base/'tasks.json').read_text()):
            for a,b in zip(task['actions'],task['actions'][1:]):
                source=self.manifest['assets'][a]['asset_id'];target=self.manifest['assets'][b]['asset_id']
                left,right=best.get(source),best.get(target)
                if not left or not right or left==right:continue
                gain=scores[target][right]-scores[target].get(left,-1.)
                if gain<float(self.config['tracker_routing'].get('min_switch_gain',.05)):continue
                key=(source,target,left,right)
                pairs[key]=dict(source_asset=source,target_asset=target,source_action=a,target_action=b,
                                source_tracker=left,target_tracker=right,gain=gain)
        result=sorted(pairs.values(),key=lambda p:(-p['gain'],p['source_asset'],p['target_asset']))
        study.write(self.out/'handoff_proposals.json',dict(scope='independent validation scores; not test outcomes',pairs=result))
        return result

    def handoffs(self,pairs):
        self.status(phase='directed_handoff_validation',handoff_pairs=len(pairs))
        routes=[];jobs=[];results={}
        for pair in pairs:
            key=handoff_key(pair)
            results[key]=[]
            for seed in SEEDS:
                case,manifest=self.case(pair['source_tracker'],seed,pair['target_tracker'])
                task=dict(task_id='handoff_'+key,sequence_length=2,
                          actions=[pair['source_action'],pair['target_action']],prompt='Declared directed engineering handoff')
                jobs.append(dict(case=str(case),task=task,seed=seed,pair_key=key))
        def consume(job,row,segments):
            results[job['pair_key']].append(dict(trial_key=row['trial_key'],evidence_dir=row['evidence_dir'],
                                               admitted=quality(row,segments,handoff=True)))
            self.status(handoff_trials_completed=sum(len(v) for v in results.values()))
        self.run_trials(jobs,consume)
        for checked,pair in enumerate(pairs,1):
            key=handoff_key(pair)
            trials=results[key]
            if len(trials)==len(SEEDS) and all(t['admitted'] for t in trials):
                source=self.registry.get(pair['source_tracker']);target=self.registry.get(pair['target_tracker'])
                evidence=dict(source_asset_id=pair['source_asset'],target_asset_id=pair['target_asset'],
                    source_tracker_id=source.name,target_tracker_id=target.name,
                    source_asset_fingerprint=self.assets[pair['source_asset']]['fingerprint'],
                    target_asset_fingerprint=self.assets[pair['target_asset']]['fingerprint'],
                    source_checkpoint_sha256=source.checkpoint_sha256,target_checkpoint_sha256=target.checkpoint_sha256,
                    source_secondary_checkpoint_sha256=source.secondary_checkpoint_sha256,
                    target_secondary_checkpoint_sha256=target.secondary_checkpoint_sha256,
                    source_profile_sha256=study.digest(source.profile_path),target_profile_sha256=study.digest(target.profile_path),
                    quality_admitted=True,switch_completed=True,validation_seeds=SEEDS,validation_trials=trials,
                    scope='engineering admission, all independent-seed quality and real switch checks passed')
                path=self.out/'admitted_handoffs'/(key+'.json');study.write(path,evidence)
                route={k:evidence[k] for k in ('source_asset_id','target_asset_id','source_tracker_id','target_tracker_id')}
                route.update(pairwise_validation=str(path),pairwise_validation_sha256=study.digest(path))
                routes.append(route)
            study.write(self.out/'validated_handoff_routes.json',routes)
            self.status(handoffs_checked=checked,admitted_handoff_routes=len(routes))
        config=copy.deepcopy(self.config);config['trackers']['compatibility_matrix']=str(self.matrix_path)
        config['tracker_routing']['validated_handoff_routes']=routes
        path=self.out/'harness.validated.yaml';path.write_text(yaml.safe_dump(config,sort_keys=False))
        return path

    def run(self):
        self.unchanged();self.calibrate();config=self.handoffs(self.proposals());self.unchanged()
        final=self.out/'full_transition_study'
        if not (final/'manifest.json').exists():study.prepare(final,tracker='auto',base_config=config)
        command=[sys.executable,str(ROOT/'scripts/tools/run_transition_study.py')]
        subprocess.run(command+['audit-routing','--output-dir',str(final)],cwd=ROOT,check=True)
        audit=json.loads((final/'routing_audit.json').read_text())
        if audit['sequences_with_planned_switches']==0:
            self.status(phase='no_validated_switch_benefit',detail='Independent data/admission did not yield a selected switch; no forced selection or full rerun')
            return
        self.status(phase='full_five_method_evaluation',switching_sequences=audit['sequences_with_planned_switches'])
        # Freeze Python runtime for the long run without replacing the live mainline.
        workspace=final/'runtime_snapshot';shutil.copytree(final/'source_snapshot',workspace,dirs_exist_ok=True)
        for name in ('assets','configs','experiments','external','external_baselines','third_party','outputs'):
            if (ROOT/name).exists() and not (workspace/name).exists():(workspace/name).symlink_to(ROOT/name,target_is_directory=True)
        (workspace/'agent.md').symlink_to(ROOT/'agent.md')
        processes=[]
        for shard in range(self.workers):
            command=[sys.executable,str(workspace/'scripts/tools/run_transition_study.py'),'run',
                     '--output-dir',str(final),'--num-shards',str(self.workers),'--shard-id',str(shard)]
            if shutil.which('taskset'):command=['taskset','-c',str(self.cores[shard])]+command
            with (final/f'worker_{shard}.stdout.log').open('ab') as stdout,(final/f'worker_{shard}.stderr.log').open('ab') as stderr:
                processes.append(subprocess.Popen(command,cwd=workspace,stdout=stdout,stderr=stderr))
        codes=[process.wait() for process in processes]
        if any(codes):raise RuntimeError(f'Formal worker exit codes: {codes}')
        subprocess.run([sys.executable,str(ROOT/'scripts/tools/report_transition_study.py'),'--output-dir',str(final)],cwd=ROOT,check=True)
        self.status(phase='complete',evaluation_directory=str(final))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.workers<1 or args.workers>len(_cpu_set()):parser.error('Invalid worker count')
        job=Commissioning(out,args.workers)
        try:job.run()
        except BaseException as exc:
            job.status(phase='stopped_with_evidence',error=f'{type(exc).__name__}: {exc}');raise


if __name__=='__main__':main()
