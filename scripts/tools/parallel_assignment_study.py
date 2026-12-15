"""Run disjoint CPU validation shards, each with its own recovery supervisor."""
import argparse
import fcntl
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/tools'))
from supervise_assignment_study import event, write_json


def read_rows(path, partial=False):
    lines = path.read_text().splitlines()
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except ValueError:
            if not partial or i != len(lines) - 1:
                raise
    return rows


def merge_rows(groups):
    result = {}
    for rows in groups:
        for row in rows:
            key = row['trial_key']
            if key in result and result[key] != row:
                raise ValueError(f'Conflicting trial result: {key}')
            result[key] = row
    return result


def clone_inputs(source, out):
    out.mkdir(parents=True, exist_ok=True)
    for name in ['study.json', 'manifest.json', 'skills.yaml', 'harness.yaml',
                 'assets.json', 'tasks.json', 'transitions.yaml', 'production_assets.json',
                 'original_compatibility_matrix.json']:
        shutil.copy2(source / name, out / name)
    (out / 'source_snapshot').symlink_to(source / 'source_snapshot', target_is_directory=True)
    (out / 'episodes').mkdir()
    freeze_source_paths(out)


def freeze_source_paths(out):
    manifest = json.loads((out / 'manifest.json').read_text())
    remaps = {}
    for name, expected in list(manifest['hashes'].items()):
        try:
            relative = Path(name).relative_to(ROOT)
        except ValueError:
            continue
        if relative.parts[0] not in {'execution_runtime', 'source_adapter', 'task_plan', 'scripts'} or relative.suffix != '.py':
            continue
        frozen = out / 'source_snapshot' / relative
        if not frozen.is_file():
            raise ValueError(f'No frozen source for {name}')
        if hashlib.sha256(frozen.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen source hash differs: {name}')
        del manifest['hashes'][name]
        manifest['hashes'][str(frozen)] = expected
        remaps[name] = str(frozen)
    write_json(out / 'manifest.json', manifest)
    write_json(out / 'source_path_remaps.json', remaps)


def write_worker_launcher(work, workers, shard):
    (work / 'resume.py').write_text(
        'import runpy, sys\n'
        f"sys.argv = ['frozen_validation', 'validation', '--output-dir', {str(work)!r}, '--num-shards', {str(workers)!r}, '--shard-id', {str(shard)!r}]\n"
        f"runpy.run_path({str(ROOT / 'scripts/tools/run_frozen_assignment.py')!r}, run_name='__main__')\n")


def prepare(source, out, workers):
    marker = out / 'parallel_receipt.json'
    if marker.exists():
        receipt = json.loads(marker.read_text())
        if receipt['workers'] != workers or receipt['source'] != str(source):
            raise ValueError('Frozen parallel run configuration differs')
        return receipt
    # Never snapshot a live writer. The original run and its evidence stay intact.
    with (source / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        clone_inputs(source, out)
        raw = source / 'workers/validation_1_0/raw.jsonl'
        # A newly prepared study has no validation worker yet. An empty
        # inherited stream uses the same deterministic shard/resume path.
        inherited = raw.read_bytes() if raw.is_file() else b''
        baseline = read_rows(raw) if raw.is_file() else []
        (out / 'inherited_raw.jsonl').write_bytes(inherited)
        for row in baseline:
            (out / 'episodes' / row['trial_key']).symlink_to(source / 'episodes' / row['trial_key'], target_is_directory=True)
        for shard in range(workers):
            work = out / 'shards' / f'shard_{shard}'
            clone_inputs(source, work)
            stream = work / f'workers/validation_{workers}_{shard}/raw.jsonl'
            stream.parent.mkdir(parents=True)
            stream.write_bytes(inherited)
            # The unchanged runtime enforces hash % shards and uses a local run.lock.
            write_worker_launcher(work, workers, shard)
        receipt = dict(source=str(source), workers=workers, inherited_records=len(baseline),
                       device='CPU', threads_per_native_worker=1,
                       partition='int(trial_key,16) % workers; original deterministic trial keys unchanged',
                       scope='Offline validation only; no automatic formal multiskill test',
                       command=sys.argv)
        write_json(marker, receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('Use 1..8 workers')
    source, out = args.source.resolve(), args.output_dir.resolve()
    # Leave user inputs and policies frozen; coordination is separate from Runtime.
    out.parent.mkdir(parents=True, exist_ok=True)
    guard = (out.parent / (out.name + '.coordinator.lock')).open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if out.exists() and not (out / 'parallel_receipt.json').exists():
        out.rename(out.with_name(out.name + f'.interrupted_setup_{time.time_ns()}'))
    receipt = prepare(source, out, args.workers)
    control = out / 'control'
    control.mkdir(exist_ok=True)
    start_check = control / 'start_disk_check.json'
    if not start_check.exists():
        required = json.loads((source / 'study.json').read_text()).get('minimum_start_disk_gib', 0)
        free = shutil.disk_usage(out).free / 2**30
        if free < required:
            event(control, 'waiting_for_start_disk', free_gib=round(free, 2), required_gib=required)
            write_json(control / 'blocked.json', dict(reason='insufficient_start_disk',
                free_gib=round(free, 2), required_gib=required, timestamp_unix=time.time()))
            return 2
        write_json(start_check, dict(free_gib=round(free, 2), required_gib=required,
            timestamp_unix=time.time()))
    event(control, 'parallel_started', workers=args.workers)
    children = []
    for shard in range(args.workers):
        work = out / 'shards' / f'shard_{shard}'
        if (work / 'supervisor/completed.json').exists():
            continue
        with (control / f'shard_{shard}.stdout.log').open('ab') as stdout, (control / f'shard_{shard}.stderr.log').open('ab') as stderr:
            children.append(subprocess.Popen([sys.executable, '-u',
                str(ROOT / 'scripts/tools/supervise_assignment_study.py'), '--output-dir', str(work)],
                cwd=ROOT, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL))
    while True:
        counts = []
        for shard in range(args.workers):
            raw = out / 'shards' / f'shard_{shard}' / f'workers/validation_{args.workers}_{shard}/raw.jsonl'
            counts.append(len(read_rows(raw, partial=True)) - receipt['inherited_records'])
        write_json(control / 'status.json', dict(timestamp_unix=time.time(),
            inherited=receipt['inherited_records'], new_per_shard=counts,
            total=receipt['inherited_records'] + sum(counts), workers=args.workers,
            free_disk_gib=shutil.disk_usage(out).free / 2**30,
            supervisor_pids=[child.pid for child in children if child.poll() is None]))
        failed = [child for child in children if child.poll() not in (None, 0)]
        if failed:
            event(control, 'shard_supervisor_failed', returncodes=[p.returncode for p in failed])
            return 1  # systemd cleans this service's children before restarting.
        if all(child.poll() == 0 for child in children):
            break
        time.sleep(10)
    groups = [read_rows(out / 'inherited_raw.jsonl')]
    for shard in range(args.workers):
        work = out / 'shards' / f'shard_{shard}'
        groups.append(read_rows(work / f'workers/validation_{args.workers}_{shard}/raw.jsonl'))
        for directory in (work / 'episodes').iterdir():
            target = out / 'episodes' / directory.name
            if not target.exists():
                target.symlink_to(directory, target_is_directory=True)
    merged = merge_rows(groups)
    raw = out / 'workers/validation_1_0/raw.jsonl'
    raw.parent.mkdir(parents=True, exist_ok=True)
    temporary = raw.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in merged.values()))
    temporary.replace(raw)
    for mode in ['assign', 'aggregate']:
        subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/tools/run_frozen_assignment.py'),
                        mode, '--output-dir', str(out)], cwd=ROOT, check=True)
    event(control, 'parallel_calibration_complete', records=len(merged))
    write_json(control / 'completed.json', dict(records=len(merged), timestamp_unix=time.time()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
