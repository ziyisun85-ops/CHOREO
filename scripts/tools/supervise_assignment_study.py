"""Keep one offline calibration worker alive and preserve every interrupted attempt."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def event(control, kind, **fields):
    row = dict(time_utc=datetime.now(timezone.utc).isoformat(), event=kind, **fields)
    with (control / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(row) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def recover(out, control):
    """Only uncommitted attempts move; completed trials and their outcomes never change."""
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = set()
        for raw in (out / 'workers').glob('*/raw.jsonl'):
            data = raw.read_bytes()
            offset = 0
            for line in data.splitlines(keepends=True):
                try:
                    row = json.loads(line)
                except ValueError:
                    if offset + len(line) != len(data):
                        raise ValueError(f'Corrupt interior JSONL record: {raw}')
                    saved = control / f'partial_jsonl_{time.time_ns()}.bin'
                    saved.write_bytes(line)
                    with raw.open('r+b') as stream:
                        stream.truncate(offset)
                        stream.flush()
                        os.fsync(stream.fileno())
                    event(control, 'partial_append_preserved', source=str(raw), saved=str(saved))
                    break
                done.add(row['trial_key'])
                offset += len(line)
            # A valid final JSON object can survive without its newline.
            if data and offset == len(data) and not data.endswith(b'\n'):
                with raw.open('ab') as stream:
                    stream.write(b'\n')
        for directory in (out / 'episodes').iterdir():
            if directory.name in done or (directory / 'episode.json').exists():
                continue
            if directory.is_symlink():
                raise ValueError(f'Unexpected incomplete inherited episode: {directory}')
            if any(directory.iterdir()):
                saved = control / 'interrupted_attempts' / f'{directory.name}_{time.time_ns()}'
                saved.parent.mkdir(exist_ok=True)
                directory.rename(saved)
                event(control, 'interrupted_attempt_preserved', trial_key=directory.name, saved=str(saved))
        return len(done)


def _boot_id():
    path = Path('/proc/sys/kernel/random/boot_id')
    return path.read_text().strip() if path.exists() else None


def evidence(out):
    stats = [raw.stat() for raw in (out / 'workers').glob('*/raw.jsonl')]
    result = dict(raw_bytes=sum(stat.st_size for stat in stats),
                  last_record_unix=max((stat.st_mtime for stat in stats), default=None),
                  free_disk_bytes=shutil.disk_usage(out).free,
                  boot_id=_boot_id())
    try:
        group = Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1]
        counters = Path('/sys/fs/cgroup') / group.lstrip('/') / 'memory.events'
        result['cgroup_memory_events'] = counters.read_text()
    except (OSError, IndexError):
        result['cgroup_memory_events'] = 'unavailable'
    return result


def exit_details(code):
    return dict(returncode=code, signal=signal.Signals(-code).name if code < 0 else None)


def existing_worker_alive(out):
    receipt = out / 'resume_receipt.json'
    if not receipt.exists():
        return False
    pid = json.loads(receipt.read_text())['pid']
    try:
        args = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
        return str(out / 'resume.py').encode() in args
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    control = out / 'supervisor'
    control.mkdir(exist_ok=True)
    lock = (control / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = control / 'heartbeat.json'
    if previous.exists():
        event(control, 'previous_supervisor_disappeared_or_restarted', previous=json.loads(previous.read_text()),
              note='Use service journal for exit status; SIGKILL/power loss cannot run a signal handler.')
    stop = []
    def request_stop(signum, _frame):
        stop.append(signum)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, request_stop)
    event(control, 'supervisor_started', pid=os.getpid(), **evidence(out))
    attempt = 0
    observing_existing = False
    while not stop:
        attempt += 1
        if shutil.disk_usage(out).free < 10 * 2**30:
            event(control, 'waiting_for_disk', **evidence(out))
            for _ in range(60):
                if stop:
                    break
                time.sleep(1)
            continue
        try:
            # Calibration releases run.lock before freezing/aggregating: wait for
            # the legacy parent too, so the observer cannot race its finalization.
            if existing_worker_alive(out):
                raise BlockingIOError('Original calibration process is still active')
            count = recover(out, control)
        except BlockingIOError:
            if not observing_existing:
                event(control, 'existing_worker_observed',
                      note='Existing run lock held: do not start or terminate another worker.')
                observing_existing = True
            write_json(control / 'heartbeat.json', dict(time_utc=datetime.now(timezone.utc).isoformat(),
                supervisor_pid=os.getpid(), mode='observing_existing_worker', **evidence(out)))
            for _ in range(10):
                if stop:
                    break
                time.sleep(1)
            continue
        except Exception as exc:
            event(control, 'recovery_blocked', error=repr(exc))
            raise
        if observing_existing:
            event(control, 'existing_worker_released_lock',
                  note='Not our child: exit code unavailable. Subsequent managed workers have full exit capture.')
            observing_existing = False
            planned = json.loads((out / 'manifest.json').read_text())['planned_validation_rollouts']
            if (out / 'rule_comparison.json').exists() and (out / 'assignments.json').exists() and count >= planned:
                event(control, 'existing_calibration_complete')
                return 0
        stdout = control / f'attempt_{attempt}_{time.time_ns()}.stdout.log'
        stderr = stdout.with_suffix('.stderr.log')
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        command = [sys.executable, '-u', str(out / 'resume.py')]
        with stdout.open('ab') as so, stderr.open('ab') as se:
            child = subprocess.Popen(command, cwd=out.parents[1], env=env,
                                     stdin=subprocess.DEVNULL, stdout=so, stderr=se,
                                     start_new_session=True)
            event(control, 'worker_started', pid=child.pid, command=command,
                  inherited_records=count, stdout=str(stdout), stderr=str(stderr))
            last_size, last_change = None, time.monotonic()
            reason = None
            while child.poll() is None:
                sample = evidence(out)
                if sample['raw_bytes'] != last_size:
                    last_size, last_change = sample['raw_bytes'], time.monotonic()
                write_json(control / 'heartbeat.json', dict(time_utc=datetime.now(timezone.utc).isoformat(),
                    supervisor_pid=os.getpid(), worker_pid=child.pid, attempt=attempt, **sample))
                if stop or time.monotonic() - last_change > 1800:
                    reason = 'requested_stop' if stop else 'no_completed_record_for_1800_seconds'
                    event(control, 'worker_termination_requested', reason=reason, pid=child.pid)
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                    break
                for _ in range(10):
                    if stop or child.poll() is not None:
                        break
                    time.sleep(1)
            code = child.wait()
            # Clean up only this worker's own native subprocess group before resuming.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        event(control, 'worker_exited', **exit_details(code), reason=reason,
              stderr_tail=stderr.read_text(errors='replace')[-8000:], **evidence(out))
        if code == 0:
            write_json(control / 'completed.json', dict(time_utc=datetime.now(timezone.utc).isoformat()))
            return 0
        event(control, 'restart_scheduled', delay_seconds=60)
        for _ in range(60):
            if stop:
                break
            time.sleep(1)
    event(control, 'supervisor_stopped', received_signal=signal.Signals(stop[0]).name)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
