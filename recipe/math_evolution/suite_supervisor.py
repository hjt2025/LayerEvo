"""Durable fair scheduling, bounded stalls and retries for all six math experiments."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from recipe.math_evolution.run_experiment import read, write
from recipe.math_evolution.run_six_suite import ARMS


def complete(root, arm):
    for year in ['aime2024', 'aime2025']:
        path = (root / f'shared/baseline_{year}/summary.json' if arm == 'baseline'
                else root / f'arms/{arm}/{year}/summary.json')
        if not path.exists():
            return False
        row = read(path)
        if row.get('total') != 30 or row.get('total_samples') != 360:
            return False
    return arm == 'baseline' or (root / f'arms/{arm}/status.json').exists()


def cleanup_training(include_rl=False):
    units = ['layerevo-math256-training-local.service']
    remote_units = ['layerevo-math256-training.service']
    if include_rl:
        units.append('layerevo-mathrl-ray-head.service')
        remote_units.append('layerevo-mathrl-ray-worker.service')
    subprocess.run(['systemctl', '--user', 'stop', *units],
                   capture_output=True, timeout=45)
    subprocess.run(['ssh', '-o', 'ConnectTimeout=10', 'tsinghua@219.223.185.205',
                    'systemctl --user stop ' + ' '.join(remote_units) + ' 2>/dev/null || true'],
                   capture_output=True, timeout=45)


def grpo_readiness(root, source):
    """Queue a real two-update check before the additional experiments."""
    import asyncio
    from recipe.math_evolution.dual_backend import DualBackend
    from recipe.math_evolution.tasks import load_tasks
    folder = root / 'grpo_readiness'
    if (folder / 'complete.json').exists():
        return
    manifest = read(source / 'manifest.json')
    ids = set(manifest['evolution_ids'][:4])
    tasks = [t for t in load_tasks('dapo', Path('/home/tsinghua/LayerEvo/data/slime/retool'))
             if t.metadata['task_id'] in ids]
    manifest['evolution_ids'] = [t.metadata['task_id'] for t in tasks]
    write(folder / 'manifest.json', manifest)

    async def run():
        backend = DualBackend(root)
        await backend.fit_grpo(tasks, source / 'baseline_prompt.j2', folder / 'manifest.json', folder / 'job')
        await backend.ensure()
    asyncio.run(run())
    write(folder / 'complete.json', {'world_size': 2, 'tasks': 4, 'optimizer_updates': 2,
                                    'production_initial_adapter': None, 'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--enable-rl', action='store_true')
    parser.add_argument('--source-suite', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.enable_rl and not args.source_suite:
        parser.error('--enable-rl requires --source-suite')
    lock = (root / 'supervisor.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    selected = [a for a in ARMS if a[1] == 'free'] if args.enable_rl else ARMS
    order = [f'{m}_{l.lower()}' for m, l, _ in selected] + ['baseline']
    total = len(selected)
    path = root / 'supervisor_state.json'
    state = read(path) if path.exists() else {}
    failures = state.get('failures', {})
    retry_after = {}
    stopping = False
    child = None
    resources_owned = not args.enable_rl

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while not stopping:
            if args.enable_rl:
                source_state = args.source_suite / 'supervisor_state.json'
                source_done = source_state.exists() and read(source_state).get('state') == 'complete'
                if not source_done:
                    write(path, {'state': 'waiting_for_original_six', 'source_suite': str(args.source_suite),
                                 'completed': 0, 'total': total, 'time': time.time()})
                    time.sleep(30)
                    continue
                resources_owned = True
                write(path, {'state': 'grpo_readiness', 'completed': 0, 'total': total, 'time': time.time()})
                grpo_readiness(root, args.source_suite)
            pending = [arm for arm in order if not complete(root, arm)]
            if not pending:
                write(path, {'state': 'complete', 'completed': total, 'total': total,
                             'baseline_complete': True, 'failures': failures, 'time': time.time()})
                break
            eligible = [arm for arm in pending if retry_after.get(arm, 0) <= time.time()]
            if not eligible:
                time.sleep(30)
                continue
            # A failing arm waits while the other requested experiments make progress.
            arm = eligible[0]
            cleanup_training(args.enable_rl)
            command = [str(Path('/home/tsinghua/LayerEvo/.venv/bin/python')), '-u',
                       '-m', 'recipe.math_evolution.run_six_suite', '--output', str(root), '--arm', arm]
            if args.enable_rl:
                command += ['--enable-rl', '--source-suite', str(args.source_suite.resolve())]
            log_path = root / f'worker_{arm}.log'
            write(path, {'state': 'running', 'arm': arm, 'command': command, 'failures': failures,
                         'completed': sum(complete(root, a) for a in order[:-1]), 'total': total,
                         'time': time.time()})
            with log_path.open('a') as log:
                child = subprocess.Popen(command, cwd='/home/tsinghua/LayerEvo', stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                started = time.time()
                while child.poll() is None and not stopping:
                    time.sleep(20)
                    activity = max(log_path.stat().st_mtime, started)
                    status = root / 'status.json'
                    if status.exists():
                        activity = max(activity, status.stat().st_mtime)
                    if time.time() - activity > 5400:
                        write(root / 'watchdog_last.json', {'arm': arm, 'reason': '90 minutes without progress',
                                                           'time': time.time()})
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(timeout=35)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                        break
                if stopping and child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                try:
                    code = child.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    code = child.wait()
            cleanup_training(args.enable_rl)
            if code != 0 or not complete(root, arm):
                failures[arm] = failures.get(arm, 0) + 1
                retry_after[arm] = time.time() + min(900, 60 * failures[arm])
                write(path, {'state': 'retry_scheduled', 'arm': arm, 'exit_code': code,
                             'failures': failures, 'retry_after': retry_after[arm], 'time': time.time()})
            child = None
    finally:
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        if resources_owned:
            cleanup_training(args.enable_rl)


if __name__ == '__main__':
    main()
