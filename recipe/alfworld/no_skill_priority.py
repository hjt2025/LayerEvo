"""Run a format-only baseline between complete evolution sampling phases."""

import argparse
import asyncio
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend

UNIT = 'layerevo-alfworld-extended.service'


def control(action):
    subprocess.run(['systemctl', '--user', action, UNIT], check=True)


def active():
    return subprocess.run(['systemctl', '--user', 'is-active', '--quiet', UNIT]).returncode == 0


def pause_at_boundary(root, source):
    marker = root / 'paused_queue.json'
    if marker.exists():
        if active():
            raise RuntimeError('Queue was restarted during the priority evaluation')
        return True
    while active():
        state = read(source / 'status.json')
        if state.get('stage') == 'analyze_and_update':
            control('freeze')
            try:
                pending = [f for f in source.glob('*/epoch*/train/tasks/*/sample*/attempt.json')
                           if not (f.parent / 'result.json').exists()]
                pending += [f for f in source.glob('*/epoch*/test/tasks/*/attempt.json')
                            if not (f.parent / 'result.json').exists()]
                if not pending:
                    # systemd thaws a frozen unit when stopping it.
                    control('stop')
                    write(marker, {'unit': UNIT, 'boundary': state, 'time': time.time()})
                    return True
            finally:
                if active():
                    control('thaw')
        write(root / 'priority_status.json', {'state': 'waiting_for_safe_sampling_boundary',
            'queue': state, 'time': time.time()})
        time.sleep(5)
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--queue', required=True, type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'priority.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / 'summary.json').exists():
        if (root / 'paused_queue.json').exists() and not active():
            control('start')
        return
    resume = pause_at_boundary(root, args.queue.resolve())
    try:
        write(root / 'priority_status.json', {'state': 'running_no_initial_skill_test', 'time': time.time()})
        asyncio.run(DualBackend(root, tool_calling=True).ensure(None))
        subprocess.run([sys.executable, '-u', '-m', 'recipe.alfworld.text_baseline',
            '--output', str(root), '--split', 'test', '--samples-per-task', '1',
            '--concurrency', '16', '--shared-replicas', '--omit-initial-skill'], check=True)
        write(root / 'priority_status.json', {'state': 'complete', 'summary': read(root / 'summary.json'),
                                               'time': time.time()})
    finally:
        if resume:
            control('start')
            write(root / 'queue_resumed.json', {'unit': UNIT, 'time': time.time()})


if __name__ == '__main__':
    main()
