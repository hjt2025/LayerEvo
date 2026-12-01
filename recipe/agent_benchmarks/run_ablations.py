"""Persistent sequential single-layer ablations after the active benchmark suite."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from recipe.agent_benchmarks.run_suite import read, write


def jobs(root):
    return [{'benchmark': name, 'layer': layer, 'epochs': 1,
             'output': str(root / f'{name}_{layer.lower()}'),
             'budgets': {'token_budget': 5_000_000, 'max_steps': 120,
                         'max_env_steps': 100, 'episode_timeout': 3600} if name == 'officeqa' else {
                             'token_budget': 10_000_000, 'max_steps': 400,
                             'max_env_steps': 300, 'episode_timeout': 7200}}
            for name in ['officeqa', 'alfworld'] for layer in ['L1', 'L2', 'L3']]


def command(job, smoke_source):
    args = [sys.executable, '-u', '-m', 'recipe.agent_benchmarks.run_suite',
            '--output', job['output'], '--benchmarks', job['benchmark'],
            '--epochs', '1', '--layer', job['layer'], '--skip-baseline',
            '--concurrency', '24', '--smoke-source', str(smoke_source)]
    for name, value in job['budgets'].items():
        args += ['--' + name.replace('_', '-'), str(value)]
    return args


def summarize(root, plan):
    rows = []
    for job in plan:
        output = Path(job['output'])
        status = read(output / 'status.json') if (output / 'status.json').exists() else {'state': 'pending'}
        row = {**job, 'status': status}
        summary = output / job['benchmark'] / 'layerevo_test/summary.json'
        if summary.exists():
            row['result'] = read(summary)
        rows.append(row)
    write(root / 'results.json', rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wait-for', type=Path, required=True)
    parser.add_argument('--smoke-source', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = jobs(root)
    manifest = {'jobs': plan, 'wait_for': str(args.wait_for.resolve()),
                'smoke_source': str(args.smoke_source.resolve()),
                'model': 'Qwen3.5-4B instruction model; every job starts from original weights',
                'data': 'Fresh complete train-split roll per job; no held-out data in updates',
                'baseline': 'Reference preceding suite only; budgets changed during that run, so comparison is qualified',
                'sft': 'Verified successful complete episodes only; discard whole episode if any action exceeds8192 tokens',
                'gpus': 2, 'concurrency': 24}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Queue protocol changed; use a fresh output root')
    write(root / 'manifest.json', manifest)
    summarize(root, plan)
    while True:
        previous = args.wait_for / 'status.json'
        if previous.exists() and read(previous).get('state') == 'complete':
            break
        write(root / 'status.json', {'state': 'waiting_for_current_suite',
                                    'source': str(args.wait_for), 'time': time.time()})
        time.sleep(30)
    for index, job in enumerate(plan):
        output = Path(job['output'])
        output.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, 6):
            status = read(output / 'status.json') if (output / 'status.json').exists() else {}
            if status.get('state') in ['complete', 'unavailable_no_sft_data', 'failed_after_retries']:
                break
            write(root / 'status.json', {'state': 'running', 'job': index + 1, 'total_jobs': len(plan),
                                        'benchmark': job['benchmark'], 'layer': job['layer'],
                                        'attempt': attempt, 'time': time.time()})
            with (output / 'supervisor.log').open('a') as log:
                result = subprocess.run(command(job, args.smoke_source.resolve()),
                                        stdout=log, stderr=subprocess.STDOUT)
            summarize(root, plan)
            if result.returncode == 0:
                status = read(output / 'status.json')
                if status.get('state') not in ['complete', 'unavailable_no_sft_data']:
                    raise RuntimeError('Child exited without a terminal experiment status')
                break
            if attempt == 5:
                write(output / 'status.json', {'state': 'failed_after_retries', 'exit_code': result.returncode,
                                               'attempts': attempt, 'time': time.time()})
            else:
                time.sleep(60)
        summarize(root, plan)
    rows = read(root / 'results.json')
    write(root / 'status.json', {'state': 'finished', 'jobs': len(plan),
          'evaluated': sum(row['status'].get('state') == 'complete' for row in rows),
          'unavailable': sum(row['status'].get('state') == 'unavailable_no_sft_data' for row in rows),
          'failed': sum(row['status'].get('state') == 'failed_after_retries' for row in rows),
          'time': time.time()})


if __name__ == '__main__':
    main()
