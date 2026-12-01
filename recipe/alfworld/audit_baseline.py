"""Check the corrected public action interface, then schedule a fresh full baseline."""

import argparse
import asyncio
from collections import defaultdict
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from recipe.agent_benchmarks.run_suite import read, write, phase
from recipe.agent_benchmarks.provider import MODEL
from benchmarks.alfworld.task import load_benchmark_tasks


def verify_full_baseline(root):
    expected = {task.task_id: task.game_file for task in load_benchmark_tasks('test')}
    records = []
    for path in (root / 'alfworld/baseline_test/tasks').glob('*/result.json'):
        row, outcome = read(path), read(path.parent / 'outcome.json')
        if row['task_id'] not in expected or row['split'] != 'test':
            raise ValueError('Baseline result outside the pinned test partition')
        if Path(outcome['game_file']).resolve() != Path(expected[row['task_id']]).resolve():
            raise ValueError('Environment game differs from its task ID')
        if row['passed'] != bool(outcome['won']) or row['exit_reason'] == 'error':
            raise ValueError('Model score is inconsistent with environment outcome')
        records.append(row)
    if len(records) != len(expected) or {row['task_id'] for row in records} != set(expected):
        raise ValueError('Full baseline verification requires all pinned test episodes')
    passed = sum(row['passed'] for row in records)
    summary = read(root / 'alfworld/baseline_test/summary.json')
    if summary['passed'] != passed or not summary['complete']:
        raise ValueError('Baseline summary does not match its episode outcomes')
    write(root / 'final_integrity_check.json', {'complete': True, 'total': len(records), 'passed': passed,
          'accuracy': passed / len(records), 'environment_win_and_game_identity_verified': True,
          'runtime_errors': 0, 'interface_version': 2, 'time': time.time()})


async def smoke(root):
    # The ongoing OfficeQA L1/L2 searches both use raw weights. Verify that the
    # shared endpoints expose only that model, without loading/restarting replicas.
    for port in [18090, 18091]:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=10) as response:
            cards = json.load(response)['data']
        if [card['id'] for card in cards] != ['qwen3.5-4b']:
            raise ValueError('Expected the unadapted Qwen replica for the interface diagnostic')
    tasks = {split: load_benchmark_tasks(split) for split in ['train', 'test']}
    manifest = {'model': MODEL, 'benchmarks': {'alfworld': {
        split: [task.task_id for task in rows] for split, rows in tasks.items()}},
        'split_sha256': {'alfworld': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest()},
        'generation': {'temperature': 1., 'thinking': False, 'max_tokens_per_call': 8192},
        'budgets': {'token_budget': 10000000, 'max_steps': 400, 'max_env_steps': 300, 'episode_timeout': 7200},
        'alfworld_interface_version': 2, 'scope': 'Train-only model interface diagnostic; not full benchmark score'}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Interface diagnostic protocol changed')
    write(root / 'manifest.json', manifest)
    groups = defaultdict(list)
    for task in tasks['train']:
        groups[task.task_type].append(task)
    selected = [task for group in groups.values() for task in group[:2]]
    await phase(root, 'alfworld', 'train', {'skills': '', 'workflow': {}, 'adapter': None},
                root / 'alfworld/smoke', concurrency=4, selected=selected)
    summary = read(root / 'alfworld/smoke/summary.json')
    if summary['errors']:
        raise RuntimeError('Model interface check contains runtime errors')
    write(root / 'model_smoke_receipt.json', {'scope': manifest['scope'], **summary})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-output', type=Path, required=True)
    parser.add_argument('--officeqa-queue', type=Path, required=True)
    args = parser.parse_args()
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger('LiteLLM').setLevel(logging.WARNING)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    marker = root / 'officeqa_handoff.json'
    if (root / 'status.json').exists() and read(root / 'status.json').get('state') == 'complete':
        return
    # A failed baseline attempt restores OfficeQA in finally; reacquire a safe
    # turn boundary before every retry, rather than letting both jobs overlap.
    if marker.exists():
        marker.unlink()
    if not marker.exists():
        if not (root / 'model_smoke_receipt.json').exists():
            asyncio.run(smoke(root))
        cursor = args.officeqa_queue / 'cursor.json'
        initial = read(cursor) if cursor.exists() else {}
        while True:
            active = subprocess.run(['systemctl', '--user', 'is-active', '--quiet',
                                     'layerevo-officeqa-layer-search-queue.service']).returncode == 0
            current = read(cursor) if cursor.exists() else {}
            if not active or current != initial:
                break
            write(root / 'status.json', {'state': 'waiting_for_officeqa_turn_boundary',
                                        'cursor': initial, 'time': time.time()})
            time.sleep(2)
        subprocess.run(['systemctl', '--user', 'stop', 'layerevo-officeqa-layer-search-queue.service'], check=True)
        write(marker, {'time': time.time(), 'resume': 'Restart OfficeQA queue after the full ALFWorld baseline'})
    write(root / 'status.json', {'state': 'full_baseline_running', 'time': time.time()})
    command = [sys.executable, '-u', '-m', 'recipe.agent_benchmarks.run_suite',
        '--output', str(args.baseline_output.resolve()), '--benchmarks', 'alfworld', '--baseline-only',
        '--token-budget', '10000000', '--max-steps', '400', '--max-env-steps', '300',
        '--episode-timeout', '7200', '--concurrency', '24', '--smoke-source', str(root)]
    try:
        with (root / 'full_baseline.log').open('a') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Corrected ALFWorld baseline exited {result.returncode}')
        verify_full_baseline(args.baseline_output.resolve())
        write(root / 'status.json', {'state': 'complete', 'baseline_output': str(args.baseline_output),
                                     'time': time.time()})
    finally:
        subprocess.run(['systemctl', '--user', 'start', 'layerevo-officeqa-layer-search-queue.service'], check=True)


if __name__ == '__main__':
    main()
