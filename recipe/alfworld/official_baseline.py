"""Qwen baseline on pinned official ALFWorld evaluation and verbatim native help."""

import argparse
import asyncio
from collections import defaultdict
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from benchmarks.alfworld.run import run_episode
from layerevo.core.model_config import ModelConfig
from recipe.agent_benchmarks.provider import ToolProvider, CAPTURE, MODEL
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend
from recipe.alfworld.official import official_config, upstream_hashes
from recipe.alfworld.official_runtime import make_runtime
from recipe.alfworld.official_session import OfficialSession


async def evaluate(root, smoke, concurrency, shared):
    if not shared:
        await DualBackend(root, tool_calling=True).ensure(None)
    tasks = load_benchmark_tasks('train' if smoke else 'test')
    if smoke:
        groups = defaultdict(list)
        for task in tasks:
            groups[task.task_type].append(task)
        tasks = [group[0] for group in groups.values()]
    provider = ToolProvider()
    provider.kwargs['parallel_tool_calls'] = False
    model, config = ModelConfig(main=provider), make_runtime()
    semaphore, lock = asyncio.Semaphore(concurrency), asyncio.Lock()
    results = {}

    async def one(task):
        folder = root / 'episodes/tasks' / task.task_id.replace(':', '_')
        saved = folder / 'result.json'
        if saved.exists() and read(saved)['exit_reason'] not in ['error', 'interrupted', 'budget_exceeded']:
            results[task.task_id] = read(saved)
            return
        async with semaphore:
            if saved.exists():
                saved.replace(folder / f'failed_attempt_{time.time_ns()}.json')
            if (folder / 'calls').exists():
                (folder / 'calls').replace(folder / f'calls_incomplete_{time.time_ns()}')
            token = CAPTURE.set(folder / 'calls')
            try:
                row, _ = await run_episode(task, model, config, root / 'episodes',
                    max_env_steps=50, max_steps=400, token_budget=10000000,
                    episode_timeout=7200, session_factory=OfficialSession)
            finally:
                CAPTURE.reset(token)
            if row['exit_reason'] in ['error', 'interrupted', 'budget_exceeded']:
                raise RuntimeError(f'Non-official early exit for {task.task_id}: {row["exit_reason"]} {row["error"]}')
            async with lock:
                results[task.task_id] = row
                write(root / 'status.json', {'state': 'running', 'completed': len(results), 'total': len(tasks),
                      'passed': sum(r['passed'] for r in results.values()), 'time': time.time()})
                print('OFFICIAL',len(results),'/',len(tasks),task.task_id,row['passed'],row['env_steps'],flush=True)

    await asyncio.gather(*(one(task) for task in tasks))
    rows = [results[task.task_id] for task in tasks]
    for row in rows:
        outcome = read(root / 'episodes/tasks' / row['task_id'].replace(':', '_') / 'outcome.json')
        if row['passed'] != bool(outcome['won']) or not 0 <= row['env_steps'] <= 50:
            raise ValueError('Official score or step limit mismatch')
    summary = {'state': 'complete', 'scope': 'six-train-task interface smoke' if smoke else 'full134 valid_unseen test',
               'total': len(rows), 'passed': sum(row['passed'] for row in rows),
               'accuracy': sum(row['passed'] for row in rows) / len(rows), 'errors': 0,
               'engine_win_flags_verified': True, 'official_environment_steps': 50, 'time': time.time()}
    write(root / 'results.json', rows)
    write(root / 'summary.json', summary)
    write(root / 'status.json', summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--shared-replicas', action='store_true')
    parser.add_argument('--concurrency', type=int, default=24)
    parser.add_argument('--wait-for-officeqa-turn', type=Path)
    args = parser.parse_args()
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger('LiteLLM').setLevel(logging.WARNING)
    root = args.output.resolve()
    cfg = official_config()
    manifest = {'model': MODEL, 'official_alfworld': '0.4.2', 'official_training_method': cfg['general']['training_method'],
        'official_action_space': cfg['dagger']['action_space'], 'official_max_episode_steps': 50,
        'official_domain_randomization': False, 'official_environment_seed': cfg['general']['random_seed'],
        'upstream_sha256': upstream_hashes(), 'show_admissible_actions': False,
        'qwen_transport_prompt_sha256': hashlib.sha256(Path(__file__).with_name('official_prompt.j2').read_bytes()).hexdigest(),
        'expert_plan': False, 'custom_strategy': False, 'synthetic_done_action': False,
        'loop_detection_termination': False, 'observation': 'unmodified official feedback',
        'task_split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'model_interface': 'Minimal Qwen Act tool wrapper plus verbatim official help; no canonical upstream Qwen prompt exists',
        'model_generation': {'temperature': 1., 'thinking': False, 'seed': 6000, 'top_p': 1., 'top_k': 40,
                             'presence_penalty': 2., 'max_output_tokens': 8192, 'context': 32768},
        'scope': 'train smoke' if args.smoke else 'full134 test',
        'nonbinding_transport_guards': {'model_steps': 400, 'tokens': 10000000, 'timeout_seconds': 7200}}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Official baseline protocol changed')
    write(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists() and read(root / 'summary.json').get('state') == 'complete':
        return
    stopped = False
    try:
        if args.wait_for_officeqa_turn:
            cursor = args.wait_for_officeqa_turn / 'cursor.json'
            initial = read(cursor) if cursor.exists() else {}
            while True:
                active = subprocess.run(['systemctl', '--user', 'is-active', '--quiet',
                    'layerevo-officeqa-onpolicy.service']).returncode == 0
                current = read(cursor) if cursor.exists() else {}
                if not active or current != initial:
                    break
                write(root / 'status.json', {'state': 'waiting_for_officeqa_epoch_boundary', 'time': time.time()})
                time.sleep(2)
            subprocess.run(['systemctl', '--user', 'stop', 'layerevo-officeqa-onpolicy.service'], check=True)
            stopped = True
        asyncio.run(evaluate(root, args.smoke, args.concurrency, args.shared_replicas))
    finally:
        if stopped:
            subprocess.run(['systemctl', '--user', 'start', 'layerevo-officeqa-onpolicy.service'], check=True)


if __name__ == '__main__':
    main()
