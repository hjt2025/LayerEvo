"""Append independent online RL epochs without changing completed experiments."""

import argparse
import asyncio
import fcntl
import hashlib
import logging
from pathlib import Path
import time

from recipe.alfworld import arms
from recipe.alfworld.extended import best_epoch
from recipe.agent_benchmarks.run_suite import read, write


async def run(root, source, baseline, first=4, last=6):
    parent = source / 'L3_RL' / f'epoch{first - 1:02d}'
    adapter = read(parent / 'train/result.json')['adapter']
    if not adapter:
        raise ValueError('RL continuation requires the previous epoch adapter')
    manifest = {'experiment': 'continue independent RL', 'first_epoch': first, 'last_epoch': last,
        'source': str(source), 'initial_adapter': adapter, 'baseline': str(baseline),
        'prompt_sha256': hashlib.sha256(arms.system_prompt().encode()).hexdigest(),
        'observation_template_sha256': hashlib.sha256(arms.OBSERVATION_TEMPLATE.encode()).hexdigest(),
        'train_tasks': 39, 'generations_per_task': 8, 'updates_per_epoch': 39,
        'test_tasks': 134, 'gpus': 2, 'temperature': 1., 'thinking': False,
        'max_environment_calls': 50, 'max_action_tokens': 4096,
        'continuation': 'previous adapter; optimizer and learning-rate schedule restart each epoch',
        'fresh_online_rollouts': True, 'early_stopping': False}
    source_manifest = read(source / 'manifest.json')
    for key in ('prompt_sha256', 'observation_template_sha256'):
        if source_manifest[key] != manifest[key]:
            raise ValueError('RL continuation changed the original protocol: ' + key)
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('RL continuation lineage changed')
    write(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return
    while not (source / 'status.json').exists() or read(source / 'status.json').get('state') != 'complete':
        write(root / 'status.json', {'state': 'waiting_for_existing_queue', 'time': time.time()})
        await asyncio.sleep(15)
    records = list(read(source / 'L3_RL/epochs.json'))
    if [row['epoch'] for row in records] != list(range(1, first)):
        raise ValueError('Expected all completed parent epochs before continuation')
    for epoch in range(first, last + 1):
        output = root / f'epoch{epoch:02d}'
        descriptor = {'epoch': epoch, 'initial_adapter': adapter, 'fresh_online_rollouts': True}
        if (output / 'input.json').exists() and read(output / 'input.json') != descriptor:
            raise ValueError('RL epoch parent adapter changed')
        write(output / 'input.json', descriptor)
        write(root / 'status.json', {'state': 'running', 'epoch': epoch, 'stage': 'train_and_test', 'time': time.time()})
        summary = await arms.rl(root, baseline, output=output, initial_adapter=adapter)
        if summary.get('errors') or summary.get('total') != 134:
            raise ValueError('RL test must contain all 134 tasks without infrastructure errors')
        adapter = read(output / 'train/result.json')['adapter']
        if not adapter:
            raise ValueError('Continued RL did not export an adapter')
        records.append({'epoch': epoch, 'source': str(output), 'state': {**arms.RAW, 'adapter': adapter}, 'test': summary})
        write(root / 'epochs.json', records)
        write(root / 'best.json', {**best_epoch(records), 'test_selected_exploratory': True})
    write(root / 'summary.json', {'state': 'complete', 'completed_epochs': last,
                                 'epochs': records, 'additional_epochs': last - first + 1})
    write(root / 'status.json', {'state': 'complete', 'completed_epochs': last, 'time': time.time()})


def main():
    logging.getLogger().setLevel(logging.WARNING)
    for logger in ('LiteLLM', 'httpx', 'httpcore'):
        logging.getLogger(logger).setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    for name in ['output', 'source', 'baseline']:
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.source.resolve(), args.baseline.resolve()))


if __name__ == '__main__':
    main()
