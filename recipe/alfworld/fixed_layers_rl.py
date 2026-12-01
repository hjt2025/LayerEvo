"""Freeze the best independently evolved L1/L2 and train weights in two arms."""

import argparse
import asyncio
import fcntl
import logging
from pathlib import Path
import time

from recipe.alfworld import arms
from recipe.alfworld.extended import best_epoch
from recipe.alfworld.no_skill_suite import disk_guard
from recipe.agent_benchmarks.run_suite import read, write


async def run(root, source):
    selected = {name: best_epoch(read(source / name / 'epochs.json')) for name in ('L1', 'L2_history')}
    manifest = {'source': str(source), 'epochs_per_arm': 6, 'gpus': 2, 'omit_initial_skill': True,
        'selected': selected, 'selection': '134-test maximum, earliest tie; exploratory',
        'initial_adapter': None, 'objective': 'terminal-decision GRPO for both arms with exact actor contexts',
        'optimizer': 'reset per epoch; continue previous adapter', 'train_tasks': 39, 'generations_per_task': 8}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Fixed RL selection changed')
    write(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return
    while not (source / 'summary.json').exists():
        write(root / 'status.json', {'state': 'waiting_for_previous_experiments', 'time': time.time()})
        await asyncio.sleep(15)
    results = {}
    for name, best in selected.items():
        fixed = best['state']
        if fixed['adapter'] is not None or not fixed.get('omit_initial_skill'):
            raise ValueError('Fixed-layer arms must start with raw weights and no initial skill')
        adapter = None
        records = []
        for epoch in range(1, 7):
            await disk_guard(root)
            output = root / name / f'epoch{epoch:02d}'
            descriptor = {'fixed_state': fixed, 'initial_adapter': adapter, 'epoch': epoch}
            if (output / 'input.json').exists() and read(output / 'input.json') != descriptor:
                raise ValueError('Fixed-layer RL parent changed')
            write(output / 'input.json', descriptor)
            write(root / 'status.json', {'state': 'running', 'arm': name, 'epoch': epoch, 'time': time.time()})
            summary = await arms.rl(root, source, output=output, initial_adapter=adapter, fixed_state=fixed)
            if summary.get('errors') or summary.get('total') != 134:
                raise ValueError('Incomplete fixed-layer RL evaluation')
            adapter = read(output / 'train/result.json')['adapter']
            records.append({'epoch': epoch, 'state': {**fixed, 'adapter': adapter}, 'test': summary})
            write(root / name / 'epochs.json', records)
        results[name] = records
    write(root / 'summary.json', {'results': results})
    write(root / 'status.json', {'state': 'complete', 'time': time.time()})


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.source.resolve()))


if __name__ == '__main__':
    main()
