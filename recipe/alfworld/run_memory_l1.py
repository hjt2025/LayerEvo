"""Three L1 epochs with procedure reflection and accumulated skill memory."""

import argparse
import asyncio
import fcntl
import hashlib
import logging
from pathlib import Path
import time

from layerevo.evolution import skill_memory
from recipe.alfworld import arms, memory_l1
from recipe.alfworld.protocol import L1_EPOCHS
from recipe.alfworld.extended import sequence
from recipe.alfworld.no_skill_suite import disk_guard
from recipe.agent_benchmarks.run_suite import read, write


async def handoff(root, previous):
    source = previous / 'L1/epoch01/train'
    if (root / 'handoff.json').exists():
        return source
    while True:
        if (source / 'summary.json').exists():
            if read(source / 'summary.json').get('errors'):
                raise RuntimeError('Inspect previous sampling errors before reusing the collection')
            write(root / 'handoff.json', {'reused_initial_train': str(source), 'time': time.time()})
            return source
        write(root / 'status.json', {'state': 'waiting_for_current_train_collection', 'source': str(source), 'time': time.time()})
        await asyncio.sleep(5)


async def run_legacy(root, previous, wait_for=None):
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    manifest = {'experiment': 'procedure reflection and hierarchical experience memory', 'epochs': L1_EPOCHS,
        'initial_state': initial, 'train_tasks': 39, 'samples_per_task': 8, 'test_tasks': 134,
        'gpus': 2, 'on_policy': True, 'early_stopping': False, 'baseline_reference': 34,
        'previous_experiment': str(previous), 'initial_train_reuse': 'same initial model, prompt and policy',
        'memory_optimizer_sha256': hashlib.sha256(Path(memory_l1.__file__).read_bytes()).hexdigest(),
        'generic_prompts_sha256': hashlib.sha256(Path(skill_memory.__file__).read_bytes()).hexdigest()}
    if wait_for is not None:
        manifest['wait_for'] = str(wait_for)
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Memory L1 protocol changed')
    write(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return
    if wait_for is not None:
        while not (wait_for / 'summary.json').exists() or read(wait_for / 'summary.json').get('state') != 'complete':
            write(root / 'status.json', {'state': 'waiting_for_v0', 'predecessor': str(wait_for), 'time': time.time()})
            await asyncio.sleep(15)
    source = await handoff(root, previous)
    results = await sequence(root, 'L1', 'L1', initial, L1_EPOCHS, analyses_fn=memory_l1.analyses,
        evolve_fn=memory_l1.evolve, phase_guard=lambda: disk_guard(root), first_train_source=source, reflector_fn=memory_l1.reflector)
    write(root / 'summary.json', {'state': 'complete', 'epochs': results})
    write(root / 'status.json', {'state': 'complete', 'epochs': L1_EPOCHS, 'time': time.time()})


async def run(root, previous=None, wait_for=None):
    from recipe.alfworld.online_l1 import run as run_online
    return await run_online(root, 'v1', wait_for=wait_for, epochs=L1_EPOCHS)


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--wait-for', type=Path)
    parser.add_argument('--legacy-epoch-batch', action='store_true')
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.legacy_epoch_batch and args.previous is None:
        parser.error('--previous is required for legacy epoch-batch runs')
    entry = run_legacy if args.legacy_epoch_batch else run
    asyncio.run(entry(root, args.previous.resolve() if args.previous else None,
                      args.wait_for.resolve() if args.wait_for else None))


if __name__ == '__main__':
    main()
