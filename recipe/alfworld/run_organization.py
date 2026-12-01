"""Independent multi-direction L2 epochs after the existing experiment queue."""

import argparse
import asyncio
import fcntl
import hashlib
import logging
from pathlib import Path
import time

from recipe.alfworld import arms
from recipe.alfworld.organization_evolution import evolve
from recipe.alfworld.extended import best_epoch, preserved_layers
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend
from layerevo.evolution.organization import CAPABILITIES, MAX_MANAGEMENT_CALLS, MAX_MANAGEMENT_OUTPUT_TOKENS


async def run(root, queue, priority, baseline, epochs):
    manifest = {'experiment': 'independent multi-direction L2', 'organization_version': 1,
        'epochs': epochs, 'on_policy': True, 'train_tasks': 39, 'samples_per_task': 8,
        'test_tasks': 134, 'baseline': str(baseline), 'wait_for_queue': str(queue),
        'priority_baseline': str(priority), 'model': arms.MODEL, 'initial_adapter': None,
        'initial_skill': 'unchanged SkillOpt initial skill; same as protocol7 reference',
        'prompt_sha256': hashlib.sha256(arms.system_prompt().encode()).hexdigest(),
        'capabilities': CAPABILITIES, 'management_calls_per_episode': MAX_MANAGEMENT_CALLS,
        'management_output_tokens_per_call': MAX_MANAGEMENT_OUTPUT_TOKENS,
        'max_environment_calls': 50, 'actor_output_tokens': 4096,
        'gpus': 2, 'concurrency': 16, 'temperature': 1., 'thinking': False,
        'no_test_feedback_to_optimizer': True, 'early_stopping': False,
        'selection': 'test maximum, exploratory only',
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest()}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Organization experiment protocol changed; use a new directory')
    write(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return
    while (not (priority / 'summary.json').exists() or not (queue / 'status.json').exists()
           or read(queue / 'status.json').get('state') != 'complete'):
        write(root / 'status.json', {'state': 'waiting_for_previous_experiments', 'time': time.time()})
        await asyncio.sleep(15)
    if read(priority / 'summary.json')['errors']:
        raise RuntimeError('Inspect the priority baseline infrastructure errors first')
    reference = read(baseline / 'baseline_test/manifest.json')
    for key in ('prompt_sha256', 'split_sha256'):
        if manifest[key] != reference[key]:
            raise ValueError('Broad L2 changed a baseline input: ' + key)
    current = {**arms.RAW, 'workflow': {'organization_version': 1, 'organization': {}}}
    records = []
    for epoch in range(1, epochs + 1):
        output = root / f'epoch{epoch:02d}'
        descriptor = {'epoch': epoch, 'input_state': current, 'manifest': manifest}
        if (output / 'input.json').exists() and read(output / 'input.json') != descriptor:
            raise ValueError('Organization epoch parent changed')
        write(output / 'input.json', descriptor)
        await DualBackend(root, tool_calling=True).ensure(None)
        def status(stage):
            write(root / 'status.json', {'state': 'running', 'epoch': epoch, 'stage': stage, 'time': time.time()})
        status('train_roll')
        await arms.sample(output / 'train', 'train', current, arms.SAMPLES_PER_TASK)
        arms.validate_training_actions(output / 'train')
        if not (output / 'update.json').exists():
            status('plan_and_update_directions')
            reflector = arms.ModelSelfReflector(base_url='http://127.0.0.1:18092/v1', model=arms.API_MODEL,
                api_key='EMPTY', temperature=1., max_tokens=4096, timeout=1200)
            insights = await arms.analyses(reflector, output / 'train', output / 'analyses')
            history = [read(root / f'epoch{previous:02d}/organization_update.json')['plan']
                       for previous in range(1, epoch)]
            candidate = await evolve(reflector, insights, current, output, history=history)
            preserved_layers('L2', current, candidate)
            write(output / 'update.json', {'input_state': current, 'output_state': candidate,
                                           'epoch': epoch, 'train_only': True})
        update = read(output / 'update.json')
        if update['input_state'] != current:
            raise ValueError('Saved organization update has a different parent')
        candidate = update['output_state']
        preserved_layers('L2', current, candidate)
        status('test')
        summary = await arms.sample(output / 'test', 'test', candidate, 1)
        records.append({'epoch': epoch, 'source': str(output), 'state': candidate, 'test': summary})
        write(root / 'epochs.json', records)
        write(root / 'best.json', {**best_epoch(records), 'test_selected_exploratory': True})
        current = candidate
    write(root / 'summary.json', {'epochs': records, 'baseline': read(baseline / 'baseline_test/summary.json')})
    write(root / 'status.json', {'state': 'complete', 'epochs': epochs, 'time': time.time()})


def main():
    logging.getLogger().setLevel(logging.WARNING)
    for logger in ('LiteLLM', 'httpx', 'httpcore'):
        logging.getLogger(logger).setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    for arg in ['output', 'queue', 'priority', 'baseline']:
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=6)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.queue.resolve(), args.priority.resolve(), args.baseline.resolve(), args.epochs))


if __name__ == '__main__':
    main()
