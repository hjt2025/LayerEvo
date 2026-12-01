"""v1.1: collect a full epoch before reflecting and updating skills serially."""

import argparse
import asyncio
from copy import deepcopy
import fcntl
import hashlib
import logging
import os
from pathlib import Path
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from recipe.alfworld import arms, compact_l1
from recipe.alfworld.extended import preserved_layers
from recipe.alfworld.online_l1 import checked_record, gate_skill, phase_status, validation_score
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.bounded_retry import POLICY, ModelAttemptsExhausted, skip_update
from recipe.math_evolution.dual_backend import DualBackend


def validate_roll(summary):
    if (summary.get('errors') or summary.get('total') != 312 or summary.get('tasks') != 39
            or summary.get('samples_per_task') != 8 or summary.get('state') != 'complete'):
        raise ValueError('v1.1 requires all 39 x 8 training trajectories before any reflection or update')


async def sequence(root, initial, epochs=3, module=compact_l1, phase_guard=None):
    tasks = load_benchmark_tasks('train')
    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != 39 or len(set(task_ids)) != 39:
        raise ValueError('v1.1 requires exactly the released 39 training tasks')
    current = deepcopy(initial)
    records = []
    if phase_guard:
        await phase_guard()
    await DualBackend(root, tool_calling=True).ensure(current['adapter'])
    phase_status(root, 'initial_validation')
    reference = await arms.sample(root / 'initial_validation', 'val', current, 1)
    validation_score(reference)
    for epoch in range(1, epochs + 1):
        output = root / 'L1' / f'epoch{epoch:02d}'
        parent = deepcopy(current)
        checked_record(output / 'input.json', {'epoch': epoch, 'input_state': parent,
            'task_ids': task_ids, 'reference_validation': reference,
            'sampling': 'full epoch using the accepted skill at epoch start'})
        if phase_guard:
            await phase_guard()
        phase_status(root, 'train_roll', epoch=epoch)
        phase = output / 'train'
        roll = await arms.sample(phase, 'train', parent, 8)
        validate_roll(roll)
        arms.validate_training_actions(phase)
        model = module.reflector(base_url=os.environ.get('LAYEREVO_INFERENCE_BASE_URL',
            'http://127.0.0.1:18092/v1'), model=arms.API_MODEL,
            api_key='EMPTY', temperature=arms.TEMPERATURE,
            max_tokens=arms.MAX_OUTPUT_TOKENS, timeout=1200)
        model.allow_no_op = False
        model.max_evolution_attempts = POLICY['max_attempts']
        phase_status(root, 'reflection', epoch=epoch)
        checked_record(output / 'reflection_source.json', {'epoch': epoch,
            'source_phase': str(phase.resolve()), 'rollout_state': parent,
            'task_ids': task_ids, 'trajectories': 312})
        insights = await module.analyses(model, phase, output / 'analyses')
        by_task = {row['task_id']: row for row in insights}
        if len(insights) != 39 or set(by_task) != set(task_ids):
            raise ValueError('Reflect on each of the 39 sampled tasks exactly once')
        for index, task in enumerate(tasks, 1):
            step = output / f'task{index:02d}'
            descriptor = {'epoch': epoch, 'task_index': index, 'task_id': task.task_id,
                'input_state': current, 'rollout_state': parent,
                'source_phase': str(phase.resolve()), 'samples_per_task': 8}
            checked_record(step / 'input.json', descriptor)
            update = step / 'update.json'
            if not update.exists():
                if phase_guard:
                    await phase_guard()
                phase_status(root, 'reflect_and_update', epoch=epoch,
                    task_index=index, task_id=task.task_id)
                metadata = {}
                try:
                    if by_task[task.task_id].get('_reflection_failure'):
                        raise ModelAttemptsExhausted(by_task[task.task_id]['_reflection_failure'])
                    insight = {**by_task[task.task_id], 'source_phase': str(phase.resolve()),
                        'training_epoch': epoch, 'task_index': index}
                    candidate = await module.evolve('L1', model, [insight], step,
                        current=current, experience_epoch=epoch)
                except ModelAttemptsExhausted as error:
                    candidate, metadata = skip_update(current, step, error)
                preserved_layers('L1', current, candidate)
                write(update, {**descriptor, 'output_state': candidate, 'train_only': True, **metadata})
            saved = read(update)
            if any(saved.get(key) != value for key, value in descriptor.items()) or not saved.get('train_only'):
                raise ValueError('v1.1 cached update has a different skill parent or rollout provenance')
            preserved_layers('L1', current, saved['output_state'])
            current = saved['output_state']
        if phase_guard:
            await phase_guard()
        phase_status(root, 'validation', epoch=epoch)
        validation = await arms.sample(output / 'validation', 'val', current, 1)
        accepted, selected = gate_skill(parent, current, reference, validation)
        decision = {'epoch': epoch, 'accepted': accepted, 'reference_validation': reference,
            'candidate_validation': validation, 'candidate_state': current, 'output_state': selected,
            'criterion': 'accept equal or higher passed count on 18 validation tasks',
            'training_memory': 'retained even when skill and entries roll back'}
        checked_record(output / 'gate.json', decision)
        if accepted:
            reference = validation
        current = selected
        records.append(decision)
        write(root / 'L1/epochs.json', records)
        write(root / 'selected.json', {'epoch': epoch, 'state': current, 'validation': reference,
            'selection': 'validation gate; held-out test never used for selection'})
    if phase_guard:
        await phase_guard()
    phase_status(root, 'final_test', epochs=epochs)
    test = await arms.sample(root / 'final_test', 'test', current, 1)
    summary = {'state': 'complete', 'epochs': records, 'selected_state': current,
        'validation': reference, 'test': test}
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'state': 'complete', 'epochs': epochs, 'time': time.time()})
    return summary


async def run(root, wait_for=None):
    from benchmarks.alfworld import task as task_module
    from layerevo.evolution import skill_memory, skill_reflection_compact
    from recipe.alfworld import memory_l1, online_l1, text_baseline
    from recipe.agent_benchmarks import provider
    from recipe.agent_benchmarks import bounded_retry, run_suite
    from recipe.alfworld.no_skill_suite import disk_guard
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    sources = [compact_l1, memory_l1, online_l1, arms, text_baseline,
        task_module, skill_memory, skill_reflection_compact, provider, bounded_retry, run_suite]
    manifest = {'version': 'v1.1', 'parent_method': 'v1 compact reflection and accumulated experience memory',
        'epochs': 3, 'wait_for': str(wait_for) if wait_for else None, 'initial_state': initial,
        'train_tasks': 39, 'samples_per_task': 8, 'trajectories_per_epoch': 312,
        'rollout_policy': 'accepted skill at epoch start, fixed across all 312 trajectories',
        'rollout_refresh': 'every epoch, including epoch one; no historical baseline reuse',
        'reflection': 'after complete epoch roll, one independent reflection per training task',
        'skill_updates': '39 serial updates using the current accumulated skill and fixed epoch evidence',
        'updates_per_epoch': 39, 'on_policy_scope': 'epoch-start policy; no within-epoch reroll',
        'validation_tasks': 18, 'validation_gate': 'epoch end; reject lower, accept ties',
        'rejected_epoch': 'revert skills and entries; retain training memory',
        'test_tasks': 134, 'test_selection': False, 'test_evaluation': 'final selected skill only',
        'allowed_skill_actions': ['add', 'modify', 'delete'],
        'initial_train_reuse': False, 'temperature': arms.TEMPERATURE,
        'retry_policy': POLICY,
        'inference_base_url': os.environ.get('LAYEREVO_INFERENCE_BASE_URL', 'http://127.0.0.1:18092/v1'),
        'thinking': False, 'max_output_tokens': arms.MAX_OUTPUT_TOKENS,
        'max_environment_calls': arms.MAX_ENV_STEPS, 'episode_concurrency': arms.CONCURRENCY,
        'storage': 'reuse one epoch trajectory tree; retain complete episodes and results; bounded redundant captures and logs; 12 GiB phase guard',
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in sources}}
    checked_record(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    while wait_for is not None and (not (wait_for / 'summary.json').exists()
            or read(wait_for / 'summary.json').get('state') != 'complete'):
        write(root / 'status.json', {'state': 'waiting_for_predecessor', 'version': 'v1.1',
            'predecessor': str(wait_for), 'time': time.time()})
        await asyncio.sleep(15)
    return await sequence(root, initial, phase_guard=lambda: disk_guard(root))


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wait-for', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.wait_for.resolve() if args.wait_for else None))


if __name__ == '__main__':
    main()
