"""v1.4: epoch-wide sampling and serial skill updates without validation gates."""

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
from recipe.alfworld.epoch_roll_l1 import validate_roll
from recipe.alfworld.extended import preserved_layers
from recipe.alfworld.online_l1 import checked_record, phase_status
from recipe.agent_benchmarks.bounded_retry import POLICY, ModelAttemptsExhausted, skip_update
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend


async def sequence(root, initial, epochs=3, module=compact_l1, phase_guard=None, first_train_source=None):
    tasks = load_benchmark_tasks('train')
    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != 39 or len(set(task_ids)) != 39:
        raise ValueError('v1.4 requires the released 39 training tasks')
    current = deepcopy(initial)
    records = []
    if phase_guard:
        await phase_guard()
    await DualBackend(root, tool_calling=True).ensure(current['adapter'])
    for epoch in range(1, epochs + 1):
        output = root / 'L1' / f'epoch{epoch:02d}'
        parent = deepcopy(current)
        checked_record(output / 'input.json', {'epoch': epoch, 'input_state': parent,
            'task_ids': task_ids, 'sampling': 'one frozen epoch-start policy for all 312 trajectories'})
        if phase_guard:
            await phase_guard()
        phase = first_train_source if epoch == 1 and first_train_source else output / 'train'
        if phase != output / 'train':
            checked_record(output / 'train_source.json', {'source': str(phase.resolve()),
                'reason': 'same initial actor policy and protocol; paired first-epoch evidence'})
        phase_status(root, 'train_roll', epoch=epoch, source_phase=str(phase.resolve()))
        roll = await arms.sample(phase, 'train', parent, 8)
        validate_roll(roll)
        arms.validate_training_actions(phase)
        model = module.reflector(base_url=os.environ.get('LAYEREVO_INFERENCE_BASE_URL',
            'http://127.0.0.1:18092/v1'), model=arms.API_MODEL, api_key='EMPTY',
            temperature=arms.TEMPERATURE, max_tokens=arms.MAX_OUTPUT_TOKENS, timeout=1200)
        model.allow_no_op = False
        model.max_evolution_attempts = POLICY['max_attempts']
        phase_status(root, 'reflection', epoch=epoch)
        checked_record(output / 'reflection_source.json', {'epoch': epoch,
            'source_phase': str(phase.resolve()), 'rollout_state': parent, 'trajectories': 312})
        insights = await module.analyses(model, phase, output / 'analyses')
        by_task = {row['task_id']: row for row in insights}
        if len(insights) != 39 or set(by_task) != set(task_ids):
            raise ValueError('Reflect on all 39 sampled tasks exactly once')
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
                phase_status(root, 'reflect_and_update', epoch=epoch, task_index=index, task_id=task.task_id)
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
                raise ValueError('v1.4 saved update has a different skill parent or rollout source')
            preserved_layers('L1', current, saved['output_state'])
            current = saved['output_state']
        if phase_guard:
            await phase_guard()
        phase_status(root, 'test', epoch=epoch)
        test = await arms.sample(output / 'test', 'test', current, 1)
        if test.get('errors') or test.get('total') != 134 or test.get('tasks') != 134:
            raise ValueError('v1.4 requires all 134 test tasks without infrastructure errors')
        record = {'epoch': epoch, 'state': deepcopy(current), 'test': test,
            'successful_updates': sum(not read(p).get('skipped', False) for p in output.glob('task*/update.json')),
            'skipped_updates': sum(read(p).get('skipped', False) for p in output.glob('task*/update.json'))}
        checked_record(output / 'result.json', record)
        records.append(record)
        write(root / 'L1/epochs.json', records)
        write(root / 'selected.json', {'epoch': epoch, 'state': current,
            'selection': 'latest epoch; test scores do not gate, roll back or select skills'})
    summary = {'state': 'complete', 'version': 'v1.4', 'epochs': records,
        'selected_state': current, 'test': records[-1]['test'], 'selection': 'last epoch',
        'validation_tasks_used': 0, 'test_feedback_to_optimizer': False}
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'state': 'complete', 'version': 'v1.4', 'epochs': epochs, 'time': time.time()})
    return summary


async def run(root, first_train_source=None):
    from benchmarks.alfworld import task as task_module
    from layerevo.evolution import skill_memory, skill_reflection_compact
    from recipe.alfworld import epoch_roll_l1, memory_l1, online_l1, text_baseline
    from recipe.agent_benchmarks import bounded_retry, provider, run_suite
    from recipe.alfworld.no_skill_suite import disk_guard
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    sources = [compact_l1, epoch_roll_l1, memory_l1, online_l1, text_baseline, arms,
        task_module, skill_memory, skill_reflection_compact, bounded_retry, provider, run_suite]
    manifest = {'version': 'v1.4', 'parent_method': 'v1.1', 'epochs': 3, 'initial_state': initial,
        'train_tasks': 39, 'samples_per_task': 8, 'trajectories_per_epoch': 312,
        'sampling': 'full epoch roll, then per-task reflection and 39 serial skill updates',
        'first_train_source': str(first_train_source) if first_train_source else None,
        'first_train_reuse': 'exact initial policy and protocol checked by sampler',
        'rollout_refresh': 'fresh epoch-start-policy trajectories every subsequent epoch',
        'validation_tasks_used': 0, 'validation_gate': False, 'rollback': False,
        'test_tasks': 134, 'test_evaluation': 'after every epoch, one attempt per task',
        'test_feedback_to_optimizer': False, 'test_selection': False, 'selection': 'last epoch',
        'retry_policy': POLICY, 'temperature': arms.TEMPERATURE, 'thinking': False,
        'max_environment_calls': arms.MAX_ENV_STEPS, 'max_output_tokens': arms.MAX_OUTPUT_TOKENS,
        'episode_concurrency': arms.CONCURRENCY, 'initial_skill': None, 'api_enabled': False,
        'inference_base_url': os.environ.get('LAYEREVO_INFERENCE_BASE_URL', 'http://127.0.0.1:18092/v1'),
        'storage': 'reference shared first-epoch trajectories, retain full episodes and key outcomes; bounded duplicate captures and logs',
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in sources}}
    checked_record(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    return await sequence(root, initial, phase_guard=lambda: disk_guard(root), first_train_source=first_train_source)


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--initial-train-source', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.initial_train_source.resolve() if args.initial_train_source else None))


if __name__ == '__main__':
    main()
