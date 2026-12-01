"""v1.5: per-task online skill updates without validation or rollback."""

import argparse
import asyncio
from copy import deepcopy
import fcntl
import hashlib
import logging
from pathlib import Path
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from recipe.alfworld import arms, compact_l1
from recipe.alfworld.extended import preserved_layers
from recipe.alfworld.online_l1 import checked_record, phase_status
from recipe.agent_benchmarks.bounded_retry import POLICY, ModelAttemptsExhausted, skip_update
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend


def validate_train(summary):
    if (summary.get('errors') or summary.get('total') != 8 or summary.get('tasks') != 1
            or summary.get('samples_per_task') != 8):
        raise ValueError('Require eight clean training trajectories for the current task')


async def sequence(root, initial, epochs, module=compact_l1, phase_guard=None, reuse_source=None):
    tasks = load_benchmark_tasks('train')
    if len(tasks) != 39 or len({task.task_id for task in tasks}) != 39:
        raise ValueError('Online L1 requires exactly the released 39 training tasks')
    current = deepcopy(initial)
    records = []
    if phase_guard:
        await phase_guard()
    await DualBackend(root, tool_calling=True).ensure(current['adapter'])
    for epoch in range(1, epochs + 1):
        output = root / 'L1' / f'epoch{epoch:02d}'
        parent = deepcopy(current)
        checked_record(output / 'input.json', {'epoch': epoch, 'input_state': parent,
            'task_ids': [task.task_id for task in tasks], 'sampling': 'online per-task; no validation or rollback'})
        for index, task in enumerate(tasks, 1):
            step = output / f'task{index:02d}'
            descriptor = {'epoch': epoch, 'task_index': index, 'task_id': task.task_id,
                          'input_state': current, 'samples_per_task': 8}
            checked_record(step / 'input.json', descriptor)
            update = step / 'update.json'
            source_step = reuse_source / 'L1/epoch01' / step.name if epoch == 1 and reuse_source else None
            if not update.exists() and source_step is not None:
                saved = read(source_step / 'update.json')
                if any(saved.get(key) != value for key, value in descriptor.items()) or not saved.get('train_only'):
                    raise ValueError('Reused v1 update has a different parent or training provenance')
                roll = await arms.sample(source_step / 'train', 'train', current, 8, task_ids=[task.task_id])
                validate_train(roll)
                arms.validate_training_actions(source_step / 'train')
                preserved_layers('L1', current, saved['output_state'])
                checked_record(update, {**saved, 'reused_from': str((source_step / 'update.json').resolve())})
            if not update.exists():
                if phase_guard:
                    await phase_guard()
                phase_status(root, 'train_roll', epoch=epoch, task_index=index, task_id=task.task_id)
                roll = await arms.sample(step / 'train', 'train', current, 8, task_ids=[task.task_id])
                validate_train(roll)
                arms.validate_training_actions(step / 'train')
                phase_status(root, 'reflect_and_update', epoch=epoch, task_index=index, task_id=task.task_id)
                model = module.reflector(base_url='http://127.0.0.1:18092/v1', model=arms.API_MODEL,
                    api_key='EMPTY', temperature=arms.TEMPERATURE, max_tokens=arms.MAX_OUTPUT_TOKENS, timeout=1200)
                model.allow_no_op = False
                model.max_evolution_attempts = POLICY['max_attempts']
                metadata = {}
                try:
                    insights = await module.analyses(model, step / 'train', step / 'analyses', task_ids=[task.task_id])
                    if len(insights) != 1 or insights[0]['task_id'] != task.task_id:
                        raise ValueError('Per-task reflection must contain only the current training task')
                    if insights[0].get('_reflection_failure'):
                        raise ModelAttemptsExhausted(insights[0]['_reflection_failure'])
                    insights = [{**row, 'source_phase': str((step / 'train').resolve()),
                                 'training_epoch': epoch, 'task_index': index} for row in insights]
                    candidate = await module.evolve('L1', model, insights, step, current=current, experience_epoch=epoch)
                except ModelAttemptsExhausted as error:
                    candidate, metadata = skip_update(current, step, error)
                preserved_layers('L1', current, candidate)
                write(update, {**descriptor, 'output_state': candidate, 'train_only': True, **metadata})
            saved = read(update)
            if any(saved.get(key) != value for key, value in descriptor.items()) or not saved.get('train_only'):
                raise ValueError('Saved per-task update has a different parent or training provenance')
            preserved_layers('L1', current, saved['output_state'])
            current = saved['output_state']
        if phase_guard:
            await phase_guard()
        phase_status(root, 'test', epoch=epoch)
        test = await arms.sample(output / 'test', 'test', current, 1)
        if test.get('errors') or test.get('total') != 134 or test.get('tasks') != 134 or test.get('samples_per_task') != 1:
            raise ValueError('v1.5 requires one clean attempt on all 134 test tasks')
        updates = [read(p) for p in output.glob('task*/update.json')]
        record = {'epoch': epoch, 'state': deepcopy(current), 'test': test,
            'successful_updates': sum(not row.get('skipped', False) for row in updates),
            'skipped_updates': sum(row.get('skipped', False) for row in updates),
            'reused_updates': sum(bool(row.get('reused_from')) for row in updates)}
        checked_record(output / 'result.json', record)
        records.append(record)
        write(root / 'L1/epochs.json', records)
        write(root / 'selected.json', {'epoch': epoch, 'state': current,
            'selection': 'latest epoch; no validation, rollback or test-based selection'})
    summary = {'state': 'complete', 'version': 'v1.5', 'epochs': records,
        'selected_state': current, 'test': records[-1]['test'], 'selection': 'last epoch',
        'validation_tasks_used': 0, 'test_feedback_to_optimizer': False}
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'state': 'complete', 'version': 'v1.5', 'epochs': epochs, 'time': time.time()})
    return summary

async def run(root, reuse_source=None):
    from benchmarks.alfworld import task as task_module
    from layerevo.evolution import skill_memory, skill_reflection_compact
    from recipe.alfworld import memory_l1, online_l1, text_baseline
    from recipe.agent_benchmarks import bounded_retry, provider, run_suite
    from recipe.alfworld.no_skill_suite import disk_guard
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    sources = [compact_l1, memory_l1, online_l1, text_baseline, arms, task_module,
        skill_memory, skill_reflection_compact, bounded_retry, provider, run_suite]
    split_hash = hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest()
    if reuse_source:
        source_manifest = read(reuse_source / 'manifest.json')
        expected = {'version': 'v1', 'initial_state': initial, 'split_sha256': split_hash,
            'samples_per_task': 8, 'on_policy': True, 'initial_train_reuse': False}
        if any(source_manifest.get(k) != v for k, v in expected.items()):
            raise ValueError('Reuse requires compatible v1 initial state, split and online sampling')
    manifest = {'version': 'v1.5', 'parent_method': 'v1', 'epochs': 3, 'initial_state': initial,
        'train_tasks': 39, 'samples_per_task': 8, 'updates_per_epoch': 39,
        'sampling': 'one task at a time, eight trajectories, immediate reflection and skill update',
        'on_policy': True, 'validation_tasks_used': 0, 'validation_gate': False, 'rollback': False,
        'test_tasks': 134, 'test_evaluation': 'after every epoch, one attempt per task',
        'test_selection': False, 'test_feedback_to_optimizer': False, 'selection': 'last epoch',
        'reuse_source': str(reuse_source) if reuse_source else None,
        'reuse_scope': 'first epoch only, exact per-task input-state and actor-protocol checks',
        'reuse_provenance': 'original v1 updates retained with original evidence paths; no duplicated trajectories',
        'retry_policy': POLICY, 'temperature': arms.TEMPERATURE, 'thinking': False,
        'max_environment_calls': arms.MAX_ENV_STEPS, 'max_output_tokens': arms.MAX_OUTPUT_TOKENS,
        'episode_concurrency': arms.CONCURRENCY, 'initial_skill': None, 'api_enabled': False,
        'split_sha256': split_hash,
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in sources}}
    checked_record(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    return await sequence(root, initial, 3, phase_guard=lambda: disk_guard(root), reuse_source=reuse_source)


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-source', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.reuse_source.resolve() if args.reuse_source else None))


if __name__ == '__main__':
    main()
