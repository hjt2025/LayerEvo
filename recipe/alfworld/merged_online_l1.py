"""v1.8: online train+val skill updates, 2400 characters, no rollback."""

import argparse
import asyncio
from collections import defaultdict
from copy import copy, deepcopy
import fcntl
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from recipe.alfworld import arms, compact_l1
from recipe.alfworld.extended import preserved_layers
from recipe.alfworld.merged_test_gate_l1 import training_tasks
from layerevo.evolution import skill_reflection_compact as compact
from recipe.alfworld.online_l1 import checked_record, phase_status
from recipe.agent_benchmarks.bounded_retry import POLICY, ModelAttemptsExhausted, skip_update
from recipe.agent_benchmarks.run_suite import ask, read, write
from recipe.math_evolution.dual_backend import DualBackend


def validate_train(summary):
    if (summary.get('errors') or summary.get('total') != 8 or summary.get('tasks') != 1
            or summary.get('samples_per_task') != 8):
        raise ValueError('Require eight clean training trajectories for the current task')


def training_evidence(phase, task_ids):
    allowed = {task.task_id: task.split for task in training_tasks()}
    if len(task_ids) != 1 or task_ids[0] not in allowed:
        raise ValueError('Online reflection requires one merged train/val task, never test')
    task_id = task_ids[0]
    groups = defaultdict(list)
    for path in sorted(phase.glob('tasks/*/sample*/result.json')):
        row = read(path)
        if (row.get('task_id') != task_id or row.get('split') != allowed[task_id]
                or row.get('split') not in ('train', 'val') or row.get('error')):
            raise ValueError('Reflection contains unexpected task, test evidence or infrastructure errors')
        attempt = read(path.parent / 'attempt.json')
        groups[task_id].append({'sample': row['sample_index'], 'passed': row['passed'],
            'steps': [{'action': s['action'], 'observation': s.get('observation', '')} for s in attempt['actions']]})
    if set(groups) != {task_id} or sorted(row['sample'] for row in groups[task_id]) != list(range(1, 9)):
        raise ValueError('Require exactly eight complete trajectories before each online update')
    return groups


async def analyses(model, phase, output, task_ids):
    groups = training_evidence(phase, task_ids)
    semaphore = asyncio.Semaphore(8)

    async def one(task_id, records):
        name = task_id.replace(':', '_')
        initial = read(phase / 'tasks' / name / 'sample01/initial_observation.json')['observation']
        limit = 360
        while True:
            evidence = [{**row, 'steps': [{'step': i, 'action': s['action'][:limit],
                'observation': s['observation'][:limit]} for i, s in enumerate(row['steps'], 1)]} for row in records]
            prompt = compact.PROMPT + '\nPublic task context and attempts:\n' + json.dumps({
                'initial_observation': initial, 'attempts': evidence})
            if len(arms.tokenizer().encode(prompt)) <= 23500:
                break
            limit //= 2
            if limit < 24:
                raise ValueError('Compact reflection input exceeds the context budget')
        async with semaphore:
            constrained = copy(model)
            constrained.response_format = compact.reflection_format(records)
            value = await ask(constrained, prompt, output / f'{name}.json', lambda v: compact.validate(v, records))
        return {'task_id': task_id, **value}

    async def guarded(task_id, records):
        try:
            return await one(task_id, records)
        except ModelAttemptsExhausted as error:
            return {'task_id': task_id, '_reflection_failure': error.details}

    return await asyncio.gather(*(guarded(task, rows) for task, rows in groups.items()))


METHOD = SimpleNamespace(reflector=compact_l1.reflector, analyses=analyses, evolve=compact_l1.evolve)


async def sequence(root, initial, epochs, module=METHOD, phase_guard=None):
    tasks = training_tasks()
    if len(tasks) != 57 or len({task.task_id for task in tasks}) != 57:
        raise ValueError('Online L1 requires exactly the released 57 training tasks')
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
            if not update.exists():
                if phase_guard:
                    await phase_guard()
                phase_status(root, 'train_roll', epoch=epoch, task_index=index, task_id=task.task_id)
                roll = await arms.sample(step / 'train', task.split, current, 8, task_ids=[task.task_id])
                validate_train(roll)
                arms.validate_training_actions(step / 'train')
                phase_status(root, 'reflect_and_update', epoch=epoch, task_index=index, task_id=task.task_id)
                model = module.reflector(base_url='http://127.0.0.1:18092/v1', model=arms.API_MODEL,
                    api_key='EMPTY', temperature=arms.TEMPERATURE, max_tokens=arms.MAX_OUTPUT_TOKENS, timeout=1200)
                model.allow_no_op = False
                model.max_evolution_attempts = POLICY['max_attempts']
                model.max_skill_characters = 2400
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
            raise ValueError('v1.8 requires one clean attempt on all 134 test tasks')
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
    summary = {'state': 'complete', 'version': 'v1.8', 'epochs': records,
        'selected_state': current, 'test': records[-1]['test'], 'selection': 'last epoch',
        'validation_tasks_used': 0, 'test_feedback_to_optimizer': False}
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'state': 'complete', 'version': 'v1.8', 'epochs': epochs, 'time': time.time()})
    return summary

async def run(root):
    from benchmarks.alfworld import task as task_module
    from layerevo.evolution import skill_memory, skill_reflection_compact
    from recipe.alfworld import memory_l1, merged_test_gate_l1, online_l1, text_baseline
    from recipe.agent_benchmarks import bounded_retry, provider, run_suite
    from recipe.alfworld.no_skill_suite import disk_guard
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    sources = [compact_l1, memory_l1, merged_test_gate_l1, online_l1, text_baseline, arms, task_module,
        skill_memory, skill_reflection_compact, bounded_retry, provider, run_suite]
    split_hash = hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest()
    manifest = {'version': 'v1.8', 'parent_method': 'v1.5', 'epochs': 3, 'initial_state': initial,
        'train_tasks': 57, 'samples_per_task': 8, 'updates_per_epoch': 57,
        'sampling': 'one task at a time, eight trajectories, immediate reflection and skill update',
        'on_policy': True, 'validation_tasks_used': 0, 'validation_gate': False, 'rollback': False,
        'test_tasks': 134, 'test_evaluation': 'after every epoch, one attempt per task',
        'test_selection': False, 'test_feedback_to_optimizer': False, 'selection': 'last epoch',
        'training_splits': ['train', 'val'], 'former_validation_tasks_in_training': 18,
        'trajectories_per_epoch': 456, 'max_skill_characters': 2400, 'held_out_validation_tasks': 0,
        'training_task_ids': [task.task_id for task in training_tasks()], 'initial_train_reuse': False,
        'retry_policy': POLICY, 'temperature': arms.TEMPERATURE, 'thinking': False,
        'max_environment_calls': arms.MAX_ENV_STEPS, 'max_output_tokens': arms.MAX_OUTPUT_TOKENS,
        'episode_concurrency': arms.CONCURRENCY, 'initial_skill': None, 'api_enabled': False,
        'split_sha256': split_hash,
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in sources}}
    checked_record(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    return await sequence(root, initial, 3, phase_guard=lambda: disk_guard(root))


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root))


if __name__ == '__main__':
    main()
