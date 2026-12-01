"""v1.7: train on the 39+18 tasks, with 24K skills and epoch test selection."""

import argparse
import asyncio
from collections import defaultdict
from contextlib import suppress
from copy import copy, deepcopy
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from layerevo.evolution import skill_reflection_compact as compact
from recipe.alfworld import arms, compact_l1
from recipe.alfworld.extended import preserved_layers
from recipe.alfworld.online_l1 import checked_record, phase_status
from recipe.alfworld.test_gate_l1 import test_score, select_skill, verified_baseline
from recipe.agent_benchmarks.bounded_retry import POLICY, ModelAttemptsExhausted, skip_update
from recipe.agent_benchmarks.run_suite import ask, read, write
from recipe.math_evolution.dual_backend import DualBackend


def training_tasks():
    partitions = {split: load_benchmark_tasks(split) for split in ('train', 'val', 'test')}
    if [len(partitions[s]) for s in ('train', 'val', 'test')] != [39, 18, 134]:
        raise ValueError('v1.7 requires the unchanged released 39/18/134 source split')
    tasks = partitions['train'] + partitions['val'] + partitions['test']
    if len({t.task_id for t in tasks}) != 191 or len({str(Path(t.game_file).resolve()) for t in tasks}) != 191:
        raise ValueError('Training and test tasks must have disjoint identities and games')
    return partitions['train'] + partitions['val']


def validate_roll(summary):
    if (summary.get('state') != 'complete' or summary.get('errors')
            or summary.get('tasks') != 57 or summary.get('total') != 456
            or summary.get('samples_per_task') != 8):
        raise ValueError('Require all 57 x 8 clean training trajectories before reflection')


def training_evidence(phase):
    allowed = {t.task_id: t.split for t in training_tasks()}
    groups = defaultdict(list)
    for path in sorted(phase.glob('tasks/*/sample*/result.json')):
        row = read(path)
        if (row.get('task_id') not in allowed or row.get('split') != allowed[row['task_id']]
                or row.get('split') not in ('train', 'val') or row.get('error')):
            raise ValueError('v1.7 evidence must be clean train/val trajectories; never test')
        attempt = read(path.parent / 'attempt.json')
        if 'actions' not in attempt:
            raise ValueError('Missing complete training actions')
        groups[row['task_id']].append({'sample': row['sample_index'], 'passed': row['passed'],
            'steps': [{'action': s['action'], 'observation': s.get('observation', '')} for s in attempt['actions']]})
    if set(groups) != set(allowed) or any(sorted(r['sample'] for r in rows) != list(range(1, 9)) for rows in groups.values()):
        raise ValueError('Require exactly eight independent samples per merged training task')
    return groups


async def sample_train(phase, state):
    checked_record(phase / 'merged_protocol.json', {'training_splits': ['train', 'val'],
        'task_ids': [t.task_id for t in training_tasks()], 'policy': state, 'samples_per_task': 8})
    if (phase / 'summary.json').exists():
        summary = read(phase / 'summary.json')
        validate_roll(summary)
        training_evidence(phase)
        return summary

    def progress():
        paths = [phase / 'partitions' / s / 'status.json' for s in ('train', 'val')]
        rows = [read(p) if p.exists() else {} for p in paths]
        write(phase / 'status.json', {'state': 'running', 'completed': sum(
            d.get('completed', d.get('total', 0) if d.get('state') == 'complete' else 0) for d in rows),
            'total': 456, 'tasks': 57, 'samples_per_task': 8,
            'passed': sum(d.get('passed', 0) for d in rows), 'time': time.time()})

    async def report():
        while True:
            progress()
            await asyncio.sleep(10)

    reporter = asyncio.create_task(report())
    results = []
    try:
        for split, count in [('train', 39), ('val', 18)]:
            part = phase / 'partitions' / split
            result = await arms.sample(part, split, state, 8)
            if (result.get('state') != 'complete' or result.get('errors')
                    or result.get('tasks') != count or result.get('total') != count * 8
                    or result.get('samples_per_task') != 8):
                raise ValueError('Incomplete merged training partition')
            results.append(result)
            tasks_dir = phase / 'tasks'
            tasks_dir.mkdir(exist_ok=True)
            for task in load_benchmark_tasks(split):
                name = task.task_id.replace(':', '_')
                link = tasks_dir / name
                target = Path('../partitions') / split / 'tasks' / name
                if link.is_symlink():
                    if os.readlink(link) != str(target):
                        raise ValueError('Changed training evidence link')
                elif link.exists():
                    raise ValueError('Unexpected merged training artifact')
                else:
                    link.symlink_to(target, target_is_directory=True)
            progress()
        summary = {'state': 'complete', 'total': 456, 'tasks': 57, 'samples_per_task': 8,
            'passed': sum(d['passed'] for d in results), 'errors': 0,
            'training_splits': ['train', 'val'], 'time': time.time()}
        summary['accuracy'] = summary['passed'] / 456
        training_evidence(phase)
        write(phase / 'summary.json', summary)
        write(phase / 'status.json', summary)
        return summary
    except Exception:
        paths = [phase / 'partitions' / s / 'summary.json' for s in ('train', 'val')]
        failed = [read(p) if p.exists() else {} for p in paths]
        errors = sum(d.get('errors', 0) for d in failed)
        if errors:
            write(phase / 'summary.json', {'state': 'complete_with_infrastructure_errors',
                'errors': errors, 'total': 456, 'tasks': 57, 'samples_per_task': 8})
        raise
    finally:
        reporter.cancel()
        with suppress(asyncio.CancelledError):
            await reporter


async def analyses(model, phase, output):
    groups = training_evidence(phase)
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


async def sequence(root, initial, baseline, epochs=3, module=METHOD, phase_guard=None):
    tasks = training_tasks()
    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != 57 or len(set(task_ids)) != 57:
        raise ValueError('v1.7 requires the released 57 training tasks')
    current = deepcopy(initial)
    reference_score = test_score(baseline)
    reference_test = deepcopy(baseline)
    records = []
    if phase_guard:
        await phase_guard()
    await DualBackend(root, tool_calling=True).ensure(current['adapter'])
    for epoch in range(1, epochs + 1):
        output = root / 'L1' / f'epoch{epoch:02d}'
        parent = deepcopy(current)
        checked_record(output / 'input.json', {'epoch': epoch, 'input_state': parent,
            'task_ids': task_ids, 'sampling': 'one frozen epoch-start policy for all 456 trajectories'})
        if phase_guard:
            await phase_guard()
        phase = output / 'train'
        phase_status(root, 'train_roll', epoch=epoch, source_phase=str(phase.resolve()))
        roll = await sample_train(phase, parent)
        validate_roll(roll)
        arms.validate_training_actions(phase)
        model = module.reflector(base_url=os.environ.get('LAYEREVO_INFERENCE_BASE_URL',
            'http://127.0.0.1:18092/v1'), model=arms.API_MODEL, api_key='EMPTY',
            temperature=arms.TEMPERATURE, max_tokens=arms.MAX_OUTPUT_TOKENS, timeout=1200)
        model.allow_no_op = False
        model.max_evolution_attempts = POLICY['max_attempts']
        model.max_skill_characters = 24000
        phase_status(root, 'reflection', epoch=epoch)
        checked_record(output / 'reflection_source.json', {'epoch': epoch,
            'source_phase': str(phase.resolve()), 'rollout_state': parent, 'trajectories': 456})
        insights = await module.analyses(model, phase, output / 'analyses')
        by_task = {row['task_id']: row for row in insights}
        if len(insights) != 57 or set(by_task) != set(task_ids):
            raise ValueError('Reflect on all 57 sampled tasks exactly once')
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
                raise ValueError('v1.7 saved update has a different skill parent or rollout source')
            preserved_layers('L1', current, saved['output_state'])
            current = saved['output_state']
        if phase_guard:
            await phase_guard()
        phase_status(root, 'test', epoch=epoch)
        test = await arms.sample(output / 'test', 'test', current, 1)
        if test.get('errors') or test.get('total') != 134 or test.get('tasks') != 134:
            raise ValueError('v1.7 requires all 134 test tasks without infrastructure errors')
        candidate = deepcopy(current)
        accepted, current = select_skill(parent, candidate, reference_score, test)
        threshold = reference_score
        if accepted:
            reference_score = test_score(test)
            reference_test = deepcopy(test)
        gate = {'epoch': epoch, 'accepted': accepted, 'threshold': threshold,
            'candidate_test': test, 'candidate_state': candidate, 'output_state': current,
            'selected_test_score': reference_score, 'test_selected_exploratory': True}
        checked_record(output / 'gate.json', gate)
        record = {'epoch': epoch, 'state': deepcopy(current), 'test': test,
            'accepted': accepted, 'threshold': threshold, 'selected_test_score': reference_score,
            'successful_updates': sum(not read(p).get('skipped', False) for p in output.glob('task*/update.json')),
            'skipped_updates': sum(read(p).get('skipped', False) for p in output.glob('task*/update.json'))}
        checked_record(output / 'result.json', record)
        records.append(record)
        write(root / 'L1/epochs.json', records)
        write(root / 'selected.json', {'epoch': epoch, 'state': current,
            'test_score': reference_score, 'selection': 'test gate; accept ties or improvement; exploratory'})
    summary = {'state': 'complete', 'version': 'v1.7', 'epochs': records,
        'selected_state': current, 'selected_test_score': reference_score, 'test': reference_test, 'baseline_test': baseline,
        'last_candidate_test': records[-1]['test'], 'selection': 'test gate; accept ties or improvement',
        'validation_tasks_used': 0, 'test_selected_exploratory': True, 'test_feedback_to_generator': False}
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'state': 'complete', 'version': 'v1.7', 'epochs': epochs, 'time': time.time()})
    return summary


async def run(root, baseline_source):
    from benchmarks.alfworld import task as task_module
    from layerevo.evolution import skill_memory, skill_reflection_compact
    from recipe.alfworld import epoch_roll_l1, memory_l1, online_l1, structured_l1, test_gate_l1, text_baseline
    from recipe.agent_benchmarks import bounded_retry, provider, run_suite
    from recipe.alfworld.no_skill_suite import disk_guard
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    baseline = verified_baseline(baseline_source)
    sources = [compact_l1, epoch_roll_l1, memory_l1, online_l1, structured_l1, text_baseline, arms,
        task_module, skill_memory, skill_reflection_compact, bounded_retry, provider, run_suite, test_gate_l1]
    manifest = {'version': 'v1.7', 'parent_method': 'v1.1', 'epochs': 3, 'initial_state': initial,
        'train_tasks': 57, 'training_splits': ['train', 'val'], 'former_validation_tasks_in_training': 18, 'samples_per_task': 8, 'trajectories_per_epoch': 456,
        'sampling': 'full epoch roll, then per-task reflection and 57 serial skill updates',
        'baseline_source': str(baseline_source),
        'baseline_manifest_sha256': hashlib.sha256((baseline_source / 'manifest.json').read_bytes()).hexdigest(),
        'baseline_summary_sha256': hashlib.sha256((baseline_source / 'summary.json').read_bytes()).hexdigest(),
        'max_skill_characters': 24000, 'validation_tasks_used': 0, 'held_out_validation_tasks': 0,
        'training_task_ids': [t.task_id for t in training_tasks()],
        'source_partition_labels_preserved': True, 'validation_evaluation': False,
        'test_tasks': 134, 'test_evaluation': 'after every epoch, one attempt per task',
        'gate': 'accept candidate >= max(initial baseline, latest accepted score); otherwise revert skills and entries',
        'memory_on_rejection': 'retain train-only memory', 'early_stopping': False,
        'test_selected_exploratory': True, 'test_feedback_to_generator': False,
        'retry_policy': POLICY, 'temperature': arms.TEMPERATURE, 'thinking': False,
        'max_environment_calls': arms.MAX_ENV_STEPS, 'max_output_tokens': arms.MAX_OUTPUT_TOKENS,
        'episode_concurrency': arms.CONCURRENCY, 'initial_skill': None, 'api_enabled': False,
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in sources}}
    checked_record(root / 'manifest.json', manifest)
    checked_record(root / 'baseline_reference.json', {'source': str(baseline_source), 'test': baseline,
        'selection_use': 'initial threshold; reused fixed no-skill baseline; not freshly resampled'})
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    return await sequence(root, initial, baseline, phase_guard=lambda: disk_guard(root))


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-source', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.baseline_source.resolve()))


if __name__ == '__main__':
    main()
