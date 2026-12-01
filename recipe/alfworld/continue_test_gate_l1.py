"""Continue v1.7's retained state and training memory through epochs 4..6."""

import argparse
import asyncio
from copy import deepcopy
import fcntl
import hashlib
import logging
import os
from pathlib import Path
import time

from recipe.alfworld import arms, merged_test_gate_l1
from recipe.alfworld.merged_test_gate_l1 import training_tasks, sample_train, validate_roll, METHOD
from recipe.alfworld.test_gate_l1 import test_score, select_skill
from recipe.alfworld.extended import preserved_layers
from recipe.alfworld.online_l1 import checked_record, phase_status
from recipe.agent_benchmarks.bounded_retry import POLICY, ModelAttemptsExhausted, skip_update
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend


def parent_state(parent):
    manifest = read(parent / 'manifest.json')
    summary = read(parent / 'summary.json')
    if (manifest.get('version') != 'v1.7' or manifest.get('train_tasks') != 57
            or manifest.get('max_skill_characters') != 24000 or not manifest.get('test_selected_exploratory')
            or summary.get('state') != 'complete' or len(summary.get('epochs', [])) != 3):
        raise ValueError('Continuation requires a completed compatible v1.7 with three epochs')
    selected = summary['selected_state']
    reference = summary['test']
    score = test_score(reference)
    if score != summary['selected_test_score'] or selected.get('adapter'):
        raise ValueError('Parent selected score or model differs from continuation protocol')
    final_gate = read(parent / 'L1/epoch03/gate.json')
    if selected != final_gate['output_state'] or score != final_gate['selected_test_score']:
        raise ValueError('Continuation must use the retained whole state, not rejected candidate')
    if not selected.get('skill_memory_path') or not Path(selected['skill_memory_path']).is_file():
        raise ValueError('Parent training memory is missing')
    return deepcopy(selected), deepcopy(reference)


async def sequence(root, initial, baseline, module=METHOD, phase_guard=None):
    tasks = training_tasks()
    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != 57 or len(set(task_ids)) != 57:
        raise ValueError('v1.7.1 requires the released 57 training tasks')
    current = deepcopy(initial)
    reference_score = test_score(baseline)
    reference_test = deepcopy(baseline)
    records = []
    if phase_guard:
        await phase_guard()
    await DualBackend(root, tool_calling=True).ensure(current['adapter'])
    for epoch in range(4, 7):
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
                raise ValueError('v1.7.1 saved update has a different skill parent or rollout source')
            preserved_layers('L1', current, saved['output_state'])
            current = saved['output_state']
        if phase_guard:
            await phase_guard()
        phase_status(root, 'test', epoch=epoch)
        test = await arms.sample(output / 'test', 'test', current, 1)
        if test.get('errors') or test.get('total') != 134 or test.get('tasks') != 134:
            raise ValueError('v1.7.1 requires all 134 test tasks without infrastructure errors')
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
    summary = {'state': 'complete', 'version': 'v1.7.1', 'epochs': records,
        'selected_state': current, 'selected_test_score': reference_score, 'test': reference_test, 'baseline_test': baseline,
        'last_candidate_test': records[-1]['test'], 'selection': 'test gate; accept ties or improvement',
        'validation_tasks_used': 0, 'start_epoch': 4, 'total_epochs': 6, 'additional_epochs': 3, 'test_selected_exploratory': True, 'test_feedback_to_generator': False}
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'state': 'complete', 'version': 'v1.7.1', 'epochs': 6, 'time': time.time()})
    return summary


async def run(root, parent):
    from recipe.alfworld.no_skill_suite import disk_guard
    while not (parent / 'summary.json').exists() or read(parent / 'summary.json').get('state') != 'complete':
        write(root / 'status.json', {'state': 'waiting_for_predecessor', 'version': 'v1.7.1',
            'predecessor': str(parent), 'start_epoch': 4, 'time': time.time()})
        await asyncio.sleep(15)
    initial, baseline = parent_state(parent)
    parent_manifest = read(parent / 'manifest.json')
    manifest = {'version': 'v1.7.1', 'parent_method': 'v1.7', 'parent_run': str(parent),
        'epochs': 6, 'start_epoch': 4, 'additional_epochs': 3, 'train_tasks': 57,
        'training_splits': ['train', 'val'], 'samples_per_task': 8, 'trajectories_per_epoch': 456,
        'max_skill_characters': 24000, 'validation_tasks_used': 0, 'test_tasks': 134,
        'test_selected_exploratory': True, 'test_feedback_to_generator': False,
        'initial_state': initial, 'initial_retained_score': test_score(baseline),
        'gate': parent_manifest['gate'], 'memory_on_rejection': 'retain train-only memory',
        'parent_manifest_sha256': hashlib.sha256((parent / 'manifest.json').read_bytes()).hexdigest(),
        'parent_summary_sha256': hashlib.sha256((parent / 'summary.json').read_bytes()).hexdigest(),
        'parent_protocol': parent_manifest, 'api_enabled': False, 'inference_gpus': 2,
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'method_source_sha256': hashlib.sha256(Path(merged_test_gate_l1.__file__).read_bytes()).hexdigest()}
    checked_record(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    result = await sequence(root, initial, baseline, phase_guard=lambda: disk_guard(root))
    result.update(parent_run=str(parent), parent_epochs=[1, 2, 3], continuation_epochs=[4, 5, 6])
    write(root / 'summary.json', result)
    return result


def main():
    logging.getLogger().setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parent', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.parent.resolve()))


if __name__ == '__main__':
    main()
