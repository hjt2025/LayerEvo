"""Reuse L1 v1.7 reflection, memory, structured editing and test gate."""

import asyncio
from copy import deepcopy
from pathlib import Path
import os
import shutil

from layerevo.evolution.environment_harness import save
from recipe.alfworld import arms, compact_l1, merged_test_gate_l1
from recipe.alfworld.test_gate_l1 import select_skill
from recipe.agent_benchmarks.bounded_retry import POLICY, ModelAttemptsExhausted, skip_update
from recipe.environment_harness.two_stage import RAW, read


def export_evidence(rows, tasks, output):
    expected = {task.task_id: task for task in tasks}
    observed = set()
    for row in rows:
        task = expected.get(row['task_id'])
        sample = row.get('sample')
        if task is None or row.get('error') or type(sample) is not int or not 0 <= sample < 8:
            raise ValueError('v1.7 transfer requires complete merged-training samples')
        key = (task.task_id, sample)
        if key in observed:
            raise ValueError('Duplicate training sample')
        observed.add(key)
        folder = output / 'tasks' / task.task_id.replace(':', '_') / f'sample{sample + 1:02d}'
        save(folder / 'result.json', {'task_id': task.task_id, 'split': task.split,
            'sample_index': sample + 1, 'passed': row['success'], 'error': None})
        save(folder / 'initial_observation.json', {'observation': row.get('native_initial_observation', row['initial_observation'])['text']})
        save(folder / 'attempt.json', {'actions': [{'action': (step.get('native_action') or step['action'])['kwargs']['text'],
            'observation': step.get('native_observation', step['observation'])['text']} for step in row['steps']]})
    if len(observed) != len(tasks) * 8:
        raise ValueError('Missing training trajectories')


async def transfer(experiment, epochs, baseline):
    state = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    threshold, records = baseline['passed'], []
    for epoch in range(1, epochs + 1):
        output = experiment.root / 'stage2' / f'epoch{epoch:02d}'
        parent = deepcopy(state)
        harness = read(experiment.root / 'stage1' / f'epoch{epoch:02d}' / 'selected.json')
        reusable = experiment.root / 'stage1' / f'epoch{epoch:02d}' / 'transfer_train'
        destination = output / 'environment_train/episodes'
        if not state['skills'] and reusable.exists() and not destination.exists():
            source_input = read(reusable / 'input.json')
            if (source_input['candidate'] == harness and not source_input['skill']
                    and source_input['endpoint'] == experiment.endpoint and source_input['samples'] == 8
                    and source_input['seed'] == 6000
                    and source_input['task_ids'] == [task.task_id for task in experiment.train]):
                shutil.copytree(reusable / 'episodes', destination, copy_function=os.link)
                save(output / 'sampling_reuse.json', {'source': str(reusable),
                    'reason': 'identical empty-skill epoch-start policy, harness, task IDs and paired seeds'})
        # v1.7 uses one epoch-start policy for the complete 57x8 corpus.
        rows, summary = await asyncio.to_thread(experiment.roll, output / 'environment_train',
            harness, experiment.train, 8, state['skills'])
        if summary['errors']:
            raise ValueError('Infrastructure errors in skill-training corpus')
        phase = output / 'train'
        export_evidence(rows, experiment.train, phase)
        from recipe.environment_harness.runtime import cloud_reflector
        model = cloud_reflector(base_url=experiment.endpoint, model='qwen3.5-4b',
            api_key='EMPTY', temperature=1., max_tokens=4096, timeout=1200)
        model.structured_skill_edits = True
        model.reflection_system_prompt = ('Reply with one valid JSON object. Preserve evidence-backed '
            'procedures, required fields and applicability conditions. Use concise but complete steps.')
        model.allow_no_op = False
        model.max_evolution_attempts = POLICY['max_attempts']
        model.max_skill_characters = 24000
        experiment.status('v1.7_reflection', epoch=epoch)
        insights = await merged_test_gate_l1.analyses(model, phase, output / 'analyses')
        by_task = {row['task_id']: row for row in insights}
        for index, task in enumerate(experiment.train, 1):
            step = output / f'task{index:02d}'
            if (step / 'update.json').exists():
                saved = read(step / 'update.json')
                if saved['input_state'] != state:
                    raise ValueError('Skill parent changed across resume')
                state = saved['output_state']
                continue
            experiment.status('v1.7_memory_and_edit', epoch=epoch, task_index=index, total=57)
            metadata = {}
            try:
                insight = by_task[task.task_id]
                if insight.get('_reflection_failure'):
                    raise ModelAttemptsExhausted(insight['_reflection_failure'])
                candidate = await compact_l1.evolve('L1', model, [{**insight,
                    'source_phase': str(phase.resolve()), 'training_epoch': epoch, 'task_index': index}],
                    step, current=state, experience_epoch=epoch)
            except ModelAttemptsExhausted as error:
                candidate, metadata = skip_update(state, step, error)
            save(step / 'update.json', {'input_state': state, 'output_state': candidate, **metadata})
            state = candidate
        candidate = deepcopy(state)
        _, score = await asyncio.to_thread(experiment.roll, output / 'test', RAW,
            experiment.test, 1, state['skills'])
        canonical = {**score, 'state': 'complete'}
        accepted, state = select_skill(parent, candidate, threshold, canonical)
        save(output / 'gate.json', {'epoch': epoch, 'accepted': accepted, 'threshold': threshold,
            'candidate_state': candidate, 'output_state': state, 'test': canonical,
            'test_selected_exploratory': True})
        if accepted:
            threshold = score['passed']
        (output / 'candidate_skill.md').write_text(candidate['skills'] + '\n')
        (output / 'selected_skill.md').write_text(state['skills'] + '\n')
        records.append({'epoch': epoch, 'test': canonical, 'accepted': accepted, 'selected_test_score': threshold})
        save(experiment.root / 'stage2/results.json', records)
        save(experiment.root / 'stage2/selected.json', {'state': state, 'test_score': threshold})
    return records
