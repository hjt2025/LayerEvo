"""v1.3: reflection to skill generation, with validation after every proposed update."""

import argparse
import asyncio
from copy import copy, deepcopy
import fcntl
import hashlib
import json
import logging
from pathlib import Path
import re
import time

from benchmarks.alfworld import task as task_module
from layerevo.evolution import skill_direct, skill_reflection_compact
from recipe.alfworld import arms, compact_l1, memory_l1, text_baseline
from recipe.alfworld.extended import preserved_layers
from recipe.alfworld.no_skill_suite import disk_guard
from recipe.alfworld.online_l1 import checked_record, phase_status, validation_score
from recipe.alfworld.protocol import L1_EPOCHS
from recipe.agent_benchmarks.run_suite import ask, read, write
from recipe.math_evolution.dual_backend import DualBackend


def validate_candidate(value, previous):
    skill_direct.validate(value, previous)
    if re.search(r'alfworld:|trial_T|game\.tw-pddl|\b(?:cabinet|drawer|fridge|mug|desk)\s+\d+', value['skill'], re.I):
        raise ValueError('Keep ALFWorld task identities and numbered entity instances out of runtime skill text')


async def generate(model, current, reflection, output):
    if any(key in current for key in ('skill_memory_path', 'skill_entries')):
        raise ValueError('Direct skill evolution does not use an experience bank or structured entry library')
    model = copy(model)
    model.response_format = skill_direct.response_format()
    prompt = skill_direct.PROMPT + '\n' + json.dumps({'current_skill': current['skills'],
        'reflection': {key: reflection[key] for key in ('applicability', 'successful_procedure', 'failure_lessons')},
        'base_protocol': arms.system_prompt(include_initial_skill=not current.get('omit_initial_skill', False)),
        'fixed_workflow': current['workflow']})
    if len(arms.tokenizer().encode(prompt)) > 23500:
        raise ValueError('Direct skill generation input exceeds the context budget')
    value = await ask(model, prompt, output / 'candidate.json', lambda v: validate_candidate(v, current['skills']))
    candidate = {**current, 'skills': value['skill'].strip()}
    preserved_layers('L1', current, candidate)
    return candidate


def select(previous, candidate, reference, validation):
    accepted = validation_score(validation) >= validation_score(reference)
    return accepted, deepcopy(candidate if accepted else previous)


async def sequence(root, initial, epochs, phase_guard=None):
    tasks = task_module.load_benchmark_tasks('train')
    if len(tasks) != 39 or len({task.task_id for task in tasks}) != 39:
        raise ValueError('v1.3 requires the released 39-task training split')
    current = deepcopy(initial)
    if phase_guard:
        await phase_guard()
    await DualBackend(root, tool_calling=True).ensure(current['adapter'])
    phase_status(root, 'initial_validation')
    reference = await arms.sample(root / 'initial_validation', 'val', current, 1)
    validation_score(reference)
    epochs_summary = []
    for epoch in range(1, epochs + 1):
        folder = root / 'L1' / f'epoch{epoch:02d}'
        checked_record(folder / 'input.json', {'epoch': epoch, 'input_state': current,
            'reference_validation': reference, 'task_ids': [task.task_id for task in tasks]})
        decisions = []
        for index, task in enumerate(tasks, 1):
            step = folder / f'task{index:02d}'
            descriptor = {'epoch': epoch, 'task_index': index, 'task_id': task.task_id,
                'input_state': current, 'reference_validation': reference, 'samples_per_task': 8}
            checked_record(step / 'input.json', descriptor)
            update = step / 'update.json'
            if not update.exists():
                if phase_guard:
                    await phase_guard()
                phase_status(root, 'train_roll', epoch=epoch, task_index=index, task_id=task.task_id)
                await arms.sample(step / 'train', 'train', current, 8, task_ids=[task.task_id])
                arms.validate_training_actions(step / 'train')
                phase_status(root, 'direct_skill_generation', epoch=epoch, task_index=index, task_id=task.task_id)
                model = compact_l1.reflector(base_url='http://127.0.0.1:18092/v1', model=arms.API_MODEL,
                    api_key='EMPTY', temperature=arms.TEMPERATURE, max_tokens=arms.MAX_OUTPUT_TOKENS, timeout=1200)
                insights = await compact_l1.analyses(model, step / 'train', step / 'analyses', task_ids=[task.task_id])
                if len(insights) != 1 or insights[0]['task_id'] != task.task_id:
                    raise ValueError('Direct generation can only use the current training task reflection')
                candidate = await generate(model, current, insights[0], step)
                if phase_guard:
                    await phase_guard()
                phase_status(root, 'validation', epoch=epoch, task_index=index, task_id=task.task_id)
                validation = await arms.sample(step / 'validation', 'val', candidate, 1)
                accepted, selected = select(current, candidate, reference, validation)
                write(update, {**descriptor, 'candidate_state': candidate, 'candidate_validation': validation,
                    'accepted': accepted, 'output_state': selected, 'reflection_train_only': True,
                    'criterion': 'accept equal or higher passed count on 18 validation tasks'})
            saved = read(update)
            if any(saved.get(key) != value for key, value in descriptor.items()):
                raise ValueError('Saved v1.3 update has a different parent or validation reference')
            accepted, selected = select(current, saved['candidate_state'], reference, saved['candidate_validation'])
            if accepted != saved['accepted'] or selected != saved['output_state'] or not saved.get('reflection_train_only'):
                raise ValueError('Saved v1.3 gate decision is inconsistent with validation measurements')
            preserved_layers('L1', current, selected)
            current = selected
            if accepted:
                reference = saved['candidate_validation']
            decisions.append({'task_index': index, 'accepted': accepted,
                'candidate_passed': saved['candidate_validation']['passed'], 'selected_passed': reference['passed']})
            write(root / 'selected.json', {'epoch': epoch, 'task_index': index, 'state': current,
                'validation': reference, 'selection': 'per-update validation gate; no test-based selection'})
        result = {'epoch': epoch, 'updates': decisions, 'accepted': sum(d['accepted'] for d in decisions),
                  'state': current, 'validation': reference}
        write(folder / 'summary.json', result)
        epochs_summary.append(result)
        write(root / 'L1/epochs.json', epochs_summary)
    if phase_guard:
        await phase_guard()
    phase_status(root, 'final_test', epochs=epochs)
    test = await arms.sample(root / 'final_test', 'test', current, 1)
    summary = {'state': 'complete', 'epochs': epochs_summary, 'selected_state': current,
               'validation': reference, 'test': test}
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'state': 'complete', 'epochs': epochs, 'time': time.time()})
    return summary


async def run(root, predecessor):
    sources = [skill_direct, skill_reflection_compact, compact_l1, memory_l1, arms, text_baseline, task_module]
    initial = {**arms.RAW, 'omit_initial_skill': True}
    manifest = {'version': 'v1.3', 'method': 'direct reflection to complete skill with per-update validation',
        'epochs': L1_EPOCHS, 'wait_for': str(predecessor), 'initial_state': initial,
        'train_tasks': 39, 'samples_per_task': 8, 'validation_tasks': 18, 'test_tasks': 134,
        'on_policy': True, 'updates_per_epoch': 39, 'initial_train_reuse': False,
        'experience_bank': False, 'memory_organization': False, 'action_planning': False,
        'generation': 'one complete skill proposal from current skill and current task compact reflection',
        'reflection_fields': ['applicability', 'successful_procedure', 'failure_lessons'],
        'no_op': False, 'validation_gate': 'after every proposed update; reject lower, accept ties',
        'validation_feedback_to_generator': False, 'test_selection': False, 'test_evaluation': 'final only',
        'gpus': 2, 'temperature': arms.TEMPERATURE, 'thinking': False,
        'max_environment_calls': arms.MAX_ENV_STEPS, 'max_output_tokens': arms.MAX_OUTPUT_TOKENS,
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in sources}}
    checked_record(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    while not (predecessor / 'summary.json').exists() or read(predecessor / 'summary.json').get('state') != 'complete':
        write(root / 'status.json', {'state': 'waiting_for_predecessor', 'version': 'v1.3',
                                    'predecessor': str(predecessor), 'time': time.time()})
        await asyncio.sleep(15)
    return await sequence(root, initial, L1_EPOCHS, phase_guard=lambda: disk_guard(root))


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wait-for', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.wait_for.resolve()))


if __name__ == '__main__':
    main()
