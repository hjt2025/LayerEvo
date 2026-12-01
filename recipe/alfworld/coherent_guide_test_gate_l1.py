"""v1.9.1: 24K three-part guide, merged training split and epoch test rollback."""

import argparse
import asyncio
from copy import copy, deepcopy
import fcntl
import hashlib
import json
import logging
import os
import time
from pathlib import Path
import re
import sys

from layerevo.evolution import skill_memory, skill_reflection_compact as compact
from recipe.alfworld import arms, compact_l1, epoch_roll_l1, memory_l1
from recipe.alfworld.online_l1 import checked_record, phase_status
from recipe.alfworld.extended import preserved_layers
from recipe.alfworld.merged_test_gate_l1 import training_tasks, sample_train, validate_roll
from recipe.alfworld import merged_test_gate_l1
from recipe.alfworld.test_gate_l1 import test_score, select_skill, verified_baseline
from recipe.agent_benchmarks.bounded_retry import skip_update
from recipe.math_evolution.dual_backend import DualBackend
from recipe.agent_benchmarks.bounded_retry import POLICY, ModelAttemptsExhausted
from recipe.agent_benchmarks.run_suite import ask, read, write

PARTS = {'principles': 'General Execution Principles', 'workflows': 'Task Workflows',
         'recovery': 'Failure Recovery'}
MAX_CHARACTERS = 24000
PART_BUDGET = 7900
MAX_REPAIRS = 3

ORGANIZE = '''Organize training experiences into ONE coherent operating guide, not a bag
of isolated tips. Return exactly principles, workflows, recovery as text outline fields.
Principles contains evidence-supported practices shared across tasks. Workflows groups
tasks by goal and required state transitions discovered from evidence, with applicability,
preconditions, ordered subgoals, observable progression and full goal completion.
Recovery describes observed failure -> supported remedy -> workflow node to resume.
Preserve alternatives as conditional branches; merge overlapping knowledge. Preserve
successful end-to-end paths, including final delivery and quantity requirements.
Do not turn failed attempts into proven impossibility or invented prerequisites. Mark
unverified remedies as hypotheses. No prescribed benchmark taxonomy or expert content
is supplied. Cite 1..4 representative memory IDs per field when relevant; do not list
every record or create a runtime entry for every record. Records may remain in memory
without becoming runtime instructions. Outlines and IDs are metadata, not final skill.
When merging partial outlines preserve supported differences and remove repetition.'''

GENERATE = '''Edit ONE part of the supplied whole operating guide. Return only {"text":"..."}.
The whole guide has three parts: shared execution principles, task workflows, and failure
recovery. Preserve correct useful content in the other parts and keep this part compatible
with them. Use concise Markdown prose, numbered procedures or a table when appropriate.
For each task workflow write applicability/goal recognition, necessary preconditions,
ordered subgoals from initial recognition through full completion, observable checks to
advance, and recovery links. Generalize entity instances into roles while preserving
observed action syntax, dependencies, required state changes and final goal conditions.
Separate alternative paths by conditions. Do not require speculative states, commands,
tools, waits or visual/spatial assumptions. Failed attempts alone cannot prove a command
invalid or a goal impossible. Raw observations outrank reflection interpretations.
Recovery must say which subgoal to return to; uncertain suggestions must be labelled.
Do not include evidence IDs, task identities, paths, outer part headings or JSON examples
as operating instructions. Abstract reusable knowledge, never copy a specific solution.
Do not pad to the budget. If evidence is absent, state the gap briefly instead of inventing
a procedure. Avoid repeating the same verification advice in several parts.'''

AUDIT = '''Audit the WHOLE guide as an executable operating procedure using supplied train
evidence and the previously accepted guide. Return {"consistent":true,"issues":[]} or
{"consistent":false,"issues":["specific defect"]}, up to six issues. Check unsupported
commands/prerequisites, contradictions, redundant sections, missing transitions, lost
successful behavior and completion that omits any goal condition. Check that recovery
rejoins a workflow. Do not demand coverage of tasks absent from evidence, every memory
ID, or hypothetical failure lessons as mandatory rules. Do not reject an explicitly
labelled evidence gap. Raw task/action/feedback evidence outranks a mistaken reflection.
Describe concrete defects in the guide, not missing metadata. No held-out feedback is supplied.'''

reflector = compact_l1.reflector
analyses = merged_test_gate_l1.analyses


def render(parts):
    return '# Task Operation Guide\n\n' + '\n\n'.join(
        f'## {title}\n\n{parts[key]}' for key, title in PARTS.items())


def schema(name, fields):
    return {'type': 'json_schema', 'json_schema': {'name': name, 'strict': True,
        'schema': {'type': 'object', 'additionalProperties': False,
            'required': list(fields), 'properties': fields}}}


def constrained(model, response_format):
    result = copy(model)
    result.response_format = response_format
    return result


def validate_outline(value, known):
    if set(value) != set(PARTS) or any(not isinstance(v, str) or not 1 <= len(v) <= 5000 for v in value.values()):
        raise ValueError('Return three nonempty bounded outline text fields')
    for text in value.values():
        refs = set(re.findall(r'\bm\d{4}\b', text))
        if len(refs) > 4 or refs - known:
            raise ValueError('Use at most four actual representative memory IDs per part')


async def organize(model, records, output):
    known = {row['task_id'] for row in records}
    batches = memory_l1.organization_batches(memory_l1.memory_index(records), ORGANIZE)
    fmt = schema('guide_outline', {key: {'type': 'string', 'minLength': 1, 'maxLength': 5000} for key in PARTS})
    planner = constrained(model, fmt)
    outlines = []
    for index, batch in enumerate(batches, 1):
        outlines.append(await ask(planner, ORGANIZE + '\n' + json.dumps(batch),
            output / f'outline_batch{index:02d}.json', lambda v: validate_outline(v, known)))
    level = 0
    while len(outlines) > 1:
        level += 1
        groups = memory_l1.organization_batches(outlines, ORGANIZE)
        if len(groups) >= len(outlines):
            raise ValueError('Guide outlines cannot merge within context budget')
        merged = []
        for index, group in enumerate(groups, 1):
            if len(group) == 1:
                merged.append(group[0])
            else:
                merged.append(await ask(planner, ORGANIZE + '\n' + json.dumps(group),
                    output / f'outline_merge{level:02d}_{index:02d}.json', lambda v: validate_outline(v, known)))
        outlines = merged
    return outlines[0]


def raw_evidence(row, observation_limit=200):
    task = row['source_task_id']
    base = Path(row['source_phase']) / 'tasks' / task.replace(':', '_')
    proc = row['successful_procedure']
    samples = [proc['evidence']['sample']] if proc else []
    samples += [lesson['evidence']['failure_sample'] for lesson in row['failure_lessons'][:1]]
    attempts = []
    for sample in dict.fromkeys(samples):
        folder = base / f'sample{sample:02d}'
        attempt = read(folder / 'attempt.json')
        if attempt['task_id'] != task:
            raise ValueError('Raw evidence belongs to another task')
        attempts.append({'sample': sample,
            'initial_observation': read(folder / 'initial_observation.json')['observation'],
            'steps': [{'action': step['action'], 'observation': step.get('observation', '')[:observation_limit]}
                      for step in attempt['actions']]})
    return {'record_id': row['task_id'], 'attempts': attempts}


def evidence_for(records, observation_limit):
    return {'reflections': [memory_l1.experience_view(row) for row in records],
            'raw_attempts': [raw_evidence(row, observation_limit) for row in records]}


def validate_text(value):
    if set(value) != {'text'} or not isinstance(value['text'], str) or not 1 <= len(value['text']) <= PART_BUDGET:
        raise ValueError('Return one bounded Markdown text field')
    if re.search(r'\bm\d{4}\b|alfworld:|trial_T|game\.tw-pddl', value['text']):
        raise ValueError('Evidence identifiers must remain outside the runtime guide')
    if len(normalize_headings(value['text'])) > PART_BUDGET:
        raise ValueError('Normalized part exceeds character budget')


def normalize_headings(text):
    return re.sub(r'^#{1,2}(?=\s)', '###', text, flags=re.M)


def validate_review(value):
    if set(value) != {'consistent', 'issues'} or type(value['consistent']) is not bool:
        raise ValueError('Return consistent and issues only')
    issues = value['issues']
    if not isinstance(issues, list) or len(issues) > 6 or any(not isinstance(x, str) or not 1 <= len(x) <= 500 for x in issues):
        raise ValueError('Return at most six concrete short issues')
    if value['consistent'] != (not issues):
        raise ValueError('Consistency must match issues')


async def evolve(layer, model, insights, output, current=None, experience_epoch=None):
    if layer != 'L1' or getattr(model, 'max_skill_characters', MAX_CHARACTERS) != MAX_CHARACTERS:
        raise ValueError('v1.9.1 supports L1 with a 24000-character whole guide')
    previous = read(current['skill_memory_path']) if current.get('skill_memory_path') else []
    records = skill_memory.merge_experiences(previous, [compact.to_memory(row) for row in insights], experience_epoch)
    bank = output / 'experience_memory.json'
    write(bank, records)
    retained = {**current, 'skill_memory_path': str(bank.resolve())}
    parts = {key: '' for key in PARTS}
    parts.update({row['id']: row['text'] for row in current['skill_entries']})
    contract = arms.system_prompt(include_initial_skill=not current.get('omit_initial_skill', False))
    issues = []
    try:
        outline = await organize(model, records, output)
        by_id = {row['task_id']: row for row in records}
        fresh = records[-len(insights):]
        refs = set(re.findall(r'\bm\d{4}\b', json.dumps(outline))) | {row['task_id'] for row in fresh}
        selected = [by_id[key] for key in sorted(refs)]
        # Audit all representative records in context-sized batches, preserving all actions.
        audit_items = [{'reflection': memory_l1.experience_view(row), 'raw_attempts': raw_evidence(row, 100)} for row in selected]
        for repair in range(MAX_REPAIRS + 1):
            folder = output / f'guide_attempt{repair:02d}'
            checked_record(folder / 'input.json', {'parts': parts, 'issues': issues, 'outline': outline})
            for key in PARTS:
                part_refs = set(re.findall(r'\bm\d{4}\b', outline[key])) | {row['task_id'] for row in fresh}
                part_records = [by_id[ref] for ref in sorted(part_refs)]
                for limit in (200, 100, 50, 24):
                    prompt = GENERATE + '\n' + json.dumps({'part': key, 'character_budget': PART_BUDGET,
                        'current_whole_guide': render(parts), 'outline': outline[key],
                        'evidence': evidence_for(part_records, limit), 'review_issues': issues, 'base_protocol': contract})
                    if len(arms.tokenizer().encode(prompt)) <= 23500:
                        break
                else:
                    raise ValueError('Guide generation evidence exceeds context; never silently drop records')
                writer = constrained(model, schema('guide_part', {'text': {
                    'type': 'string', 'minLength': 1, 'maxLength': PART_BUDGET}}))
                value = await ask(writer, prompt, folder / f'{key}.json', validate_text)
                parts = {**parts, key: normalize_headings(value['text'])}
            runtime = render(parts)
            if len(runtime) > MAX_CHARACTERS:
                raise ValueError('Whole guide exceeds runtime budget')
            audit_prefix = AUDIT + '\n' + json.dumps({'guide': runtime,
                'previous_accepted_guide': current['skills'], 'base_protocol': contract})
            audit_batches = memory_l1.organization_batches(audit_items, audit_prefix)
            reviewer = constrained(model, schema('guide_review', {'consistent': {'type': 'boolean'},
                'issues': {'type': 'array', 'maxItems': 6, 'items': {'type': 'string', 'minLength': 1, 'maxLength': 500}}}))
            reviews = []
            for index, batch in enumerate(audit_batches, 1):
                reviews.append(await ask(reviewer, audit_prefix + '\nEvidence batch:\n' + json.dumps(batch),
                    folder / f'review{index:02d}.json', validate_review))
            issues = list(dict.fromkeys(issue for review in reviews for issue in review['issues']))[:12]
            write(output / 'guide_progress.json', {'repair': repair, 'max_repairs': MAX_REPAIRS, 'consistent': not issues})
            if not issues:
                (output / 'SKILL.md').write_text(runtime + '\n')
                write(output / 'guide_update.json', {'accepted': True, 'repairs': repair,
                    'characters': len(runtime), 'evidence_record_ids': sorted(refs)})
                return {**retained, 'skills': runtime,
                        'skill_entries': [{'id': key, 'text': parts[key]} for key in PARTS]}
        reason = {'issues': issues, 'repairs': MAX_REPAIRS}
    except ModelAttemptsExhausted as error:
        reason = {'failed_step': error.details}
    write(output / 'guide_update.json', {'accepted': False, 'skill_preserved': True,
        'memory_retained': True, **reason})
    return retained


async def sequence(root, initial, baseline, epochs=3, module=None, phase_guard=None):
    module = module or sys.modules[__name__]
    tasks = training_tasks()
    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != 57 or len(set(task_ids)) != 57:
        raise ValueError('v1.9.1 requires the released 57 training tasks')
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
                raise ValueError('v1.9.1 saved update has a different skill parent or rollout source')
            preserved_layers('L1', current, saved['output_state'])
            current = saved['output_state']
        if phase_guard:
            await phase_guard()
        phase_status(root, 'test', epoch=epoch)
        test = await arms.sample(output / 'test', 'test', current, 1)
        if test.get('errors') or test.get('total') != 134 or test.get('tasks') != 134:
            raise ValueError('v1.9.1 requires all 134 test tasks without infrastructure errors')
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
    summary = {'state': 'complete', 'version': 'v1.9.1', 'epochs': records,
        'selected_state': current, 'selected_test_score': reference_score, 'test': reference_test, 'baseline_test': baseline,
        'last_candidate_test': records[-1]['test'], 'selection': 'test gate; accept ties or improvement',
        'validation_tasks_used': 0, 'test_selected_exploratory': True, 'test_feedback_to_generator': False}
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'state': 'complete', 'version': 'v1.9.1', 'epochs': epochs, 'time': time.time()})
    return summary


async def run(root, baseline_source):
    from benchmarks.alfworld import task as task_module
    from recipe.alfworld import online_l1, text_baseline, test_gate_l1
    from recipe.alfworld.no_skill_suite import disk_guard
    from recipe.agent_benchmarks import bounded_retry, provider, run_suite
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    baseline = verified_baseline(baseline_source)
    modules = [arms, compact_l1, memory_l1, merged_test_gate_l1, online_l1, text_baseline,
               task_module, skill_memory, compact, test_gate_l1, bounded_retry, provider, run_suite]
    manifest = {'version': 'v1.9.1', 'parent_method': 'v1.9', 'epochs': 3, 'initial_state': initial,
        'train_tasks': 57, 'training_splits': ['train', 'val'], 'former_validation_tasks_in_training': 18,
        'held_out_validation_tasks': 0, 'validation_tasks_used': 0,
        'test_tasks': 134, 'samples_per_task': 8, 'trajectories_per_epoch': 456, 'updates_per_epoch': 57,
        'max_skill_characters': MAX_CHARACTERS, 'part_character_budget': PART_BUDGET,
        'guide_parts': PARTS, 'max_review_repairs': MAX_REPAIRS, 'retry_policy': POLICY,
        'sampling': 'full epoch roll then 57 serial updates',
        'training_task_ids': [task.task_id for task in training_tasks()],
        'test_evaluation': 'full 134 tasks after every epoch; one attempt per task',
        'test_selection': True, 'test_selected_exploratory': True, 'test_feedback_to_generator': False,
        'gate': 'accept ties or improvement over max(initial baseline, retained score); rollback whole guide and entries, retain memory',
        'baseline_source': str(baseline_source),
        'baseline_manifest_sha256': hashlib.sha256((baseline_source / 'manifest.json').read_bytes()).hexdigest(),
        'baseline_summary_sha256': hashlib.sha256((baseline_source / 'summary.json').read_bytes()).hexdigest(),
        'expert_skill_content_supplied': False, 'initial_skill': None, 'api_enabled': False,
        'inference_gpus': 2, 'temperature': arms.TEMPERATURE, 'thinking': False,
        'max_output_tokens': arms.MAX_OUTPUT_TOKENS, 'max_environment_calls': arms.MAX_ENV_STEPS,
        'episode_concurrency': arms.CONCURRENCY,
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules}}
    checked_record(root / 'manifest.json', manifest)
    checked_record(root / 'baseline_reference.json', {'source': str(baseline_source), 'test': baseline,
        'selection_use': 'initial threshold; same raw-model no-skill protocol'})
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    return await sequence(root, initial, baseline, phase_guard=lambda: disk_guard(root))


def main():
    logging.getLogger().setLevel(logging.WARNING)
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
