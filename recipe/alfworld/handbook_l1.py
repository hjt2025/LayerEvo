import asyncio
from copy import copy, deepcopy
import hashlib
import json
from pathlib import Path
import re

from layerevo.evolution import skill_handbook
from layerevo.evolution.skill_design import SKILL_DESIGN
from layerevo.evolution.skill_memory import merge_experiences
from recipe.alfworld import arms, memory_l1
from recipe.alfworld.online_l1 import checked_record
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
from recipe.agent_benchmarks.run_suite import ask, read, write


async def analyses(model, phase, output):
    rows = await memory_l1.analyses(model, phase, output, skip_exhausted=True)
    write(output / 'reflection_status.json', {'completed': len(rows),
        'skipped': [read(path) for path in sorted((output / 'skipped').glob('*.json'))],
        'policy': 'skip only exhausted reflections; preserve all raw training trajectories'})
    return [{**row, 'source_phase': str(phase.resolve())} for row in rows]


def raw_excerpts(record, limit):
    task = record['source_task_id']
    folder = Path(record['source_phase']) / 'tasks' / task.replace(':', '_')
    samples = [record['procedure']['success_sample']]
    samples += [pair['failure_sample'] for pair in record['comparisons'] if pair['failure_sample'] is not None][:1]
    result = []
    for sample in dict.fromkeys(value for value in samples if value is not None):
        source = folder / f'sample{sample:02d}'
        attempt = read(source / 'attempt.json')
        initial = read(source / 'initial_observation.json')
        if attempt['task_id'] != task:
            raise ValueError('Handbook evidence points to a different task')
        result.append({'sample': sample, 'initial_observation': initial['observation'],
            'steps': [{'step': i, 'action': step['action'], 'observation': step.get('observation', '')[:limit]}
                      for i, step in enumerate(attempt['actions'], 1)]})
    return result


def planning_index(records):
    return [{'record_id': row['task_id'], 'task_pattern': row['task_pattern'],
             'status': row['procedure']['status'], 'successful_steps': row['procedure']['steps'],
             'comparison_lessons': [pair['lesson'] for pair in row['comparisons']]} for row in records]


def check_review(value):
    if not isinstance(value, dict) or set(value) != {'consistent', 'issues'} or type(value['consistent']) is not bool:
        raise ValueError('Return consistent and issues')
    issues = value['issues']
    if not isinstance(issues, list) or len(issues) > 8 or any(not isinstance(item, str) or not item.strip() or len(item) > 500 for item in issues):
        raise ValueError('Describe up to eight specific bounded issues')
    if value['consistent'] != (not issues):
        raise ValueError('Consistency must agree with the issue list')


def review_model(model):
    if model is None:
        return None
    reviewer = copy(model)
    reviewer.response_format = {'type': 'json_schema', 'json_schema': {
        'name': 'guide_review', 'strict': True, 'schema': {
            'type': 'object', 'additionalProperties': False,
            'required': ['consistent', 'issues'], 'properties': {
                'consistent': {'type': 'boolean'},
                'issues': {'type': 'array', 'maxItems': 8,
                    'items': {'type': 'string', 'minLength': 1, 'maxLength': 500}}}}}}
    return reviewer


def save_guide(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(text + '\n')
    temporary.replace(path)


MAX_REPAIRS = 3


def reflector(**kwargs):
    model = memory_l1.reflector(**kwargs)
    model.max_evolution_attempts = 5
    return model


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


async def edit_sections(model, original, evidence, fresh, contract, directory, issues):
    by_id = {row['task_id']: row for row in evidence}
    current_ids = {row['task_id'] for row in fresh}
    checked_record(directory / 'input.json', {'sections': original,
        'evidence_sha256': fingerprint(evidence), 'issues': issues})
    context = {'current_sections': original, 'current_training': ([{'record_id': row['task_id'], 'task_pattern': row['task_pattern'],
                   'status': row['procedure']['status']} for row in fresh] if issues else planning_index(fresh)),
               'base_protocol': contract, 'skill_design_standard': SKILL_DESIGN}
    if len(arms.tokenizer().encode(skill_handbook.ACTION_PLANNING + json.dumps(context))) > 23500:
        raise ValueError('Handbook planning context exceeds reserved budget')
    instruction = skill_handbook.ACTION_PLANNING
    if issues:
        instruction += ('\nRepair the supplied current_sections using the review issues. '
            'Modify the existing draft directly; preserve unaffected useful sections. '
            'Do not restart from an empty guide. Fix contradictions and missing transitions '
            'using the supplied training evidence, not invented domain assumptions.')
    def validate(value):
        skill_handbook.validate_plan(value, original, by_id, current_ids, require_coverage=False)
        skill_handbook.section_budget(original, value)
        if any(re.search(r'alfworld:|trial_T|game\.tw-pddl|\b(?:cabinet|drawer|fridge|mug|desk)\s+\d+', row.get('title', ''), re.I) for row in value['actions']):
            raise ValueError('Generalize task identities and entity instances in section titles')
    feedback = list(dict.fromkeys(issues))
    while True:
        prompt = instruction + '\n' + json.dumps(context) + '\nReview issues\n' + json.dumps(feedback)
        if len(arms.tokenizer().encode(prompt)) <= 23500:
            break
        if not feedback:
            raise ValueError('Handbook planning context exceeds reserved budget')
        feedback.pop()
    planner = copy(model) if model is not None else None
    if planner is not None:
        planner.response_format = skill_handbook.planning_format(original, by_id, current_ids, compact=True)
        planner.max_tokens = 8192
    plan = await ask(planner, prompt, directory / 'plan.json', validate)
    budget = skill_handbook.section_budget(original, plan)
    payloads = {}
    for action in plan['actions']:
        if action['action'] not in {'add', 'modify'}:
            continue
        records = [by_id[key] for key in action['record_ids']]
        selected = [row for row in original if row['id'] == action['rule_id']]
        limit = 240
        while True:
            material = {'operation': action, 'previous_section': selected, 'full_reflections': records,
                'raw_training_excerpts': [{'record_id': row['task_id'], 'attempts': raw_excerpts(row, limit)} for row in records],
                'character_budget': budget, 'base_protocol': contract, 'skill_design_standard': SKILL_DESIGN,
                'current_guide': skill_handbook.render(original) if issues else '', 'review_issues': issues}
            prompt = (skill_handbook.MATERIALIZATION
                + f'\nHard limit: {budget} characters for body, including headings and whitespace. '
                  f'Aim for {int(budget * .7)} characters. Write compact direct instructions, '
                  'not an extended essay. Preserve all required workflow headings and steps.\n'
                + json.dumps(material))
            if action['kind'] == 'workflow':
                prompt += ('\nFor this workflow return only applicability, preconditions, steps '
                    '(an array of 2..8 ordered instructions), completion, recovery. '
                    'Use plain text values; the host creates Markdown headings and numbering. '
                    'Do not return body, metadata, record IDs or a table. '
                    f'Keep the rendered workflow within {budget} characters, including headings.')
            else:
                prompt += ('\nFor this section return only {"paragraphs":["...","...","..."]}. '
                    'Write exactly three substantive plain-text paragraphs. The host adds line breaks. '
                    'Do not return body, HTML, metadata or task IDs. '
                    f'Each paragraph must contain 34..{(budget - 4) // 3} characters.')
            if len(arms.tokenizer().encode(prompt)) <= 23500:
                break
            limit //= 2
            if limit < 24:
                raise ValueError('Handbook section needs fewer retrieved training records')
        def validate_body(value):
            if isinstance(value, dict) and 'paragraphs' in value:
                rendered = skill_handbook.paragraph_body(value)
                value.clear()
                value['body'] = rendered
            if action['kind'] == 'workflow' and isinstance(value, dict) and 'body' not in value:
                rendered = skill_handbook.workflow_body(value)
                value.clear()
                value['body'] = rendered
            if isinstance(value, dict) and isinstance(value.get('body'), str):
                value['body'] = skill_handbook.normalize_section_markdown(value['body'])
            skill_handbook.validate_section(value, action['kind'], budget)
            if re.search(r'alfworld:|trial_T|game\.tw-pddl|\b(?:cabinet|drawer|fridge|mug|desk)\s+\d+', value['body'], re.I):
                raise ValueError('Use roles and current observations for entity instances')
        materializer = copy(model) if model is not None else None
        if materializer is not None:
            materializer.response_format = skill_handbook.section_format(budget, action['kind'])
        payloads[action['rule_id']] = await ask(materializer, prompt,
            directory / f"section_{action['rule_id']}.json", validate_body)
    return skill_handbook.apply_sections(original, plan, payloads)


async def audit_sections(model, candidate, fresh, contract, previous_guide, directory):
    checked_record(directory / 'input.json', {'sections': candidate,
        'evidence_sha256': fingerprint(fresh), 'previous_guide': previous_guide})
    guide = skill_handbook.render(candidate)
    reviewer = review_model(model)
    semaphore = asyncio.Semaphore(8)
    async def review_batch(index, rows):
        prompt = ('Audit guide coverage against the supplied training records. Confirm that each '
            'successful task family has an executable complete workflow with supported prerequisites, '
            'transitions and completion checks. Preserve successful paths and diagnose actual failed '
            'transitions. Hypotheses must retain uncertainty. Identify omitted essential steps, '
            'unsupported operations and recovery mistaken for goal completion. Return '
            '{"consistent":true,"issues":[]} or '
            '{"consistent":false,"issues":["specific operational problem"]}. '
            'Issues are short strings, never objects. Audit task guidance, not JSON formatting.\n'
            + json.dumps({'records': rows, 'sections': candidate, 'base_protocol': contract}))
        if len(arms.tokenizer().encode(prompt)) > 23500:
            raise ValueError('Handbook coverage review exceeds reserved budget')
        async with semaphore:
            return await ask(reviewer, prompt, directory / f'review_coverage_{index:02d}.json', check_review)
    reviews = await asyncio.gather(*(review_batch(i // 3, fresh[i:i + 3]) for i in range(0, len(fresh), 3)))
    global_prompt = ('Audit this complete task operation guide for contradictory instructions, '
        'missing supported capability families, regressions in useful prior procedures and '
        'unjustified termination. The guide should let a fresh executor select a workflow, perform '
        'the required subgoals, track progress, recover and verify the goal. Assess operational '
        'content using the design standard. Return {"consistent":true,"issues":[]} or '
        '{"consistent":false,"issues":["specific operational problem"]}. '
        'Issues are short strings, never objects. Audit task guidance, not JSON formatting.\n'
        + json.dumps({'previous_guide': previous_guide, 'candidate': guide,
                      'training_index': planning_index(fresh), 'skill_design_standard': SKILL_DESIGN,
                      'base_protocol': contract}))
    if len(arms.tokenizer().encode(global_prompt)) > 23500:
        raise ValueError('Whole-guide consistency review exceeds reserved budget')
    reviews.append(await ask(reviewer, global_prompt, directory / 'review_global.json', check_review))
    return reviews


def legacy_seed(output, original, evidence, fresh):
    by_id = {row['task_id']: row for row in evidence}
    for directory in sorted(output.glob('guide_attempt*'), reverse=True):
        plan_path = directory / 'plan.json'
        if not plan_path.exists():
            continue
        plan = read(plan_path)['payload']
        skill_handbook.validate_plan(plan, original, by_id, {row['task_id'] for row in fresh}, require_coverage=False)
        files = {row['rule_id']: directory / f"section_{row['rule_id']}.json"
            for row in plan['actions'] if row['action'] in {'add', 'modify'}}
        if any(not path.exists() for path in files.values()):
            continue
        sections, links = skill_handbook.apply_sections(original, plan,
            {key: read(path)['payload'] for key, path in files.items()})
        review_paths = [directory / f'review_coverage_{i:02d}.json' for i in range((len(fresh) + 2) // 3)]
        review_paths.append(directory / 'review_global.json')
        reviews = None
        if all(path.exists() for path in review_paths):
            reviews = [read(path)['payload'] for path in review_paths]
            for row in reviews:
                check_review(row)
        return {'sections': sections, 'evidence_links': links, 'reviews': reviews,
            'source': str(directory.resolve()), 'review_sources': [str(p.resolve()) for p in review_paths]}
    return None


def finish_update(output, current, original, candidate, evidence, reviews, repairs, accepted, failure=None):
    chosen = candidate if accepted else original
    bank = output / 'guide_state.json'
    write(bank, {'sections': chosen, 'evidence': evidence})
    guide = skill_handbook.render(chosen) if chosen else ''
    if not accepted:
        guide = current['skills']
        save_guide(output / 'audit_repair/rejected_SKILL.md', skill_handbook.render(candidate))
    save_guide(output / 'SKILL.md', guide)
    links = {}
    for section in chosen:
        for key in section['record_ids']:
            links.setdefault(key, []).append(section['id'])
    metadata = {'status': 'accepted' if accepted else 'skipped_review_limit',
        'accepted': accepted, 'repairs_attempted': repairs, 'max_repairs': MAX_REPAIRS,
        'reviews': reviews, 'evidence_links': links, 'sections': chosen,
        'guide_characters': len(guide), 'failure': failure,
        'on_exhaustion': 'retain previous guide and train-only evidence; continue next epoch'}
    write(output / 'guide_update.json', metadata)
    state = {**current, 'skills': guide, 'guide_state_path': str(bank.resolve())}
    write(output / 'audit_repair/outcome.json', {**metadata, 'output_state': state})
    write(output / 'repair_progress.json', {'stage': metadata['status'],
        'repair_index': repairs, 'max_repairs': MAX_REPAIRS})
    return state


async def evolve(layer, model, insights, output, current=None):
    if layer != 'L1':
        raise ValueError('Handbook evolution changes L1 only')
    previous = read(current['guide_state_path']) if current.get('guide_state_path') else {'sections': [], 'evidence': []}
    original = previous['sections']
    if original and skill_handbook.render(original) != current['skills']:
        raise ValueError('Stored guide sections differ from the active skill')
    if not original and current['skills']:
        raise ValueError('A nonempty handbook requires its structured section provenance')
    epoch = max((row['epoch'] for row in previous['evidence']), default=0) + 1
    if output.name != f'epoch{epoch:02d}':
        raise ValueError('Handbook epoch lineage changed')
    evidence = merge_experiences(previous['evidence'], insights, epoch)
    fresh = [row for row in evidence if row['epoch'] == epoch]
    contract = arms.system_prompt(include_initial_skill=not current.get('omit_initial_skill', False))
    cycle = output / 'audit_repair'
    checked_record(cycle / 'input.json', {'input_state': current,
        'evidence_sha256': fingerprint(evidence), 'max_repairs': MAX_REPAIRS})
    if (cycle / 'outcome.json').exists():
        return read(cycle / 'outcome.json')['output_state']
    candidate, reviews, issues = deepcopy(original), [], []
    repair_index = 0
    try:
        if not (cycle / 'seed.json').exists():
            seed = legacy_seed(output, original, evidence, fresh)
            if seed is None:
                sections, links = await edit_sections(model, original, evidence, fresh, contract,
                    cycle / 'initial_edit', [])
                seed = {'sections': sections, 'evidence_links': links, 'reviews': None, 'source': 'initial_edit'}
            write(cycle / 'seed.json', seed)
        seed = read(cycle / 'seed.json')
        candidate = seed['sections']
        for repair_index in range(MAX_REPAIRS + 1):
            directory = cycle / f'round{repair_index:02d}'
            if repair_index:
                write(output / 'repair_progress.json', {'stage': 'repair',
                    'repair_index': repair_index, 'max_repairs': MAX_REPAIRS})
                candidate, _ = await edit_sections(model, candidate, evidence, fresh, contract,
                    directory / 'edit', issues)
            checked_record(directory / 'candidate.json', {'sections': candidate})
            write(output / 'repair_progress.json', {'stage': 'review',
                'repair_index': repair_index, 'max_repairs': MAX_REPAIRS})
            if (directory / 'reviews.json').exists():
                reviews = read(directory / 'reviews.json')['reviews']
            elif repair_index == 0 and seed.get('reviews') is not None:
                reviews = seed['reviews']
            else:
                reviews = await audit_sections(model, candidate, fresh, contract, current['skills'],
                    directory / 'audit')
            if not reviews:
                raise ValueError('A guide requires a completed content review')
            for review in reviews:
                check_review(review)
            checked_record(directory / 'reviews.json', {'reviews': reviews})
            if all(row['consistent'] for row in reviews):
                return finish_update(output, current, original, candidate, evidence, reviews, repair_index, True)
            issues = list(dict.fromkeys(issue for row in reviews for issue in row['issues']))
    except ModelAttemptsExhausted as error:
        return finish_update(output, current, original, candidate, evidence, reviews,
            repair_index, False, error.details)
    return finish_update(output, current, original, candidate, evidence, reviews,
        MAX_REPAIRS, False, {'reason': 'content review still failed after three repairs'})
