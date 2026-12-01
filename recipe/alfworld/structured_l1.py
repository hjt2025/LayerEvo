"""Paired within-task evidence and structured, incrementally edited L1 skills."""

import asyncio
from copy import deepcopy
import json
import re

from layerevo.evolution.skill_design import SKILL_DESIGN
from recipe.alfworld import arms
from recipe.agent_benchmarks.run_suite import ask, write
from recipe.agent_benchmarks.officeqa_l1_rules import validate_plan, validate_review

CATEGORIES = ['search', 'pick_place', 'transform', 'counting', 'light', 'recovery']
FIELDS = {'category', 'title', 'applicability', 'steps', 'completion', 'recovery'}


def validate_contrasts(value, records):
    if set(value) != {'diagnosis', 'reusable_rules', 'comparisons'} or not isinstance(value['diagnosis'], str):
        raise ValueError('Return diagnosis, reusable_rules and comparisons')
    if not isinstance(value['reusable_rules'], list) or any(not isinstance(x, str) for x in value['reusable_rules']):
        raise ValueError('reusable_rules must be strings')
    comparisons = value['comparisons']
    if not isinstance(comparisons, list) or not 1 <= len(comparisons) <= 4:
        raise ValueError('Return 1..4 evidence comparisons')
    by_sample = {row['sample']: row for row in records}
    mixed = any(row['passed'] for row in records) and any(not row['passed'] for row in records)
    for item in comparisons:
        if set(item) != {'success_sample', 'failure_sample', 'success_step', 'failure_step', 'difference', 'lesson'}:
            raise ValueError('Return sample IDs, step IDs, observed difference and lesson')
        for kind, passed in [('success', True), ('failure', False)]:
            sample, step = item[kind + '_sample'], item[kind + '_step']
            if sample is None:
                if step is not None or mixed or any(r['passed'] == passed for r in records):
                    raise ValueError('A present outcome cannot be omitted')
            elif (type(sample) is not int or sample not in by_sample or by_sample[sample]['passed'] != passed
                  or type(step) is not int or not 1 <= step <= len(by_sample[sample]['steps'])):
                raise ValueError('Evidence must cite a real step with the correct outcome')
        if any(not isinstance(item[k], str) or not item[k].strip() for k in ('difference', 'lesson')):
            raise ValueError('Explain observed difference and bounded lesson')


async def analyses(reflector, phase, output):
    groups = arms.training_evidence(phase)
    semaphore = asyncio.Semaphore(8)
    async def one(task_id, records):
        limit = 360
        while True:
            evidence = [{**row, 'steps': [{'step': i, 'action': s['action'][:limit],
                          'observation': s['observation'][:limit]} for i, s in enumerate(row['steps'], 1)]}
                        for row in records]
            prompt = ('Compare the eight TRAIN trajectories of the SAME task. If both outcomes exist, '
                'pair a successful sample with a failed sample and identify concrete divergent actions, '
                'observations and preconditions. Successful behavior is evidence to preserve. If all '
                'succeed, derive supported operating conditions and use null for failure sample/step. '
                'If all fail, report observed failures, use null for success sample/step and explicitly '
                'mark any proposed remedy as unverified. Do not invent a successful alternative. '
                'Prefer reusable procedures over generic reminders to avoid loops. Extract applicability, '
                'ordered steps, completion evidence and recovery. Distinguish a no-effect action from '
                'proof that the task is impossible. Return {"diagnosis":"...","reusable_rules":["..."],'
                '"comparisons":[{"success_sample":1,"failure_sample":2,"success_step":5,"failure_step":4,'
                '"difference":"observed divergence","lesson":"bounded reusable procedure"}]}. '
                'Express supported reusable_rules as ordered procedures with prerequisites, progress '
                'state, observable completion and recovery. Step numbers are one-based. No test data '
                'are supplied.\n' + SKILL_DESIGN + '\n' + json.dumps(evidence))
            if len(arms.tokenizer().encode(prompt)) <= 23500:
                break
            limit //= 2
            if limit < 24:
                raise ValueError('Cannot fit complete paired evidence')
        async with semaphore:
            value = await ask(reflector, prompt, output / f'{task_id.replace(":", "_")}.json',
                              lambda v: validate_contrasts(v, records))
        return {'task_id': task_id, **value}
    return await asyncio.gather(*(one(task, rows) for task, rows in groups.items()))


def validate_skill_plan(plan, original):
    validate_plan(plan, original)
    if sum(a['action'] in {'add', 'modify'} for a in plan['actions']) > 3:
        raise ValueError('At most three structured materializations fit the per-call output budget')


def validate_skill_review(value, entries):
    validate_review(value, entries + [{'id': '*'}])


def apply_entries(original, plan, payload, insights, generic=False, check_library=True, max_characters=12000):
    if type(max_characters) is not int or max_characters < 1:
        raise ValueError('Skill library character limit must be a positive integer')
    if generic:
        validate_plan(plan, original)
    else:
        validate_skill_plan(plan, original)
    required = {a['rule_id'] for a in plan['actions'] if a['action'] in {'add', 'modify'}}
    if set(payload) != {'edits'} or not isinstance(payload['edits'], list):
        raise ValueError('Return edits list only')
    evidence = {row['task_id']: row['comparisons'] for row in insights}
    edits = {}
    for edit in payload['edits']:
        if set(edit) != {'rule_id', 'skill', 'evidence'} or edit['rule_id'] in edits:
            raise ValueError('Each edit needs a unique rule_id, structured skill and evidence')
        skill = edit['skill']
        if not isinstance(skill, dict) or set(skill) != FIELDS or not isinstance(skill['category'], str) or not skill['category'].strip() or (not generic and skill['category'] not in CATEGORIES):
            raise ValueError('Skill must include category/title/applicability/steps/completion/recovery')
        for field in FIELDS - {'category', 'steps'}:
            if not isinstance(skill[field], str) or not 3 <= len(skill[field]) <= 1000:
                raise ValueError('Skill fields must contain substantive bounded text')
        if not isinstance(skill['steps'], list) or not 1 <= len(skill['steps']) <= 8 or any(not isinstance(x, str) or not x.strip() for x in skill['steps']):
            raise ValueError('Provide 1..8 ordered operating steps')
        text = json.dumps(skill)
        if len(text) > 3000:
            raise ValueError(f'Skill JSON is {len(text)} characters; the limit is 3000. '
                             'Shorten wording while retaining the ordered procedure and required fields.')
        forbidden = re.findall(r'alfworld:|trial_T|game\.tw-pddl|\b(?:cabinet|drawer|fridge|mug|desk)\s+\d+', text, re.I)
        if forbidden:
            raise ValueError('No memorized task identities, paths or numbered entities in runtime skills. '
                             'Forbidden text: ' + ', '.join(sorted(set(forbidden)))
                             + '. Replace each concrete instance with an observed role variable such as '
                             '<source> or <destination>; do not assign a fixed entity number. '
                             'Keep the original procedure and evidence metadata.')
        refs = edit['evidence']
        if not isinstance(refs, list) or not refs:
            raise ValueError('Every materialized skill requires train evidence')
        for ref in refs:
            if (set(ref) != {'task_id', 'comparison_index'} or ref['task_id'] not in evidence
                    or type(ref['comparison_index']) is not int
                    or not 0 <= ref['comparison_index'] < len(evidence[ref['task_id']])):
                raise ValueError('Evidence must point to an actual training comparison')
        edits[edit['rule_id']] = {'skill': deepcopy(skill), 'evidence': deepcopy(refs)}
    if set(edits) != required:
        raise ValueError('Materialize exactly the planned add/modify operations')
    actions = {a['rule_id']: a['action'] for a in plan['actions']}
    result = [{**entry, **edits.get(entry['id'], {})} for entry in original if actions.get(entry['id']) != 'delete']
    next_id = max((int(entry['id'][1:]) for entry in original), default=0) + 1
    for action in plan['actions']:
        if action['action'] == 'add':
            result.append({'id': f'r{next_id:03d}', **edits[action['rule_id']]})
            next_id += 1
    size = len(render(result))
    if check_library and size > max_characters:
        raise ValueError(f'Skill library would contain {size} characters, exceeding the {max_characters}-character limit. '
                         'Shorten the proposed skill or replan a modification, merge or deletion of existing entries.')
    if check_library and len({json.dumps(r['skill'], sort_keys=True) for r in result}) != len(result):
        raise ValueError('Skill library contains duplicate entries; modify the existing skill instead of adding a duplicate')
    return result


def render(entries):
    return '\n'.join(json.dumps({'id': r['id'], **r['skill']}, ensure_ascii=False) for r in entries)


async def evolve(layer, reflector, insights, output, current=None):
    if layer != 'L1':
        raise ValueError('Structured skills change L1 only')
    original = current.get('skill_entries', [])
    contract = arms.system_prompt(include_initial_skill=not current.get('omit_initial_skill', False))
    limit = 240
    while True:
        compact = [{'task_id': row['task_id'], 'diagnosis': row['diagnosis'][:limit * 2],
                    'reusable_rules': [rule[:limit * 2] for rule in row.get('reusable_rules', [])],
                    'comparisons': [{**item, 'difference': item['difference'][:limit], 'lesson': item['lesson'][:limit]}
                                    for item in row['comparisons']]} for row in insights]
        context = {'current_entries': original, 'train_comparisons': compact, 'base_protocol': contract,
                   'fixed_workflow': current['workflow'], 'categories': CATEGORIES,
                   'skill_design_standard': SKILL_DESIGN}
        if len(arms.tokenizer().encode(json.dumps(context))) <= 19000:
            break
        limit //= 2
        if limit < 24:
            raise ValueError('Cannot retain all comparison references within synthesis context')
    correction = []
    for attempt in range(1, 9):
        folder = output / f'edit_attempt{attempt:02d}'
        prompt = ('Update L1 as a persistent library of structured skills, using same-task success/failure '
            'comparisons. Plan add/modify/delete/no_op operations first. At most three add/modify operations per epoch fit the output budget. Preserve useful existing skills. '
            'Cover search, acquisition/placement, transformations, counting, light tasks and recovery '
            'when supported. Every skill needs applicability, ordered steps, completion conditions '
            'and recovery. Avoid replacing the library with a generic anti-loop slogan. A failed '
            'action alone does not justify terminating the task or declaring every action invalid. '
            'Use only observed training evidence. Return {"actions":[{"action":"add|modify|delete|no_op",'
            '"rule_id":"new1 for add, existing rNNN for other operations, * for sole no_op",'
            '"reason":"cite training evidence"}],"rationale":"..."}.\n' + json.dumps(context)
            + '\nPrevious review conflicts:\n' + json.dumps(correction))
        if len(arms.tokenizer().encode(prompt)) > 23500:
            raise ValueError('Structured skill synthesis context exceeds reserved budget')
        plan = await ask(reflector, prompt, folder / 'plan.json', lambda v: validate_skill_plan(v, original))
        payload = {'edits': []}
        if any(a['action'] in {'add', 'modify'} for a in plan['actions']):
            payload = await ask(reflector, 'Materialize the planned add/modify skills. Return {"edits":['
                '{"rule_id":"new1","skill":{"category":"search","title":"...","applicability":"...",'
                '"steps":["..."],"completion":"...","recovery":"..."},'
                '"evidence":[{"task_id":"training ID from evidence","comparison_index":0}]}]}. '
                'Evidence indices are zero-based. Task IDs appear only in evidence metadata. Runtime '
                'skill content must generalize over entity names from observations.\n'
                + json.dumps({'plan': plan, **context}), folder / 'edits.json',
                lambda v: apply_entries(original, plan, v, insights))
        candidate = apply_entries(original, plan, payload, insights)
        review = await ask(reflector, 'Audit structured skills against cited training evidence and the '
            'base protocol and skill design standard. Check procedural completeness within each '
            'claimed scope, goal-based completion, actionable recovery and coverage of supported '
            'successful procedures. Evaluate no_op against the actual library contents and evidence. '
            'Use rule_ids ["*"] for library-wide coverage gaps, including an empty library justified '
            'by invented claims about existing skills. Reject contradictory preconditions, unsupported success claims, premature '
            'termination rules and blanket declarations that no action is valid. Inspect applicability, '
            'ordered steps, completion tests and recovery. Return {"consistent":true,"conflicts":[]} '
            'or {"consistent":false,"conflicts":[{"rule_ids":["r001"],"reason":"..."}]}.\n'
            + json.dumps({'rules': candidate, 'train_comparisons': compact, 'base_protocol': contract,
                          'skill_design_standard': SKILL_DESIGN}),
            folder / 'review.json', lambda v: validate_skill_review(v, candidate))
        if review['consistent']:
            write(output / 'skill_update.json', {'plan': plan, 'edits': payload, 'entries': candidate, 'review': review})
            return {**current, 'skills': render(candidate), 'skill_entries': candidate}
        correction = review['conflicts']
    raise RuntimeError('Structured skill update failed evidence/consistency review')
