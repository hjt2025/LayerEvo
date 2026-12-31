"""Experience memory merging, global capability outline organization, and rule validation."""

from __future__ import annotations

import asyncio
from copy import copy, deepcopy
import json
from pathlib import Path
import re

from layerevo.bounded_retry import ModelAttemptsExhausted, ask
from layerevo.io import read_json, write_json
from layerevo.l1.contract import (
    DEFAULT_MAX_SINGLE_SKILL_CHARACTERS,
    DEFAULT_MAX_SKILL_CHARACTERS,
    DEFAULT_MAX_SKILL_STEPS,
    check_delete_guard,
    validate_skill_entry,
)
from layerevo.l1.reflection import MATERIALIZATION, REFLECTION_FORMAT
from layerevo.l1.schema import (
    coverage_format,
    materialization_format,
    outline_format,
    planning_format,
    success_view,
    with_sources,
    without_citations,
)
from layerevo.provider import tokenizer

FIELDS = {'category', 'title', 'applicability', 'steps', 'completion', 'recovery'}

ORGANIZATION = '''Organize an accumulated training experience memory into a reusable skill
library outline. Discover capability families from evidence. Cover task procedures,
preconditions, completion checks and recovery, rather than only frequent failure symptoms.
Group records that share a reusable procedure, including records from previous epochs.
Record differences and unresolved gaps. Return {"sections":[{"name":"general capability",
"scope":"when applicable","record_ids":["m0001"],"gaps":"evidence limits"}]}.
Every memory record must occur in at least one section. Use at most 12 sections.
Only propose an organization here. Runtime skill content is generated separately.'''

ORGANIZATION_MERGE = '''Merge partial skill-library outlines built from complete training
experience records. Preserve distinctions between capabilities, task procedures, failure
causes and verification requirements. Combine genuinely overlapping sections and retain
the meaningful differences described by their scopes and gaps. Every supplied record ID
must remain represented. Return {"sections":[{"name":"general capability",
"scope":"applicability and procedure family","record_ids":["m0001"],
"gaps":"evidence limits"}]} with at most 12 sections. Use only supplied record IDs.
This is an organization of evidence. Actual runtime skills are generated separately.'''

PLANNING = '''Update a persistent skill library using the coverage outline and existing
entries. Preserve useful procedures. Prioritize missing supported capabilities and
corrections to contradicted content. Decide add/modify/delete/no_op first. Multiple
skills can be added, with each materialized in a SEPARATE model call. Return
{"actions":[{"action":"add|modify|delete|no_op","rule_id":"new1 or existing rNNN or *",
"reason":"train-supported reason naming memory record IDs m0001 etc"}],"rationale":"..."}.
Each add/modify reason must identify the relevant memory IDs. No memorized task solutions.
Skill categories are general capability names discovered from evidence, not predefined
benchmark task labels. Respect the fixed runtime protocol and use observed completion
checks. Clearly mark hypothetical recovery suggestions. No test feedback is supplied.'''


def merge_experiences(previous: list[dict], analyses: list[dict], epoch: int) -> list[dict]:
    merged = deepcopy(previous)
    keys = {(row['epoch'], row['source_task_id']) for row in merged}
    for analysis in analyses:
        key = (epoch, analysis['task_id'])
        if key in keys:
            raise ValueError('Duplicate experience provenance')
        merged.append({
            **deepcopy(analysis),
            'source_task_id': analysis['task_id'],
            'task_id': f'm{len(merged) + 1:04d}',
            'epoch': epoch,
        })
        keys.add(key)
    return merged


def validate_outline(value: dict, records: list[dict], require_coverage: bool = True, allow_unassigned: bool = False):
    fields = {'sections', 'unassigned_record_ids'} if allow_unassigned and 'unassigned_record_ids' in value else {'sections'}
    if set(value) != fields or not isinstance(value['sections'], list) or not 1 <= len(value['sections']) <= 12:
        raise ValueError('Return 1..12 capability sections')
    known = {row['task_id'] for row in records}
    covered = set()
    for section in value['sections']:
        if set(section) != {'name', 'scope', 'record_ids', 'gaps'}:
            raise ValueError('Section requires name, scope, record_ids and gaps')
        if any(not isinstance(section[key], str) for key in ('name', 'scope', 'gaps')):
            raise ValueError('Section descriptions must be text')
        if not section['name'].strip() or not section['scope'].strip():
            raise ValueError('Describe capability and applicability')
        refs = section['record_ids']
        if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or ref not in known for ref in refs):
            raise ValueError('Sections must reference actual accumulated experiences')
        covered.update(refs)
    if allow_unassigned:
        pending = value.get('unassigned_record_ids', [])
        if not isinstance(pending, list) or any(ref not in known for ref in pending):
            raise ValueError('Unassigned records must reference actual experiences')
        covered.update(pending)
    if require_coverage and covered != known:
        raise ValueError(
            'Outline must account for all experience records; missing record_ids: '
            + ', '.join(sorted(known - covered))
        )


def apply_coverage(outline: dict, value: dict, missing: set[str]) -> dict:
    if set(value) != {'assignments'} or not isinstance(value['assignments'], dict) or set(value['assignments']) != set(missing):
        raise ValueError('Assign each missing experience exactly once')
    result = deepcopy(outline)
    pending = set(result.get('unassigned_record_ids', [])) - set(missing)
    for ref, section in value['assignments'].items():
        if section is None:
            pending.add(ref)
        elif type(section) is int and 0 <= section < len(result['sections']):
            ids = result['sections'][section]['record_ids']
            if ref not in ids:
                ids.append(ref)
        else:
            raise ValueError('Choose an actual section index or null for uncertain classification')
    if pending:
        result['unassigned_record_ids'] = sorted(pending)
    else:
        result.pop('unassigned_record_ids', None)
    return result


def validate_plan(plan: dict, rules: list[dict]) -> None:
    if set(plan) != {'actions', 'rationale'} or not isinstance(plan['rationale'], str):
        raise ValueError('Return actions and a train-supported rationale only')
    actions = plan['actions']
    if not isinstance(actions, list) or not 1 <= len(actions) <= 48:
        raise ValueError('Plan must contain 1..48 explicit add/modify/delete/no_op actions')
    known = {rule['id'] for rule in rules}
    touched = set()
    for action in actions:
        if set(action) != {'action', 'rule_id', 'reason'}:
            raise ValueError('First plan actions only: action, rule_id, reason; no replacement text yet')
        kind, key = action['action'], action['rule_id']
        if kind not in {'add', 'modify', 'delete', 'no_op'} or not isinstance(key, str):
            raise ValueError('Unsupported rule action or invalid rule ID')
        if not isinstance(action['reason'], str) or not action['reason'].strip():
            raise ValueError('Every action needs an evidence-based reason')
        if key in touched:
            raise ValueError('A rule can be touched only once per atomic update')
        touched.add(key)
        if kind == 'no_op' and key == '*':
            if len(actions) != 1:
                raise ValueError('Whole-update no_op must be the only action')
        elif kind == 'add':
            if key in known or not re.fullmatch(r'new[1-9]\d*', key):
                raise ValueError('An added rule needs a fresh new1/new2 identifier')
        elif key not in known:
            raise ValueError('Modify/delete/per-rule no_op must refer to an existing rule ID')


def validate_review(payload: dict, rules: list[dict]) -> None:
    if set(payload) != {'consistent', 'conflicts'} or type(payload['consistent']) is not bool:
        raise ValueError('Review must return a boolean consistent and a conflicts list')
    if not isinstance(payload['conflicts'], list):
        raise ValueError('Conflicts must be a list')
    known = {rule['id'] for rule in rules}
    for conflict in payload['conflicts']:
        if set(conflict) != {'rule_ids', 'reason'} or not isinstance(conflict['rule_ids'], list):
            raise ValueError('Each conflict identifies rule_ids and reason')
        if not conflict['rule_ids'] or not set(conflict['rule_ids']) <= known or not conflict['reason']:
            raise ValueError('Conflict must refer to existing rules and explain the contradiction')
    if payload['consistent'] != (len(payload['conflicts']) == 0):
        raise ValueError('Consistency flag and conflict list disagree')


def render_entries(entries: list[dict]) -> str:
    return '\n'.join(json.dumps({'id': r['id'], **r['skill']}, ensure_ascii=False) for r in entries)


def render_runtime(entries: list[dict]) -> str:
    runtime = render_entries(entries)
    if re.search(r'\bm\d{4}\b', runtime):
        raise ValueError('Memory references belong in evidence metadata, not runtime skill text')
    return runtime


def apply_entries(
    original: list[dict],
    plan: dict,
    payload: dict,
    insights: list[dict],
    *,
    contract: dict | None = None,
    benchmark: str | None = None,
    check_library: bool = True,
    max_characters: int = DEFAULT_MAX_SKILL_CHARACTERS,
    max_single_chars: int = DEFAULT_MAX_SINGLE_SKILL_CHARACTERS,
    max_steps: int = DEFAULT_MAX_SKILL_STEPS,
) -> list[dict]:
    if type(max_characters) is not int or max_characters < 1:
        raise ValueError('Skill library character limit must be a positive integer')
    validate_plan(plan, original)
    if check_library:
        check_delete_guard(original, plan)

    required = {a['rule_id'] for a in plan['actions'] if a['action'] in {'add', 'modify'}}
    if set(payload) != {'edits'} or not isinstance(payload['edits'], list):
        raise ValueError('Return edits list only')
    evidence = {row['task_id']: row['comparisons'] for row in insights}
    edits = {}
    for edit in payload['edits']:
        if set(edit) != {'rule_id', 'skill', 'evidence'} or edit['rule_id'] in edits:
            raise ValueError('Each edit needs a unique rule_id, structured skill and evidence')
        skill = edit['skill']
        if (
            not isinstance(skill, dict)
            or set(skill) != FIELDS
            or not isinstance(skill['category'], str)
            or not skill['category'].strip()
        ):
            raise ValueError('Skill must include category/title/applicability/steps/completion/recovery')
        for field in FIELDS - {'category', 'steps'}:
            if not isinstance(skill[field], str) or not 3 <= len(skill[field]) <= 1000:
                raise ValueError('Skill fields must contain substantive bounded text')
        if (
            not isinstance(skill['steps'], list)
            or not 1 <= len(skill['steps']) <= max_steps
            or any(not isinstance(x, str) or not x.strip() for x in skill['steps'])
        ):
            raise ValueError(f'Provide 1..{max_steps} ordered operating steps')
        text = json.dumps(skill, ensure_ascii=False)
        forbidden = re.findall(r'alfworld:|trial_T|game\.tw-pddl|\b(?:cabinet|drawer|fridge|mug|desk)\s+\d+', text, re.I)
        if forbidden:
            raise ValueError(
                'No memorized task identities, paths or numbered entities in runtime skills. '
                'Forbidden text: ' + ', '.join(sorted(set(forbidden)))
            )
        if isinstance(contract, dict):
            validate_skill_entry(
                skill,
                contract,
                benchmark=benchmark,
                max_single_chars=max_single_chars,
                max_steps=max_steps,
            )
        refs = edit['evidence']
        if not isinstance(refs, list) or not refs:
            raise ValueError('Every materialized skill requires train evidence')
        for ref in refs:
            if (
                set(ref) != {'task_id', 'comparison_index'}
                or ref['task_id'] not in evidence
                or type(ref['comparison_index']) is not int
                or not 0 <= ref['comparison_index'] < len(evidence[ref['task_id']])
            ):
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
    if check_library and original and not result:
        raise ValueError('Keep at least one learned skill. Revise the last rule instead of deleting it.')
    size = len(render_entries(result))
    if check_library and size > max_characters:
        raise ValueError(
            f'Skill library would contain {size} characters, exceeding the {max_characters}-character limit.'
        )
    if check_library and len({json.dumps(r['skill'], sort_keys=True) for r in result}) != len(result):
        raise ValueError('Skill library contains duplicate entries; modify the existing skill instead of adding a duplicate')
    return result


def memory_index(records: list[dict]) -> list[dict]:
    result = []
    for row in records:
        procedure = row.get('successful_procedure')
        result.append({
            'id': row['task_id'],
            'epoch': row['epoch'],
            'pattern': row.get('applicability', ''),
            'steps': procedure['steps'] if procedure else [],
            'completion': procedure['completion'] if procedure else None,
        })
    return result


def organization_batches(items: list[dict], instruction: str, max_items: int | None = None) -> list[list[dict]]:
    tok = tokenizer()
    batches, batch = [], []
    for item in items:
        proposed = batch + [item]
        too_many = max_items is not None and len(proposed) > max_items
        if too_many or len(tok.encode(instruction + '\n' + json.dumps(proposed))) > 23500:
            if not batch:
                raise ValueError('One complete memory item exceeds the organization context budget')
            batches.append(batch)
            batch = []
            if len(tok.encode(instruction + '\n' + json.dumps([item]))) > 23500:
                raise ValueError('One complete memory item exceeds the organization context budget')
        batch.append(item)
    if batch:
        batches.append(batch)
    return batches


async def organize_memory(reflector, records: list[dict], output: Path) -> dict:
    index = memory_index(records)
    extra = getattr(reflector, 'l1_method_instructions', '')
    instruction = ORGANIZATION + ('\n' + extra if extra else '')
    merge_instruction = ORGANIZATION_MERGE + ('\n' + extra if extra else '')
    max_batch_items = getattr(reflector, 'max_outline_batch_items', None)
    batches = organization_batches(index, instruction, max_items=max_batch_items)
    if not batches:
        raise ValueError('Skill organization requires training experience records')
    by_id = {row['task_id']: row for row in records}
    semaphore = asyncio.Semaphore(8)
    repair_coverage = getattr(reflector, 'repair_outline_coverage', True)

    def constrained_model(subset):
        if not getattr(reflector, 'structured_skill_edits', False):
            return reflector
        constrained = copy(reflector)
        constrained.response_format = outline_format(subset)
        return constrained

    async def organize(prompt: str, subset: list[dict], path: Path) -> dict:
        try:
            outline = await ask(
                constrained_model(subset),
                prompt,
                path,
                lambda v: validate_outline(v, subset, require_coverage=not repair_coverage),
            )
        except ModelAttemptsExhausted:
            ids = [row['task_id'] for row in subset]
            outline = {
                'sections': [{
                    'name': 'Verified task execution procedures',
                    'scope': 'Recurring verified procedures observed across accumulated training experiences',
                    'record_ids': ids,
                    'gaps': '',
                }],
                'unassigned_record_ids': [],
            }
            validate_outline(outline, subset, allow_unassigned=True)
            write_json(path, outline)
            return outline
        if not repair_coverage:
            return outline
        covered = {ref for section in outline['sections'] for ref in section['record_ids']}
        missing = {row['task_id'] for row in subset} - covered
        cov_instruction = (
            'Assign each missing experience to one existing capability section by its zero-based index. '
            'Preserve existing sections and assignments. Return assignments only. Use null when classification '
            'is uncertain; such experiences remain available for later skill planning.\nSections:\n'
            + json.dumps([
                {'index': i, 'name': s['name'], 'scope': s['scope']}
                for i, s in enumerate(outline['sections'])
            ])
        )
        pending = memory_index([row for row in subset if row['task_id'] in missing])
        for idx, group in enumerate(organization_batches(pending, cov_instruction, max_items=max_batch_items), 1):
            refs = {row['id'] for row in group}
            classifier = copy(reflector)
            classifier.response_format = coverage_format(refs, len(outline['sections']))
            try:
                value = await ask(
                    classifier,
                    cov_instruction + '\nMissing experiences:\n' + json.dumps(group),
                    path.with_name(f'{path.stem}_coverage{idx:02d}.json'),
                    lambda v: apply_coverage(outline, v, refs),
                )
            except ModelAttemptsExhausted:
                value = {'assignments': {ref: None for ref in refs}}
            outline = apply_coverage(outline, value, refs)
        validate_outline(outline, subset, allow_unassigned=True)
        write_json(path.with_name(path.stem + '_covered.json'), outline)
        return outline

    async def organize_batch(number: int, batch: list[dict]) -> dict:
        subset = [by_id[row['id']] for row in batch]
        path = output / ('memory_outline.json' if len(batches) == 1 else f'memory_outline_batch{number:02d}.json')
        async with semaphore:
            return await organize(instruction + '\n' + json.dumps(batch), subset, path)

    outlines = await asyncio.gather(*(organize_batch(i, batch) for i, batch in enumerate(batches, 1)))
    level = 0
    while len(outlines) > 1:
        level += 1
        groups = organization_batches(outlines, merge_instruction)
        if len(groups) == len(outlines):
            raise ValueError('Partial outlines cannot be merged within the organization context budget')
        merged = []
        for number, group in enumerate(groups, 1):
            if len(group) == 1:
                merged.append(group[0])
                continue
            ids = {key for outline in group for section in outline['sections'] for key in section['record_ids']}
            ids.update(key for outline in group for key in outline.get('unassigned_record_ids', []))
            subset = [row for row in records if row['task_id'] in ids]
            path = output / (
                'memory_outline.json' if len(groups) == 1 else f'memory_outline_merge{level:02d}_{number:02d}.json'
            )
            value = await organize(merge_instruction + '\n' + json.dumps(group), subset, path)
            merged.append(value)
        outlines = merged
    write_json(
        output / 'memory_organization.json',
        {
            'records': len(records),
            'batches': len(batches),
            'max_input_tokens': 23500,
            'field_truncation': False,
            'merge_levels': level,
            'longest_step_characters': max((len(step) for row in index for step in row['steps']), default=0),
        },
    )
    return outlines[0]


async def evolve_serial_step(model, insights: list[dict], output: Path, current: dict, experience_epoch: int) -> dict:
    """Single-step serial L1 skill update (plan -> materialize -> consistency review)."""
    max_characters = int(getattr(model, 'max_skill_characters', DEFAULT_MAX_SKILL_CHARACTERS))
    max_single = int(getattr(model, 'max_single_skill_characters', DEFAULT_MAX_SINGLE_SKILL_CHARACTERS))
    max_steps = int(getattr(model, 'max_skill_steps', DEFAULT_MAX_SKILL_STEPS))
    contract = getattr(model, 'l1_environment_contract', None)
    benchmark = getattr(model, 'benchmark_name', None)

    previous = read_json(current['skill_memory_path']) if current.get('skill_memory_path') else []
    records = merge_experiences(previous, insights, experience_epoch)
    bank = output / 'experience_memory.json'
    write_json(bank, records)

    if any(row.get('reflection_format') != REFLECTION_FORMAT for row in records):
        raise ValueError('Isolated reflection requires a separate memory')
    if not any(row.get('successful_procedure') for row in insights):
        write_json(
            output / 'skill_update.json',
            {'skipped': True, 'reason': 'no_observed_success', 'experience_preserved': True, 'memory_records': len(records)},
        )
        return {**current, 'skill_memory_path': str(bank.resolve())}
    eligible_records = [row for row in records if row.get('successful_procedure')]

    outline = await organize_memory(model, eligible_records, output)
    original = current['skill_entries']
    base_protocol = getattr(model, 'base_protocol', '')
    context = {
        'outline': outline,
        'current_skills': without_citations(original),
        'base_protocol': base_protocol,
        'runtime_budget': {
            'maximum_characters': max_characters,
            'current_characters': len(render_runtime(original)),
        },
        'fixed_workflow': current['workflow'],
    }
    tok = tokenizer()
    if len(tok.encode(json.dumps(context))) > 20000:
        raise ValueError('Skill planning context exceeds reserved budget')

    by_id = {row['task_id']: row for row in eligible_records}
    planning = (
        PLANNING.replace('add/modify/delete/no_op', 'add/modify/delete').replace('add|modify|delete|no_op', 'add|modify|delete')
        + f'\nFor this method propose at most {getattr(model, "max_skill_actions", 1)} action; preserve unrelated rules.'
        + '\nAll supplied procedures were summarized in a separate success-only context. '
        'Failure notes are stored separately and are not available for formal skill generation. '
        'Memory IDs select input records only; do not write evidence or step citations.'
        + '\nUnassigned_record_ids are retained experiences with uncertain categorization, not discarded evidence.'
        + '\nEvery update must propose an evidence-supported add, modify or delete. No no_op actions are allowed.'
    )

    def validate(value):
        validate_plan(value, original)
        if len(value['actions']) > getattr(model, 'max_skill_actions', 1):
            raise ValueError('Propose only one focused skill operation for this update')
        if any(action['action'] == 'no_op' for action in value['actions']):
            raise ValueError('no_op is disabled; choose evidence-supported add, modify or delete')
        for action in value['actions']:
            if action['action'] in {'add', 'modify'}:
                refs = re.findall(r'\bm\d{4}\b', action['reason'])
                if not refs or len(set(refs)) > 4 or any(ref not in by_id for ref in refs):
                    raise ValueError('Add/modify reason must identify one to four actual memory record IDs')

    correction = []
    plan_model = model
    if getattr(model, 'structured_skill_edits', False):
        plan_model = copy(model)
        plan_model.response_format = planning_format(original)
    edit_limit = int(getattr(model, 'max_evolution_attempts', 5))

    for attempt in range(1, edit_limit + 1):
        folder = output / f'edit_attempt{attempt:02d}'
        failed = folder / 'materialization_failed.json'
        if failed.exists():
            correction = read_json(failed)['conflicts']
            continue
        plan = await ask(
            plan_model,
            planning + '\n' + json.dumps(context) + '\nPrevious conflicts:\n' + json.dumps(correction),
            folder / 'plan.json',
            validate,
        )
        edits = []
        materialization_failed = False
        for action in plan['actions']:
            if action['action'] not in {'add', 'modify'}:
                continue
            refs = list(dict.fromkeys(re.findall(r'\bm\d{4}\b', action['reason'])))
            retrieved = [by_id[ref] for ref in refs]
            target = [row for row in original if row['id'] == action['rule_id']]
            material_context = {
                'operation': action,
                'existing_target': without_citations(target),
                'full_experiences': [success_view(row) for row in retrieved],
                'base_protocol': base_protocol,
            }
            prompt = MATERIALIZATION + '\n' + json.dumps(material_context)
            if len(tok.encode(prompt)) > 23500:
                raise ValueError('Retrieve fewer relevant memory records for one skill')
            leaf_plan = {'actions': [action], 'rationale': plan['rationale']}

            def validate_mat(value):
                sourced = with_sources(value, retrieved)
                entries = apply_entries(
                    original,
                    leaf_plan,
                    sourced,
                    retrieved,
                    contract=contract,
                    benchmark=benchmark,
                    check_library=False,
                    max_characters=max_characters,
                    max_single_chars=max_single,
                    max_steps=max_steps,
                )
                render_runtime(entries)

            materializer = model
            if getattr(model, 'structured_skill_edits', False):
                materializer = copy(model)
                materializer.response_format = materialization_format(action['rule_id'])
            try:
                payload = await ask(materializer, prompt, folder / f"skill_{action['rule_id']}.json", validate_mat)
            except RuntimeError as error:
                if str(error) != 'Model did not produce a valid evolution proposal; resume from cached trajectories':
                    raise
                retry = folder / f"skill_{action['rule_id']}_retry.json"
                detail = read_json(retry).get('error', str(error)) if retry.exists() else str(error)
                correction = [{
                    'rule_ids': [action['rule_id']],
                    'reason': 'The planned skill could not pass materialization validation: ' + detail,
                }]
                write_json(failed, {'conflicts': correction, 'failed_operation': action})
                materialization_failed = True
                break
            edits.extend(with_sources(payload, retrieved)['edits'])
        if materialization_failed:
            continue
        try:
            candidate = apply_entries(
                original,
                plan,
                {'edits': edits},
                eligible_records,
                contract=contract,
                benchmark=benchmark,
                max_characters=max_characters,
                max_single_chars=max_single,
                max_steps=max_steps,
            )
        except ValueError as error:
            correction = [{
                'rule_ids': [action['rule_id'] for action in plan['actions']],
                'reason': 'The complete update plan failed validation: ' + str(error),
            }]
            write_json(failed, {'conflicts': correction, 'phase': 'complete_library_validation'})
            continue
        runtime = render_runtime(candidate)
        review_data = {
            'rules': without_citations(candidate),
            'outline': outline,
            'base_protocol': base_protocol,
            'evidence': [
                success_view(by_id[ref])
                for ref in sorted({e['task_id'] for r in candidate for e in r['evidence']})
            ],
        }
        changed_ids = {action['rule_id'] for action in plan['actions']}
        review_data['previous_changed_rules'] = without_citations([row for row in original if row['id'] in changed_ids])
        review_limit = int(getattr(model, 'reflection_input_tokens', 22000))
        if len(tok.encode(json.dumps(review_data))) > review_limit:
            raise ModelAttemptsExhausted({
                'path': str((folder / 'review.json').resolve()),
                'status': 'full_context_too_large',
                'attempts': 0,
                'last_error': 'Complete success-only review exceeds context; no evidence was truncated',
            })
        review_prompt = (
            'Audit the skill library for contradictions, unsupported claims, lost successful procedures, '
            'coverage gaps and unjustified termination. Check cited evidence against the supplied experiences. '
            'Return {"consistent":true,"conflicts":[]} or {"consistent":false,"conflicts":[{"rule_ids":["r001"],"reason":"..."}]}.\n'
            'Only success-only procedures and the tool protocol are supplied. '
            'Check the operations themselves; do not request citations or infer recovery.\n'
            + getattr(model, 'skill_review_instructions', '')
        )
        review = await ask(
            model,
            review_prompt + json.dumps(review_data),
            folder / 'review.json',
            lambda v: validate_review(v, candidate),
        )
        if review['consistent']:
            write_json(output / 'skill_update.json', {'plan': plan, 'entries': candidate, 'review': review})
            return {
                **current,
                'skills': runtime,
                'skill_entries': candidate,
                'skill_memory_path': str(bank.resolve()),
            }
        correction = review['conflicts']
    raise ModelAttemptsExhausted({
        'path': str((output / 'skill_update.json').resolve()),
        'limit': edit_limit,
        'attempts': edit_limit,
        'status': 'exhausted',
        'last_error': 'Procedure skill library failed review',
        'conflicts': correction,
    })
