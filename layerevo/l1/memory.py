"""Experience memory merging, global capability outline organization, and rule validation."""

from __future__ import annotations

import asyncio
from copy import copy, deepcopy
import json
from pathlib import Path

from layerevo.bounded_retry import ModelAttemptsExhausted, ask
from layerevo.io import write_json
from layerevo.l1.schema import coverage_format, outline_format
from layerevo.provider import tokenizer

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


def render_entries(entries: list[dict]) -> str:
    return '\n'.join(json.dumps({'id': r['id'], **r['skill']}, ensure_ascii=False) for r in entries)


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
