"""Coarse epoch-level adaptation of SkillOpt's document-edit optimizer."""

import asyncio
from copy import copy
import json
import re

from recipe.alfworld import arms
from recipe.alfworld.upstream.skillopt_skill import apply_patch_with_report as official_apply_patch
from recipe.agent_benchmarks.run_suite import ask, read, write

UPSTREAM_REVISION = 'e2edfa9721ce41c98e50fa129da87cf1f53c2f7f'
START = '<!-- SLOW_UPDATE_START -->'
END = '<!-- SLOW_UPDATE_END -->'
EDIT_BUDGET = 3


def merge_reflector(reflector, refs, input_tokens=0):
    available = 32768 - input_tokens - 2048
    if available < 8192:
        raise ValueError('Skill edit merge input leaves insufficient context for a complete JSON output')
    if reflector is None:
        return None
    model = copy(reflector)
    model.max_tokens = min(max(model.max_tokens, 16384), available)
    model.response_format = {'type': 'json_schema', 'json_schema': {'name': 'merged_skill_edits',
        'strict': True, 'schema': {'type': 'object', 'additionalProperties': False,
        'required': ['reasoning', 'edits'], 'properties': {
            'reasoning': {'type': 'string'},
            'edits': {'type': 'array', 'maxItems': 12 if refs else 0, 'items': {
                'type': 'object', 'additionalProperties': False,
                'required': ['op', 'target', 'content', 'support'], 'properties': {
                    'op': {'type': 'string', 'enum': ['append', 'insert_after', 'replace', 'delete']},
                    'target': {'type': 'string'}, 'content': {'type': 'string'},
                    'support': {'type': 'array', 'minItems': 1,
                                'items': {'type': 'string', 'enum': sorted(refs) or ['no-valid-evidence']}}}}}}}}}
    return model


def split_guidance(text):
    if START not in text and END not in text:
        return text, ''
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
        raise ValueError('Malformed protected guidance')
    body, tail = text.split(START)
    guidance, rest = tail.split(END)
    if rest.strip():
        raise ValueError('Protected guidance must be the final section')
    return body.rstrip(), guidance.strip()


def apply_patch(text, edits):
    if not isinstance(edits, list) or len(edits) > EDIT_BUDGET:
        raise ValueError('At most three document edits per epoch')
    cleaned = []
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {'op', 'target', 'content', 'support'}:
            raise ValueError('Edit needs op, target, content and support')
        op, target, content = edit['op'], edit['target'], edit['content']
        if op not in {'append', 'insert_after', 'replace', 'delete'} or not isinstance(target, str) or not isinstance(content, str):
            raise ValueError('Unsupported document operation')
        content = content.replace('\\\\n', '\n').replace('\\n', '\n')
        content = re.sub(r'(?im)^[ \t]*(?:\*\*)?Support(?:\*\*)?[ \t]*:[^\n]*(?:\n|$)', '', content)
        cleaned.append({**edit, 'content': content})
    candidate, _ = official_apply_patch(text, {'edits': cleaned})
    body, guidance = split_guidance(candidate)
    if len(body) > 12000 or len(guidance) > 2000 or re.search(r'alfworld:|trial_T|game\.tw-pddl|\bt\d{4}\b|\b(?:cabinet|drawer|fridge|mug|desk)\s+\d+', body + '\n' + guidance, re.I):
        raise ValueError('Skill document is too large or contains task-specific identities')
    return candidate.strip()


def validate_pool(value, allowed):
    if not isinstance(value, dict) or set(value) != {'reasoning', 'edits'} or not isinstance(value['reasoning'], str) or not isinstance(value['edits'], list):
        raise ValueError('Return reasoning and edits')
    if len(value['edits']) > 12:
        raise ValueError('Keep merge pools bounded')
    for edit in value['edits']:
        if not isinstance(edit, dict) or set(edit) != {'op', 'target', 'content', 'support'}:
            raise ValueError('Use the document edit schema')
        if edit['op'] not in {'append', 'insert_after', 'replace', 'delete'} or any(not isinstance(edit[k], str) for k in ['target', 'content']):
            raise ValueError('Invalid document edit')
        if len(edit['target']) > 12000 or len(edit['content']) > 4000:
            raise ValueError('Keep individual edits bounded')
        refs = edit['support']
        if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) for ref in refs) or len(set(refs)) != len(refs) or any(ref not in allowed for ref in refs):
            raise ValueError('Support must identify actual training trajectories')


def edit_applicability(skill, edits):
    checks = []
    for index, edit in enumerate(edits):
        changed = False
        try:
            changed = apply_patch(skill, [edit]) != skill.strip()
            reason = ''
        except ValueError as error:
            reason = str(error)
        checks.append({'index': index, 'applicable_alone': not reason, 'changes_document': changed, 'reason': reason})
    return checks


def public_records(phase):
    groups = arms.training_evidence(phase)
    rows = []
    # Interleave tasks so each minibatch can expose cross-task common patterns.
    for sample in range(1, 9):
        for task_id, attempts in sorted(groups.items()):
            row = next(r for r in attempts if r['sample'] == sample)
            observation = read(phase / 'tasks' / task_id.replace(':', '_') / f'sample{sample:02d}/initial_observation.json')
            rows.append({'id': f't{len(rows) + 1:04d}', 'task_id': task_id,
                         'task': observation.get('native_observation', observation['observation']), **row})
    return rows


async def analyses(reflector, phase, output):
    rows = public_records(phase)
    write(output / 'source_records.json', rows)
    # The current policy is recorded by the sampler before any trajectory runs.
    current = read(phase / 'arm_protocol.json')['policy']['skills']
    semaphore = asyncio.Semaphore(8)
    async def batch(kind, values, index):
        limit = 240
        while True:
            view = [{**r, 'steps': [{k: text[:limit] for k, text in step.items()} for step in r['steps']]} for r in values]
            prompt = ('Analyze multiple ' + kind + ' TRAIN trajectories with the current skill document. '
                'Identify common generalizable patterns across trajectories. For successes extract useful '
                'procedures and preconditions absent from the skill. For failures diagnose common causes '
                'and bounded corrections. Propose at most three append/insert_after/replace/delete edits. '
                'Prefer improving existing sections and preserve effective content. Protected slow-update '
                'guidance is read-only. Empty edits are allowed. Return {"reasoning":"...","edits":['
                '{"op":"append","target":"","content":"reusable markdown","support":["t0001"]}]}. '
                'Use exact unique targets for non-append edits. No task identities in runtime content.\n'
                + json.dumps({'skill': current, 'trajectories': view}))
            if len(arms.tokenizer().encode(prompt)) <= 23000:
                break
            limit //= 2
            if limit < 24:
                raise ValueError('SkillOpt-style reflection batch exceeds context')
        async with semaphore:
            value = await ask(reflector, prompt, output / f'{kind}_{index:03d}.json',
                              lambda v: validate_pool(v, {r['id'] for r in values}))
        return {'source_type': kind, **value}
    jobs = []
    for passed, kind in [(True, 'success'), (False, 'failure')]:
        selected = [r for r in rows if r['passed'] == passed]
        jobs += [batch(kind, selected[i:i + 8], i // 8) for i in range(0, len(selected), 8)]
    patches = await asyncio.gather(*jobs)
    return [{'records': rows, 'patches': patches}]


async def evolve(layer, reflector, insights, output, current=None):
    if layer != 'L1':
        raise ValueError('Document optimizer changes L1 only')
    rows, patches = insights[0]['records'], insights[0]['patches']
    skill = current['skills']
    async def merge(groups, kind):
        level = 0
        while len(groups) > 1:
            level += 1
            merged = []
            for i in range(0, len(groups), 4):
                batch = groups[i:i + 4]
                refs = {ref for patch in batch for e in patch['edits'] for ref in e['support']}
                instruction = ('Merge duplicate or compatible skill document edits. Keep '
                    'source support IDs, favor broadly supported actionable edits, and remove contradictions. '
                    'Failure corrections have priority unless they conflict with well-supported successful '
                    'procedures. Return exactly {"reasoning":"concise merge explanation","edits":['
                    '{"op":"append|insert_after|replace|delete","target":"exact target or empty",'
                    '"content":"reusable markdown","support":["actual supplied trajectory ID"]}]}. '
                    'Keep at most twelve concise edits. The skill and patches below are input evidence. '
                    'Do not echo their wrapper or invent operation names.\n'
                    + json.dumps({'skill': skill, 'patches': batch}))
                input_tokens = len(arms.tokenizer().encode(instruction))
                model = merge_reflector(reflector, refs, input_tokens=input_tokens)
                value = await ask(model, instruction,
                    output / f'merge_{kind}_{level}_{i // 4}.json', lambda v: validate_pool(v, refs))
                merged.append(value)
            groups = merged
        return groups[0] if groups else {'reasoning': 'No observations of this outcome', 'edits': []}
    merged = []
    for kind in ['failure', 'success']:
        merged.append(await merge([p for p in patches if p['source_type'] == kind], kind))
    pool = await merge(merged, 'final')
    applicability = edit_applicability(skill, pool['edits'])
    by_id = {r['id']: r for r in rows}
    support_stats = [{'distinct_tasks': len({by_id[ref]['task_id'] for ref in edit['support']}),
                      'successes': sum(by_id[ref]['passed'] for ref in edit['support']),
                      'failures': sum(not by_id[ref]['passed'] for ref in edit['support'])}
                     for edit in pool['edits']]
    rejected = list(current.get('rejected_edits', []))[-8:]
    candidate = None
    for attempt in range(1, 9):
        def validate(value):
            if set(value) != {'reasoning', 'selected_indices'} or not isinstance(value['reasoning'], str):
                raise ValueError('Return ranking reasoning and selected_indices')
            indices = value['selected_indices']
            if not isinstance(indices, list) or len(indices) > EDIT_BUDGET or any(type(i) is not int or not 0 <= i < len(pool['edits']) for i in indices) or len(set(indices)) != len(indices):
                raise ValueError('Select at most three unique actual edits')
            try:
                apply_patch(skill, [pool['edits'][i] for i in indices])
            except ValueError as error:
                raise ValueError(f'Selected edits cannot be applied: {error}. '
                    'Use the applicability checks to select an executable sequence. '
                    'Official insert_after falls back to append when the target is absent. '
                    'An empty selected_indices list is valid.') from error
        choice = await ask(reflector, 'Rank edits by systematic impact, complementarity, generality and '
            'actionability. Select up to three, including zero if justified. Preserve effective procedures '
            'and avoid edits previously rejected for consistency. Check document-operation applicability: '
            'Use official SkillOpt semantics: append adds content regardless of target; insert_after falls '
            'back to append when its target is missing; replace/delete skip missing targets and otherwise '
            'modify the first match. Protected regions are preserved. '
            'Prefer supported edits that actually change the document over skipped operations; see changes_document. '
            'The checks describe each edit alone; combined edits must also execute in selected order. '
            'When no supported edits are executable, select an empty list. Return '
            '{"reasoning":"...","selected_indices":[0,1]}.\n'
            + json.dumps({'skill': skill, 'pool': pool, 'applicability': applicability,
                          'support_stats': support_stats, 'rejected_edits': rejected}),
            output / f'selection_{attempt:02d}.json', validate)
        edits = [pool['edits'][i] for i in choice['selected_indices']]
        candidate = apply_patch(skill, edits)
        def review_schema(value):
            if set(value) != {'consistent', 'reason'} or type(value['consistent']) is not bool or not isinstance(value['reason'], str):
                raise ValueError('Return consistent and reason')
        review = await ask(reflector, 'Audit the candidate skill for contradictory procedures, invented '
            'task-specific facts, premature termination and unsupported success claims. Return '
            '{"consistent":true,"reason":"..."} or false with a correction reason.\n'
            + json.dumps({'previous': skill, 'candidate': candidate, 'selected_edits': edits}),
            output / f'review_{attempt:02d}.json', review_schema)
        if review['consistent']:
            break
        rejected.append({'edits': edits, 'reason': review['reason']})
        candidate = None
    if candidate is None:
        raise RuntimeError('No consistent document edit selection')
    counts = {task: sum(r['passed'] for r in rows if r['task_id'] == task) for task in {r['task_id'] for r in rows}}
    previous_counts = current.get('train_success_counts')
    if previous_counts is not None:
        longitudinal = {task: {'before': previous_counts[task], 'now': counts[task]} for task in counts}
        def slow_schema(value):
            if set(value) != {'reasoning', 'guidance'} or any(not isinstance(value[k], str) for k in value) or len(value['guidance']) > 2000:
                raise ValueError('Return reasoning and at most 2000 characters of guidance')
            if START in value['guidance'] or END in value['guidance']:
                raise ValueError('Guidance content cannot contain wrapper markers')
            body, _ = split_guidance(candidate)
            apply_patch(body + f'\n\n{START}\n{value["guidance"]}\n{END}', [])
        slow = await ask(reflector, 'Compare success counts on the SAME train tasks under consecutive '
            'input skills. Preserve helpful prior guidance, revise advice associated with regressions, '
            'and address persistent gaps. These are sampled associations, not proven causes. The newly '
            'edited candidate has not been rolled yet. Write concise direct guidance complementing its '
            'body. Return {"reasoning":"...","guidance":"..."}.\n'
            + json.dumps({'longitudinal': longitudinal, 'previous_input_skill': current.get('previous_input_skill', ''),
                          'current_input_skill': skill, 'candidate': candidate}), output / 'slow_update.json', slow_schema)
        body, _ = split_guidance(candidate)
        candidate = body + (f'\n\n{START}\n{slow["guidance"]}\n{END}' if slow['guidance'] else '')
    normalized = [{**edit, 'content': re.sub(r'(?im)^[ \t]*(?:\*\*)?Support(?:\*\*)?[ \t]*:[^\n]*(?:\n|$)', '',
        edit['content'].replace('\\\\n', '\n').replace('\\n', '\n'))} for edit in edits]
    _, edit_reports = official_apply_patch(skill, {'edits': normalized})
    write(output / 'document_update.json', {'previous': skill, 'candidate': candidate, 'selection': choice,
        'review': review, 'upstream_revision': UPSTREAM_REVISION, 'edit_reports': edit_reports,
        'document_operations': 'official SkillOpt implementation', 'support_metadata': 'kept outside runtime Markdown'})
    return {**current, 'skills': candidate, 'rejected_edits': rejected[-8:],
            'train_success_counts': counts, 'previous_input_skill': skill}
