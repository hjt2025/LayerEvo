# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT

from copy import deepcopy
import re

KINDS = ('strategy', 'workflow', 'recovery', 'verification')
MAX_SECTIONS = 12
MAX_GUIDE_CHARS = 24000
MAX_SECTION_CHARS = 4800
WORKFLOW_HEADINGS = ('Applicability', 'Preconditions', 'Procedure', 'Completion', 'Recovery')

PLANNING = '''Maintain ONE complete task operation guide using repeated training attempts.
Successes supply reusable end-to-end operating procedures. Failure analysis and same-task
success/failure comparisons identify missing prerequisites, wrong transitions and recovery.
Discover task families from evidence. Cover supported successful families with workflow
sections. Include strategy, workflow, recovery and verification sections. Preserve useful
prior procedures while correcting contradicted content. A fresh executor should have
enough information to choose a workflow, execute it, recover and verify the goal.

Return {"actions":[{"action":"add","rule_id":"new1","kind":"workflow",
"title":"a reusable task family","record_ids":["m0001"],"reason":"supported procedure"}],
"coverage":{"m0001":["new1"]},"rationale":"guide-level design"}.
For add/modify use action, rule_id, kind, title, record_ids, reason. For delete/no_op use
action, rule_id, reason. Added IDs are new1, new2 etc. Modified/deleted IDs already exist.
A whole-guide no_op uses rule_id *. Every current training record must appear in coverage,
mapped to one or more final section IDs. A successful record must map to a workflow.
Use at most 12 final sections. A section cites one to four representative records for
full retrieval, while coverage maps all current records. Sections are materialized in
separate calls. The complete guide is limited to 24000 characters. Prefer a small set of
coherent task-family workflows. Generic reminders alone cannot cover a successful task.
No_op is justified by actual guide coverage or insufficient evidence. All-failure remedies
must retain their hypothesis status. Domain procedures come from training evidence.'''

MATERIALIZATION = '''Write the requested section of a complete task operation guide.
Use the selected full training reflections and raw successful/counterexample excerpts.
Preserve reusable successful paths, distinguish actual failures from proposed remedies,
and explain observed preconditions and transitions. Use task roles and runtime inputs
to parameterize entities. Keep provenance IDs in metadata. Return {"body":"markdown"}.
Workflow sections require these level-three headings, each with substantive content
### Applicability
### Preconditions
### Procedure
### Completion
### Recovery
Use at least two numbered subgoals in Procedure. Include the actions and feedback that
determine transitions. Completion verifies the task or subtask goal. Recovery checks the
failed condition and changes the strategy, preserving uncertainty about unverified fixes.
Strategy sections explain goal decomposition, workflow selection and progress tracking.
Recovery sections connect failure symptoms to causes, diagnostic checks and alternatives.
Verification sections explain observable goal checks and justified stopping conditions.
Write direct operating guidance. Respect the supplied character budget and base protocol.
The body is multiline Markdown, not HTML. Encode real line breaks with JSON \\n escapes;
do not use <br> tags or literal backslash-n text. Each required ### heading must start
on its own line, followed by content on subsequent lines. Do not replace headings with
bold labels. Number each Procedure subgoal on its own line.'''


ACTION_PLANNING = '''Update one complete task operation guide from training evidence.
Return only {"actions":[...]}. Do not output a coverage table or an overall rationale.
For add/modify, each action contains action, rule_id, kind, title, record_ids, reason.
For delete/no_op, each action contains action, rule_id, reason.
Use new1/new2/... for additions and existing IDs for modify/delete/no_op.
An empty guide can only use add. A whole-guide no_op uses rule_id * and is the sole action.
Use kinds strategy, workflow, recovery, verification. The final guide needs strategy,
recovery and verification; include complete workflows for observed successful families.
Plan at most 12 final sections, with 1..4 real representative record_ids per edited section.
The references select evidence to retrieve, not an exhaustive classification of all records.
Preserve successful end-to-end paths, preconditions, feedback, completion and recovery.
Compare successes and failures, retaining uncertainty about unverified fixes.
Parameterize task entities, preserve useful prior procedures, and correct contradictions.
The complete guide budget is 24000 characters. Generic reminders cannot replace workflows.
The later content audit checks the guide against every current training record.'''


def planning_format(sections, records, current_ids, compact=False):
    def obj(properties):
        return {'type': 'object', 'additionalProperties': False,
            'properties': properties, 'required': list(properties)}
    text = {'type': 'string', 'minLength': 1, 'maxLength': 240}
    known = [row['id'] for row in sections]
    fresh = [f'new{i}' for i in range(1, MAX_SECTIONS * 2 + 1)]
    details = {'kind': {'type': 'string', 'enum': list(KINDS)},
        'title': {'type': 'string', 'minLength': 3, 'maxLength': 160},
        'record_ids': {'type': 'array', 'minItems': 1, 'maxItems': 4,
            'items': {'type': 'string', 'enum': sorted(records)}}, 'reason': text}
    operations = [obj({'action': {'const': 'add'},
        'rule_id': {'type': 'string', 'enum': fresh}, **details})]
    if known:
        operations.extend([obj({'action': {'const': 'modify'},
            'rule_id': {'type': 'string', 'enum': known}, **details}),
            obj({'action': {'type': 'string', 'enum': ['delete', 'no_op']},
                'rule_id': {'type': 'string', 'enum': known}, 'reason': text}),
            obj({'action': {'const': 'no_op'}, 'rule_id': {'const': '*'}, 'reason': text})])
    coverage = obj({key: {'type': 'array', 'minItems': 1, 'maxItems': MAX_SECTIONS,
        'items': {'type': 'string', 'enum': known + fresh}} for key in sorted(current_ids)})
    properties = {'actions': {'type': 'array', 'minItems': 1, 'maxItems': MAX_SECTIONS * 2,
        'items': {'anyOf': operations}}}
    if not compact:
        properties.update({'coverage': coverage, 'rationale': text})
    schema = obj(properties)
    return {'type': 'json_schema', 'json_schema': {'name': 'handbook_plan', 'strict': True, 'schema': schema}}


def validate_plan(value, sections, records, current_ids, require_coverage=True):
    expected = {'actions', 'coverage', 'rationale'} if require_coverage else {'actions'}
    if not isinstance(value, dict) or set(value) != expected:
        if not require_coverage:
            raise ValueError('Return only the top-level actions list')
        raise ValueError('Return exactly three TOP-LEVEL fields: actions, coverage, rationale; '
            'rationale is a sibling of coverage, never an entry inside it')
    if require_coverage and (not isinstance(value['rationale'], str) or not value['rationale'].strip()):
        raise ValueError('Explain the guide-level update')
    if not isinstance(value['actions'], list) or not 1 <= len(value['actions']) <= MAX_SECTIONS * 2:
        raise ValueError('Plan a bounded set of explicit section operations')
    known = {section['id']: section for section in sections}
    final = {key: row['kind'] for key, row in known.items()}
    touched = set()
    for action in value['actions']:
        if not isinstance(action, dict):
            raise ValueError('Each section operation is an object')
        op, key = action.get('action'), action.get('rule_id')
        fields = {'action', 'rule_id', 'reason'}
        if op in {'add', 'modify'}:
            fields |= {'kind', 'title', 'record_ids'}
        if op not in {'add', 'modify', 'delete', 'no_op'} or set(action) != fields:
            raise ValueError('Use the exact section operation schema')
        if not isinstance(key, str) or key in touched or not isinstance(action['reason'], str) or not action['reason'].strip():
            raise ValueError('Each section has one operation and a supported reason')
        touched.add(key)
        if op == 'no_op' and key == '*':
            if len(value['actions']) != 1:
                raise ValueError('Whole-guide no_op is the sole operation')
        elif op == 'add':
            if key in known or not re.fullmatch(r'new[1-9]\d*', key):
                raise ValueError('Added sections use fresh new1/new2 IDs')
        elif key not in known:
            raise ValueError('Modify, delete and section no_op require an existing section')
        if op in {'add', 'modify'}:
            refs = action['record_ids']
            if not isinstance(refs, list) or not 1 <= len(refs) <= 4 or any(not isinstance(ref, str) or ref not in records for ref in refs):
                raise ValueError('Retrieve one to four actual supporting records per edited section')
            if len(set(refs)) != len(refs):
                raise ValueError('Supporting record IDs must be unique')
            if action['kind'] not in KINDS or not isinstance(action['title'], str) or not 3 <= len(action['title']) <= 160 or re.search(r'\bm\d{4}\b', action['title']):
                raise ValueError('Specify the section kind and a concise meaningful title')
            final[key] = action['kind']
        elif op == 'delete':
            final.pop(key)
    required = {'strategy', 'recovery', 'verification'}
    if any(row['procedure']['status'] == 'observed_success' for row in records.values()):
        required.add('workflow')
    if not required <= set(final.values()) or len(final) > MAX_SECTIONS:
        raise ValueError('The final guide needs strategy, supported workflows, recovery and verification sections')
    if not require_coverage:
        return
    coverage = value['coverage']
    if not isinstance(coverage, dict) or set(coverage) != set(current_ids):
        raise ValueError('Coverage must account for every current training record exactly once')
    for record_id, refs in coverage.items():
        if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or ref not in final for ref in refs):
            raise ValueError('Coverage must reference final section IDs')
        if len(set(refs)) != len(refs):
            raise ValueError('Coverage section IDs must be unique')
        if records[record_id]['procedure']['status'] == 'observed_success' and not any(final[ref] == 'workflow' for ref in refs):
            raise ValueError('Each successful record needs workflow coverage')


def render(sections):
    ordered = sorted(sections, key=lambda row: (KINDS.index(row['kind']), row['id']))
    return '# Task operation guide\n\n' + '\n\n'.join('## ' + row['title'] + '\n\n' + row['body'] for row in ordered)


def normalize_section_markdown(body):
    headings = '|'.join(WORKFLOW_HEADINGS)
    body = re.sub(r'\s*(###[ \t]+(?:' + headings + r'))\s*',
        lambda match: '\n' + match.group(1) + '\n', body)
    body = re.sub(r'[ \t]+(?=[1-9]\d?[.)][ \t]+\S)', '\n', body)
    return body.strip()


def validate_section(value, kind, budget):
    if not isinstance(value, dict) or set(value) != {'body'} or not isinstance(value['body'], str):
        raise ValueError('Return the section body as markdown text')
    body = value['body']
    if not 100 <= len(body) <= budget:
        raise ValueError(f'Section has {len(body)} characters; require 100..{budget}. '
            'Rewrite concisely while preserving required headings and operational steps.')
    if len([line for line in body.splitlines() if line.strip()]) < 3:
        raise ValueError('Use actual multiline Markdown with at least three nonempty lines. '
            'In the JSON body encode line breaks as \\n; do not use HTML <br> or literal backslash-n text. '
            'Put each ### heading and numbered subgoal on its own line.')
    if re.search(r'\bm\d{4}\b', body):
        raise ValueError('Record IDs belong in provenance metadata')
    if kind == 'workflow':
        for heading in WORKFLOW_HEADINGS:
            match = re.search(r'^###\s+' + heading + r'\s*\n([^#]+)', body, re.M | re.I)
            if not match or not match.group(1).strip():
                raise ValueError('Workflow needs substantive Applicability, Preconditions, Procedure, Completion and Recovery subsections')
        procedure = re.search(r'^###\s+Procedure\s*\n(.*?)(?=^###|\Z)', body, re.M | re.I | re.S).group(1)
        if len(re.findall(r'^\s*\d+[.)]\s+\S', procedure, re.M)) < 2:
            raise ValueError('Describe an ordered workflow with at least two explicit subgoals')


def workflow_body(value):
    fields = {'applicability', 'preconditions', 'steps', 'completion', 'recovery'}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError('Return applicability, preconditions, steps, completion and recovery')
    if any(not isinstance(value[key], str) or not value[key].strip() for key in fields - {'steps'}):
        raise ValueError('Write substantive workflow conditions and feedback checks')
    if not isinstance(value['steps'], list) or not 2 <= len(value['steps']) <= 8 or any(
            not isinstance(step, str) or not step.strip() for step in value['steps']):
        raise ValueError('Return two to eight ordered operational steps')
    procedure = '\n'.join(f'{i}. {step.strip()}' for i, step in enumerate(value['steps'], 1))
    contents = [value['applicability'], value['preconditions'], procedure, value['completion'], value['recovery']]
    return '\n\n'.join(f'### {heading}\n{content.strip()}' for heading, content in zip(WORKFLOW_HEADINGS, contents))


def section_format(budget, kind=None):
    if kind == 'workflow':
        text = {'type': 'string', 'minLength': 1, 'maxLength': min(400, budget)}
        properties = {key: text for key in ['applicability', 'preconditions', 'completion', 'recovery']}
        properties['steps'] = {'type': 'array', 'minItems': 2, 'maxItems': 8, 'items': text}
        return {'type': 'json_schema', 'json_schema': {'name': 'workflow_content', 'strict': True,
            'schema': {'type': 'object', 'additionalProperties': False,
                'required': list(properties), 'properties': properties}}}
    if kind in {'strategy', 'recovery', 'verification'}:
        return {'type': 'json_schema', 'json_schema': {'name': 'section_paragraphs', 'strict': True,
            'schema': {'type': 'object', 'additionalProperties': False, 'required': ['paragraphs'],
                'properties': {'paragraphs': {'type': 'array', 'minItems': 3, 'maxItems': 3,
                    'items': {'type': 'string', 'minLength': 34, 'maxLength': (budget - 4) // 3}}}}}}
    return {'type': 'json_schema', 'json_schema': {'name': 'handbook_section', 'strict': True,
        'schema': {'type': 'object', 'additionalProperties': False, 'required': ['body'],
            'properties': {'body': {'type': 'string', 'minLength': 100, 'maxLength': budget}}}}}


def paragraph_body(value):
    if not isinstance(value, dict) or set(value) != {'paragraphs'}:
        raise ValueError('Return only paragraphs containing three substantive text blocks')
    blocks = value['paragraphs']
    if not isinstance(blocks, list) or len(blocks) != 3 or any(
            not isinstance(block, str) or len(block.strip()) < 34 for block in blocks):
        raise ValueError('Return three substantive text blocks of at least 34 characters each')
    return '\n\n'.join(block.strip() for block in blocks)


def section_budget(sections, plan):
    actions = {row['rule_id']: row['action'] for row in plan['actions']}
    retained = [row for row in sections if actions.get(row['id']) not in {'modify', 'delete'}]
    edits = [row for row in plan['actions'] if row['action'] in {'add', 'modify'}]
    remaining = MAX_GUIDE_CHARS - len(render(retained)) - sum(len(row['title']) + 10 for row in edits)
    budget = min(MAX_SECTION_CHARS, remaining // max(1, len(edits)))
    if edits and budget < 500:
        raise ValueError('Consolidate sections or edit fewer sections to fit the full guide budget')
    return budget


def apply_sections(sections, plan, payloads):
    actions = {row['rule_id']: row for row in plan['actions']}
    edited = {row['rule_id'] for row in plan['actions'] if row['action'] in {'add', 'modify'}}
    if set(payloads) != edited:
        raise ValueError('Materialize exactly the planned section edits')
    budget = section_budget(sections, plan)
    candidate = [deepcopy(row) for row in sections if actions.get(row['id'], {}).get('action') != 'delete']
    by_id = {row['id']: row for row in candidate}
    for action in plan['actions']:
        if action['action'] not in {'add', 'modify'}:
            continue
        key = action['rule_id']
        validate_section(payloads[key], action['kind'], budget)
        row = {'id': key, 'kind': action['kind'], 'title': action['title'], 'body': payloads[key]['body'],
               'record_ids': list(dict.fromkeys(action['record_ids']))}
        if key in by_id:
            by_id[key].update(row)
        else:
            candidate.append(row)
    for record_id, keys in plan.get('coverage', {}).items():
        for row in candidate:
            if row['id'] in keys and record_id not in row['record_ids']:
                row['record_ids'].append(record_id)
    next_id = max((int(row['id'][1:]) for row in sections), default=0) + 1
    canonical = {row['id']: row['id'] for row in candidate}
    for row in candidate:
        if row['id'].startswith('new'):
            canonical[row['id']] = f'r{next_id:03d}'
            row['id'] = f'r{next_id:03d}'
            next_id += 1
    if len(render(candidate)) > MAX_GUIDE_CHARS:
        raise ValueError('Complete guide exceeds the runtime skill budget')
    if 'coverage' in plan:
        links = {key: [canonical[ref] for ref in refs] for key, refs in plan['coverage'].items()}
    else:
        links = {}
        for row in candidate:
            for key in row['record_ids']:
                links.setdefault(key, []).append(row['id'])
    return candidate, links
