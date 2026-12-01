# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Task-independent prompts and provenance-preserving memory for skill evolution."""

from copy import deepcopy

REFLECTION = '''Extract reusable skill knowledge from repeated attempts at the SAME task.
Read the task goal and initial public observation before interpreting actions. Compare
successful and failed attempts when both exist, citing real sample and step indices.
Recover the WHOLE successful procedure: applicability, ordered subgoals, prerequisites,
observable completion conditions and recovery. Preserve successful behavior alongside
failure corrections. A failure alone does not establish impossibility. If every attempt
fails, mark the procedure as hypothesis, with null success sample and no success steps.
Return diagnosis, reusable_rules, comparisons using the supplied comparison schema,
plus task_pattern (a general task-family description) and procedure with applicability,
steps, completion, recovery, status, success_sample, evidence_steps. The procedure status
is observed_success or hypothesis. All domain knowledge must come from public training
evidence. Abstract concrete entity instances into roles. No held-out feedback is available.'''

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

MATERIALIZATION = '''Write one reusable skill for the approved operation using the retrieved
full training records. Return {"edits":[{"rule_id":"target ID","skill":{"category":
"general capability family","title":"...","applicability":"...","steps":["ordered
subgoal with required preconditions"],"completion":"observable success conditions",
"recovery":"what to check or change after failure, with uncertainty if unverified"},
"evidence":[{"task_id":"memory record ID","comparison_index":0}]}]}.
Preserve task-relevant successful procedures. Distinguish observations from guesses.
Use roles or variables for entities. Keep memory IDs, task identities and numbered
instances in evidence metadata only. Avoid generic slogans and unjustified termination.'''


def merge_experiences(previous, analyses, epoch):
    merged = deepcopy(previous)
    keys = {(row['epoch'], row['source_task_id']) for row in merged}
    for analysis in analyses:
        key = (epoch, analysis['task_id'])
        if key in keys:
            raise ValueError('Duplicate experience provenance')
        merged.append({**deepcopy(analysis), 'source_task_id': analysis['task_id'],
                       'task_id': f'm{len(merged) + 1:04d}', 'epoch': epoch})
        keys.add(key)
    return merged


def outline_format(records):
    return {'type': 'json_schema', 'json_schema': {'name': 'experience_outline', 'strict': True,
        'schema': {'type': 'object', 'additionalProperties': False, 'required': ['sections'],
            'properties': {'sections': {'type': 'array', 'minItems': 1, 'maxItems': 12,
                'items': {'type': 'object', 'additionalProperties': False,
                    'required': ['name', 'scope', 'record_ids', 'gaps'],
                    'properties': {'name': {'type': 'string', 'minLength': 1},
                        'scope': {'type': 'string', 'minLength': 1},
                        'gaps': {'type': 'string'},
                        'record_ids': {'type': 'array', 'minItems': 1,
                            'items': {'type': 'string', 'enum': [row['task_id'] for row in records]}}}}}}}}}


def validate_outline(value, records, require_coverage=True, allow_unassigned=False):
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
        raise ValueError('Outline must account for all experience records; missing record_ids: '
                         + ', '.join(sorted(known - covered)))


def coverage_format(missing, section_count):
    choices = {'anyOf': [{'type': 'integer', 'enum': list(range(section_count))}, {'type': 'null'}]}
    mapping = {'type': 'object', 'additionalProperties': False, 'required': sorted(missing),
               'properties': {ref: choices for ref in sorted(missing)}}
    schema = {'type': 'object', 'additionalProperties': False, 'required': ['assignments'],
              'properties': {'assignments': mapping}}
    return {'type': 'json_schema', 'json_schema': {'name': 'memory_coverage', 'strict': True, 'schema': schema}}


def apply_coverage(outline, value, missing):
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
