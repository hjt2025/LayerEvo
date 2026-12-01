"""Compact, evidence-linked successful procedures and failure corrections."""

from copy import deepcopy

PROMPT = '''Analyze eight independent attempts at the SAME task using the public goal,
initial observation, actions, feedback and actual outcomes. Return only three fields:
applicability, successful_procedure, failure_lessons. Avoid repeating the same advice.

Use the actual outcomes to leave the absent part empty:
- ALL attempts succeeded: provide successful_procedure and set failure_lessons to [].
- ALL attempts failed: set successful_procedure to null and provide failure_lessons.
- Mixed outcomes: provide both a successful_procedure and failure_lessons.
Never invent failures or successful procedures to fill the absent part.

successful_procedure is the main output when any attempt succeeded. Recover the COMPLETE
reusable operation sequence, with prerequisites and state transitions inside its ordered
steps, plus an observable completion criterion. Cite one real successful sample and its
supporting step indices. Preserve the successful workflow; omit incidental failed detours.
If NO attempt succeeded, successful_procedure MUST be null. Do not invent a successful path.

Each failure lesson needs an observed trigger, a concrete correction and evidence linking
real failure steps to relevant success steps when available. If no observed success supports
the proposed correction, use success_sample:null and success_steps:[]; the program will mark
it as a hypothesis. Failure alone cannot establish an impossible goal or a proven remedy.
Ground conditions and operations in observed feedback and the supplied public interface.
Do not invent commands, tools, hidden states, spatial relations, waiting times or properties.
Use reusable roles instead of memorized numbered entities. Evidence IDs belong only in
evidence metadata. No validation/test feedback is provided.

Output shape:
{"applicability":"task conditions", "successful_procedure":{"steps":["ordered operation
with prerequisites"],"completion":"observable goal condition","evidence":{"sample":1,
"steps":[1,2]}}, "failure_lessons":[{"trigger":"observed failure condition",
"correction":"bounded corrective operation","evidence":{"failure_sample":2,
"failure_steps":[3],"success_sample":1,"success_steps":[2]}}]}'''


def obj(fields):
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}


def planning_format(entries):
    text = {'type': 'string', 'minLength': 1}
    choices = [obj({'action': {'type': 'string', 'enum': ['add']},
        'rule_id': {'type': 'string', 'enum': [f'new{i}' for i in range(1, 49)]}, 'reason': text})]
    if entries:
        choices.append(obj({'action': {'type': 'string', 'enum': ['modify', 'delete']},
            'rule_id': {'type': 'string', 'enum': [row['id'] for row in entries]}, 'reason': text}))
    schema = obj({'actions': {'type': 'array', 'minItems': 1, 'maxItems': 48,
                              'items': {'anyOf': choices}}, 'rationale': text})
    return {'type': 'json_schema', 'json_schema': {'name': 'skill_edit_plan', 'strict': True, 'schema': schema}}


def materialization_format(rule_id, records):
    text = {'type': 'string', 'minLength': 3, 'maxLength': 1000}
    skill = obj({'category': text, 'title': text, 'applicability': text,
        'steps': {'type': 'array', 'items': {'type': 'string', 'minLength': 1}, 'minItems': 1, 'maxItems': 8},
        'completion': text, 'recovery': text})
    maximum = max(len(row['comparisons']) for row in records) - 1
    evidence = obj({'task_id': {'type': 'string', 'enum': [row['task_id'] for row in records]},
                    'comparison_index': {'type': 'integer', 'minimum': 0, 'maximum': maximum}})
    edit = obj({'rule_id': {'type': 'string', 'enum': [rule_id]}, 'skill': skill,
                'evidence': {'type': 'array', 'items': evidence, 'minItems': 1, 'maxItems': 16}})
    schema = obj({'edits': {'type': 'array', 'items': edit, 'minItems': 1, 'maxItems': 1}})
    return {'type': 'json_schema', 'json_schema': {'name': 'skill_materialization', 'strict': True, 'schema': schema}}


def reflection_format(records):
    groups = {passed: [row for row in records if row['passed'] == passed] for passed in (True, False)}
    text = {'type': 'string'}
    def sample(passed, nullable=False):
        ids = [row['sample'] for row in groups[passed]]
        value = {'type': 'integer', 'enum': ids} if ids else {'type': 'null'}
        return {'anyOf': [value, {'type': 'null'}]} if ids and nullable else value
    def steps(passed, minimum):
        maximum = max((len(row['steps']) for row in groups[passed]), default=0)
        return {'type': 'array', 'items': {'type': 'integer', 'minimum': 1, 'maximum': max(1, maximum)},
                'minItems': minimum, 'maxItems': maximum}
    procedure = {'type': 'null'}
    if groups[True]:
        procedure = obj({'steps': {'type': 'array', 'items': text, 'minItems': 1, 'maxItems': 12},
            'completion': text, 'evidence': obj({'sample': sample(True), 'steps': steps(True, 1)})})
    lesson = {'type': 'null'}
    if groups[False]:
        lesson = obj({'trigger': text, 'correction': text, 'evidence': obj({
            'failure_sample': sample(False), 'failure_steps': steps(False, 1),
            'success_sample': sample(True, nullable=True), 'success_steps': steps(True, 0)})})
    schema = obj({'applicability': text, 'successful_procedure': procedure,
                  'failure_lessons': {'type': 'array', 'items': lesson,
                      'minItems': 1 if groups[False] else 0, 'maxItems': 4 if groups[False] else 0}})
    return {'type': 'json_schema', 'json_schema': {'name': 'compact_skill_reflection', 'strict': True, 'schema': schema}}


def validate(value, records, visible=None):
    if not isinstance(value, dict) or set(value) != {'applicability', 'successful_procedure', 'failure_lessons'}:
        raise ValueError('Return only applicability, successful_procedure and failure_lessons')
    def text(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError('Use substantive text for conditions, operations and completion')
    def cite(sample, indices, passed):
        row = next((row for row in records if type(sample) is int and row['sample'] == sample and row['passed'] == passed), None)
        if row is None or not isinstance(indices, list) or not indices:
            raise ValueError('Evidence must reference a real sample with the stated outcome and nonempty steps')
        if any(type(i) is not int or not 1 <= i <= len(row['steps']) for i in indices) or indices != sorted(set(indices)):
            raise ValueError('Evidence steps must be real, unique and chronological within the cited sample')
        if visible is not None and set(indices) - visible.get(sample, set()):
            raise ValueError('Cited evidence must be visible in the intermediate document')
    text(value['applicability'])
    proc = value['successful_procedure']
    if any(row['passed'] for row in records):
        if not isinstance(proc, dict) or set(proc) != {'steps', 'completion', 'evidence'}:
            raise ValueError('Recover a full successful procedure when a successful sample exists')
        if not isinstance(proc['steps'], list) or not 1 <= len(proc['steps']) <= 12:
            raise ValueError('Return 1..12 complete ordered procedure steps')
        for step in proc['steps']: text(step)
        text(proc['completion'])
        if not isinstance(proc['evidence'], dict) or set(proc['evidence']) != {'sample', 'steps'}:
            raise ValueError('Successful procedure requires sample and step evidence')
        cite(proc['evidence']['sample'], proc['evidence']['steps'], True)
    elif proc is not None:
        raise ValueError('All-failure samples must have successful_procedure:null')
    lessons = value['failure_lessons']
    failures = any(not row['passed'] for row in records)
    if not isinstance(lessons, list) or not (1 <= len(lessons) <= 4 if failures else len(lessons) == 0):
        raise ValueError('Return 1..4 failure lessons when failures exist, otherwise an empty list')
    for lesson in lessons:
        if not isinstance(lesson, dict) or set(lesson) != {'trigger', 'correction', 'evidence'}:
            raise ValueError('Each failure lesson needs trigger, correction and evidence')
        text(lesson['trigger']); text(lesson['correction'])
        evidence = lesson['evidence']
        if not isinstance(evidence, dict) or set(evidence) != {'failure_sample', 'failure_steps', 'success_sample', 'success_steps'}:
            raise ValueError('Use explicit failure/success sample and step references')
        cite(evidence['failure_sample'], evidence['failure_steps'], False)
        if evidence['success_sample'] is None:
            if evidence['success_steps'] != []:
                raise ValueError('A hypothesis has null success sample and empty success steps')
        else:
            cite(evidence['success_sample'], evidence['success_steps'], True)


def to_memory(row):
    """Supply deterministic compatibility fields for the existing evidence resolver."""
    result = deepcopy(row)
    proc = row['successful_procedure']
    comparisons = []
    for lesson in row['failure_lessons']:
        ev = lesson['evidence']
        comparisons.append({'difference': lesson['trigger'], 'lesson': lesson['correction'],
            'failure_sample': ev['failure_sample'], 'failure_step': ev['failure_steps'][0],
            'success_sample': ev['success_sample'], 'success_step': ev['success_steps'][0] if ev['success_steps'] else None})
    if not comparisons:
        comparisons = [{'difference': 'Observed successful workflow', 'lesson': 'Preserve the complete successful workflow',
            'failure_sample': None, 'failure_step': None, 'success_sample': proc['evidence']['sample'],
            'success_step': proc['evidence']['steps'][0]}]
    result.update({'reflection_format': 'compact-v1', 'task_pattern': row['applicability'],
        'failure_lesson_status': ['paired_observations' if lesson['evidence']['success_sample'] is not None
                                  else 'hypothesis' for lesson in row['failure_lessons']],
        'comparisons': comparisons, 'procedure': {'status': 'observed_success' if proc else 'hypothesis',
            'steps': proc['steps'] if proc else [], 'completion': proc['completion'] if proc else '',
            'success_sample': proc['evidence']['sample'] if proc else None,
            'evidence_steps': proc['evidence']['steps'] if proc else []}})
    return result


def record_view(row):
    if row.get('reflection_format') != 'compact-v1':
        return row
    return {key: value for key, value in row.items() if key not in {'procedure', 'comparisons', 'task_pattern'}}
