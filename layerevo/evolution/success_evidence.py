from copy import deepcopy

from layerevo.evolution import skill_reflection_compact as compact


def prepare(analysis):
    row = compact.to_memory(analysis)
    row['evidence_policy'] = 'successful-procedure-v2.0'
    if not row['successful_procedure']:
        return row
    supported = []
    withheld = []
    for lesson in analysis['failure_lessons']:
        (supported if lesson['evidence']['success_sample'] is not None else withheld).append(deepcopy(lesson))
    row['failure_lessons'] = supported
    row['withheld_failure_lessons'] = withheld
    row = {**compact.to_memory(row), 'evidence_policy': 'successful-procedure-v2.0',
           'withheld_failure_lessons': withheld}
    proc = row['successful_procedure']
    success = {'difference': 'Observed successful workflow', 'lesson': 'Preserve the complete successful workflow',
               'failure_sample': None, 'failure_step': None, 'success_sample': proc['evidence']['sample'],
               'success_step': proc['evidence']['steps'][0]}
    row['comparisons'] = [success] + (row['comparisons'] if supported else [])
    return row


def eligible(records):
    return [row for row in records if row.get('successful_procedure')]


def view(row):
    result = compact.record_view(row)
    return {key: value for key, value in result.items() if key != 'withheld_failure_lessons'}


def validate_references(entries, records):
    by_id = {row['task_id']: row for row in eligible(records)}
    for entry in entries:
        refs = entry['evidence']
        if any(ref['task_id'] not in by_id for ref in refs):
            raise ValueError('All-failure experiences cannot support formal skill edits')
        if not any(ref['comparison_index'] == 0 for ref in refs):
            raise ValueError('Each formal skill must cite a successful procedure at comparison_index 0')
