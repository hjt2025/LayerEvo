# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT


def object_schema(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


def reflection_format(records):
    text = {'type': 'string'}
    outcomes = {passed: [row for row in records if row['passed'] == passed] for passed in (True, False)}
    comparisons = {'difference': text, 'lesson': text}
    for kind, passed in [('success', True), ('failure', False)]:
        group = outcomes[passed]
        comparisons[kind + '_sample'] = {'type': 'integer', 'enum': [row['sample'] for row in group]} if group else {'type': 'null'}
        comparisons[kind + '_step'] = {'type': 'integer', 'minimum': 1,
            'maximum': max(len(row['steps']) for row in group)} if group else {'type': 'null'}
    successes = outcomes[True]
    evidence = {'type': 'array', 'items': {'type': 'integer', 'minimum': 1,
        'maximum': max((len(row['steps']) for row in successes), default=1)}, 'minItems': 1 if successes else 0,
        'maxItems': max((len(row['steps']) for row in successes), default=0)}
    procedure = object_schema({'applicability': text, 'steps': {'type': 'array', 'items': text, 'minItems': 1, 'maxItems': 8},
        'completion': text, 'recovery': text,
        'status': {'type': 'string', 'enum': ['observed_success' if successes else 'hypothesis']},
        'success_sample': {'type': 'integer', 'enum': [row['sample'] for row in successes]} if successes else {'type': 'null'},
        'evidence_steps': evidence})
    schema = object_schema({'diagnosis': text, 'reusable_rules': {'type': 'array', 'items': text},
        'comparisons': {'type': 'array', 'items': object_schema(comparisons), 'minItems': 1, 'maxItems': 4},
        'task_pattern': text, 'procedure': procedure})
    return {'type': 'json_schema', 'json_schema': {'name': 'evidence_reflection', 'strict': True, 'schema': schema}}
