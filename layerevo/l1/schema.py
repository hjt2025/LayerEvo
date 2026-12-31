"""JSON schemas and structural helpers for L1 reflection, organization, and skill edits."""

from __future__ import annotations

from copy import deepcopy


def obj(fields: dict) -> dict:
    return {
        'type': 'object',
        'properties': fields,
        'required': list(fields),
        'additionalProperties': False,
    }


def success_format() -> dict:
    text = {'type': 'string', 'minLength': 1}
    return {
        'type': 'json_schema',
        'json_schema': {
            'name': 'successful_workflow',
            'strict': True,
            'schema': obj({
                'applicability': text,
                'steps': {'type': 'array', 'items': text, 'minItems': 1, 'maxItems': 12},
                'completion': text,
            }),
        },
    }


def other_format() -> dict:
    notes = {'type': 'array', 'items': {'type': 'string', 'minLength': 1}, 'maxItems': 8}
    return {
        'type': 'json_schema',
        'json_schema': {
            'name': 'other_observations',
            'strict': True,
            'schema': obj({
                'observed_problems': notes,
                'unverified_suggestions': notes,
            }),
        },
    }


def outline_format(records: list[dict]) -> dict:
    return {
        'type': 'json_schema',
        'json_schema': {
            'name': 'experience_outline',
            'strict': True,
            'schema': {
                'type': 'object',
                'additionalProperties': False,
                'required': ['sections'],
                'properties': {
                    'sections': {
                        'type': 'array',
                        'minItems': 1,
                        'maxItems': 12,
                        'items': {
                            'type': 'object',
                            'additionalProperties': False,
                            'required': ['name', 'scope', 'record_ids', 'gaps'],
                            'properties': {
                                'name': {'type': 'string', 'minLength': 1},
                                'scope': {'type': 'string', 'minLength': 1},
                                'gaps': {'type': 'string'},
                                'record_ids': {
                                    'type': 'array',
                                    'minItems': 1,
                                    'items': {'type': 'string', 'enum': [row['task_id'] for row in records]},
                                },
                            },
                        },
                    }
                },
            },
        },
    }


def coverage_format(missing: set[str], section_count: int) -> dict:
    choices = {'anyOf': [{'type': 'integer', 'enum': list(range(section_count))}, {'type': 'null'}]}
    mapping = {
        'type': 'object',
        'additionalProperties': False,
        'required': sorted(missing),
        'properties': {ref: choices for ref in sorted(missing)},
    }
    schema = {
        'type': 'object',
        'additionalProperties': False,
        'required': ['assignments'],
        'properties': {'assignments': mapping},
    }
    return {'type': 'json_schema', 'json_schema': {'name': 'memory_coverage', 'strict': True, 'schema': schema}}


def planning_format(entries: list[dict]) -> dict:
    text = {'type': 'string', 'minLength': 1}
    choices = [
        obj({
            'action': {'type': 'string', 'enum': ['add']},
            'rule_id': {'type': 'string', 'enum': [f'new{i}' for i in range(1, 49)]},
            'reason': text,
        })
    ]
    if entries:
        choices.append(
            obj({
                'action': {'type': 'string', 'enum': ['modify', 'delete']},
                'rule_id': {'type': 'string', 'enum': [row['id'] for row in entries]},
                'reason': text,
            })
        )
    schema = obj({
        'actions': {'type': 'array', 'minItems': 1, 'maxItems': 48, 'items': {'anyOf': choices}},
        'rationale': text,
    })
    return {'type': 'json_schema', 'json_schema': {'name': 'skill_edit_plan', 'strict': True, 'schema': schema}}


def materialization_format(rule_id: str) -> dict:
    text = {'type': 'string', 'minLength': 3, 'maxLength': 1000}
    skill = obj({
        'category': text,
        'title': text,
        'applicability': text,
        'steps': {'type': 'array', 'items': {'type': 'string', 'minLength': 1}, 'minItems': 1, 'maxItems': 8},
        'completion': text,
        'recovery': text,
    })
    edit = obj({'rule_id': {'type': 'string', 'enum': [rule_id]}, 'skill': skill})
    schema = obj({'edits': {'type': 'array', 'items': edit, 'minItems': 1, 'maxItems': 1}})
    return {'type': 'json_schema', 'json_schema': {'name': 'skill_materialization', 'strict': True, 'schema': schema}}


def success_view(row: dict) -> dict:
    return {key: deepcopy(row[key]) for key in ('task_id', 'applicability', 'successful_procedure')}


def failure_aware_view(row: dict) -> dict:
    return {**success_view(row), 'other_reflection': deepcopy(row['other_reflection'])}


def without_citations(entries: list[dict]) -> list[dict]:
    return [{'id': row['id'], 'skill': deepcopy(row['skill'])} for row in entries]


def with_sources(payload: dict, records: list[dict]) -> dict:
    result = deepcopy(payload)
    if set(result) != {'edits'} or not isinstance(result['edits'], list):
        raise ValueError('Return edits only')
    for edit in result['edits']:
        if set(edit) != {'rule_id', 'skill'}:
            raise ValueError('Return rule_id and skill only; do not write citations')
        edit['evidence'] = [{'task_id': row['task_id'], 'comparison_index': 0} for row in records]
    return result
