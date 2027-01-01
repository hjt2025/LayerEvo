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


def success_view(row: dict) -> dict:
    return {key: deepcopy(row[key]) for key in ('task_id', 'applicability', 'successful_procedure')}
