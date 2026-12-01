# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Executable, independently editable organization policies and episode state."""

from copy import deepcopy

CAPABILITIES = {
    'context': {'history_turns': [0, 4, 8, 16, 32, 64]},
    'memory': {'update_every': [4, 8, 16], 'max_chars': [512, 1024, 2048]},
    'planning': {'replan_every': [5, 10, 15, 25, 50]},
    'review': {'repeat_threshold': [3, 5, 8], 'no_effect_threshold': [2, 3, 5]},
}
MAX_MANAGEMENT_CALLS = 8
MAX_MANAGEMENT_OUTPUT_TOKENS = 1024


def validate_organization(policy):
    if not isinstance(policy, dict) or not set(policy) <= set(CAPABILITIES):
        raise ValueError('Unsupported organization direction')
    for direction, config in policy.items():
        schema = CAPABILITIES[direction]
        if not isinstance(config, dict) or set(config) != set(schema):
            raise ValueError('Each direction must specify its complete executable configuration')
        if any(type(config[key]) is not int or config[key] not in values for key, values in schema.items()):
            raise ValueError('Organization parameters must belong to the declared host capabilities')


def validate_operations(plan, current):
    validate_organization(current)
    if not isinstance(plan, dict) or set(plan) != {'roadmap', 'actions', 'rationale'}:
        raise ValueError('Return roadmap, actions and rationale')
    if not isinstance(plan['rationale'], str) or not plan['rationale'].strip():
        raise ValueError('A train-supported rationale is required')
    roadmap = plan['roadmap']
    if not isinstance(roadmap, list) or not 1 <= len(roadmap) <= len(CAPABILITIES):
        raise ValueError('Plan one or more independent organization directions')
    seen = set()
    for item in roadmap:
        if (not isinstance(item, dict) or set(item) != {'direction', 'goal', 'evidence'}
                or item['direction'] not in CAPABILITIES or item['direction'] in seen
                or any(not isinstance(item[k], str) or not item[k].strip() or len(item[k]) > 1500
                       for k in ('goal', 'evidence'))):
            raise ValueError('Roadmap entries need unique supported directions and train evidence')
        seen.add(item['direction'])
    actions = plan['actions']
    if not isinstance(actions, list) or not 1 <= len(actions) <= len(CAPABILITIES):
        raise ValueError('Return one or more explicit organization operations')
    touched = set()
    for action in actions:
        if not isinstance(action, dict) or set(action) != {'action', 'direction', 'reason'}:
            raise ValueError('An operation needs action, direction and reason only')
        kind, direction = action['action'], action['direction']
        if kind not in {'add', 'modify', 'delete', 'no_op'} or not isinstance(direction, str):
            raise ValueError('Unknown organization operation')
        if direction in touched or not isinstance(action['reason'], str) or not action['reason'].strip():
            raise ValueError('Each direction has at most one atomic operation and needs a reason')
        touched.add(direction)
        if direction == '*' and kind == 'no_op' and len(actions) == 1:
            continue
        if direction not in seen:
            raise ValueError('Every edited direction must be present in the roadmap')
        if kind == 'add' and direction in current:
            raise ValueError('Add requires an absent direction')
        if kind != 'add' and direction not in current:
            raise ValueError('Modify/delete/no_op requires an existing direction')


def apply_organization(current, plan, payload):
    validate_operations(plan, current)
    required = {a['direction'] for a in plan['actions'] if a['action'] in {'add', 'modify'}}
    if not isinstance(payload, dict) or set(payload) != {'edits'} or not isinstance(payload['edits'], dict):
        raise ValueError('Return an edits object keyed by direction')
    if set(payload['edits']) != required:
        raise ValueError('Materialize exactly the planned add/modify directions')
    candidate = deepcopy(current)
    for action in plan['actions']:
        direction = action['direction']
        if action['action'] == 'delete':
            del candidate[direction]
        elif action['action'] in {'add', 'modify'}:
            candidate[direction] = deepcopy(payload['edits'][direction])
    validate_organization(candidate)
    return candidate


class OrganizationState:
    """Plan actual management calls without choosing or changing environment actions."""

    def __init__(self, policy):
        validate_organization(policy)
        self.policy = deepcopy(policy)
        self.notes = {}
        self.calls = 0
        self.output_tokens = 0
        self.last_action = None
        self.repeat_count = 0
        self.no_effect_count = 0
        self.last_review_step = -1

    def requests(self, completed_steps):
        jobs = []
        planning = self.policy.get('planning')
        memory = self.policy.get('memory')
        review = self.policy.get('review')
        if planning and completed_steps % planning['replan_every'] == 0:
            jobs.append('planning')
        if memory and completed_steps > 0 and completed_steps % memory['update_every'] == 0:
            jobs.append('memory')
        if (review and completed_steps != self.last_review_step
                and (self.repeat_count >= review['repeat_threshold']
                     or self.no_effect_count >= review['no_effect_threshold'])):
            jobs.append('review')
        # Every enabled direction receives a chance before another repeats.
        jobs.sort(key=lambda kind: (kind in self.notes, ['review', 'memory', 'planning'].index(kind)))
        return jobs[:max(0, MAX_MANAGEMENT_CALLS - self.calls)]

    def record(self, kind, content, completed_steps, output_tokens=0):
        if self.calls >= MAX_MANAGEMENT_CALLS:
            raise ValueError('Management call budget exhausted')
        limit = self.policy.get('memory', {}).get('max_chars', 2048) if kind == 'memory' else 2048
        self.notes[kind] = content[:limit]
        self.calls += 1
        self.output_tokens += output_tokens
        if kind == 'review':
            self.last_review_step = completed_steps
            self.repeat_count = self.no_effect_count = 0

    def feedback(self, action, observation, format_error=False):
        self.repeat_count = self.repeat_count + 1 if action == self.last_action else 1
        self.last_action = action
        no_effect = format_error or 'nothing happens' in observation.casefold()
        self.no_effect_count = self.no_effect_count + 1 if no_effect else 0
