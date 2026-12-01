"""Train-only roadmap planning and atomic edits over executable L2 directions."""

import json
from copy import copy

from layerevo.evolution.organization import (
    CAPABILITIES, MAX_MANAGEMENT_CALLS, MAX_MANAGEMENT_OUTPUT_TOKENS,
    validate_operations, apply_organization,
)
from recipe.agent_benchmarks.provider import tokenizer
from recipe.agent_benchmarks.run_suite import ask, write
from recipe.alfworld.text_baseline import system_prompt


async def evolve(reflector, insights, current, output, history=None):
    workflow = current['workflow']
    if set(workflow) != {'organization', 'organization_version'} or workflow['organization_version'] != 1:
        raise ValueError('Use an isolated organization experiment lineage')
    policy = workflow['organization']
    history = [{'roadmap': [{'direction': item['direction'], 'goal': item['goal'][:240],
                            'evidence': item['evidence'][:240]} for item in plan['roadmap']],
                'actions': [{**action, 'reason': action['reason'][:240]} for action in plan['actions']],
                'rationale': plan['rationale'][:240]} for plan in (history or [])[-3:]]
    limit = 300
    while True:
        evidence = [{**row, 'diagnosis': row['diagnosis'][:limit * 2],
                     'reusable_rules': [text[:limit] for text in row['reusable_rules'][:3]]} for row in insights]
        context = {'current_policy': policy, 'capabilities': CAPABILITIES,
                   'fixed_skill': current['skills'], 'fixed_base_protocol': system_prompt(include_initial_skill=not current.get('omit_initial_skill', False)),
                   'train_analyses': evidence, 'past_train_only_roadmaps': history,
                   'management_budget': {'calls_per_episode': MAX_MANAGEMENT_CALLS,
                                         'output_tokens_per_call': MAX_MANAGEMENT_OUTPUT_TOKENS}}
        if len(tokenizer().encode(json.dumps(context, ensure_ascii=False))) < 19500:
            break
        limit //= 2
        if limit < 24:
            raise ValueError('Cannot retain every train-task analysis in L2 synthesis')
    prompt = ('Optimize runtime ORGANIZATION, not skill text or model weights. First plan independent '
        'subdirections: context retention; periodically refreshed factual memory; initial/periodic '
        'planner calls; failure/repetition-triggered reviewer calls. Each can be added, modified, deleted '
        'or kept independently, and multiple directions can coexist. No fixed order is required. '
        'Use evidence to prioritize useful combinations and avoid redundant management calls. '
        'All management roles use the same model, visible conversation and no tools or hidden state. '
        'Only the actor executes an environment action, and there are still at most 50 environment calls. '
        'context.history_turns=0 retains all complete interactions that fit. Planning runs at step 0 '
        'and at replan_every boundaries. Memory updates every update_every completed steps. Review '
        'runs after repeated actions or consecutive format/no-effect feedback. The shared 8-call '
        'budget caps management overhead; optional roles do not change action budgets or sampling. '
        'Return {"roadmap":[{"direction":"memory","goal":"independent improvement goal",'
        '"evidence":"train observation supporting it"}],"actions":[{"action":"add|modify|delete|no_op",'
        '"direction":"supported direction or * for sole whole-update no_op","reason":"train evidence"}],'
        '"rationale":"why these edits and how they interact"}. Add requires absence; modify/delete '
        'requires presence. First plan operations only, without parameter values. Existing effective '
        'directions may remain untouched. No test scores or trajectories are supplied.\n'
        + json.dumps(context, ensure_ascii=False))
    planner = copy(reflector)
    if planner is not None:
        string = {'type': 'string', 'maxLength': 256}
        direction = {'type': 'string', 'enum': list(CAPABILITIES)}
        def obj(properties):
            return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}
        schema = obj({'roadmap': {'type': 'array', 'minItems': 1, 'maxItems': 4,
            'items': obj({'direction': direction, 'goal': string, 'evidence': string})},
            'actions': {'type': 'array', 'minItems': 1, 'maxItems': 4,
            'items': obj({'action': {'type': 'string', 'enum': ['add', 'modify', 'delete', 'no_op']},
                          'direction': {'type': 'string', 'enum': list(CAPABILITIES) + ['*']}, 'reason': string})},
            'rationale': string})
        planner.response_format = {'type': 'json_schema', 'json_schema': {'name': 'organization_plan', 'strict': True, 'schema': schema}}
    plan = await ask(planner, prompt, output / 'plan.json', lambda value: validate_operations(value, policy))
    if any(action['action'] in {'add', 'modify'} for action in plan['actions']):
        material = ('Materialize ONLY the planned add/modify directions. Return '
            '{"edits":{"memory":{"update_every":8,"max_chars":1024}}}. Include all parameter '
            'keys for each edited direction, using only allowed numeric values. Delete/no_op has no '
            'entry. Do not add strategy text, goals, task identifiers or unsupported runtime operators.\n'
            + json.dumps({'plan': plan, 'current_policy': policy, 'capabilities': CAPABILITIES}))
        payload = await ask(reflector, material, output / 'edits.json',
                            lambda value: apply_organization(policy, plan, value))
    else:
        payload = {'edits': {}}
    candidate = apply_organization(policy, plan, payload)
    # The schema itself is the executable contract: only independent optional
    # hooks with a shared fixed budget, no arbitrary instructions or code.
    write(output / 'organization_update.json', {'input_policy': policy, 'plan': plan,
          'edits': payload, 'output_policy': candidate, 'train_only': True})
    return {**current, 'workflow': {'organization_version': 1, 'organization': candidate}}
