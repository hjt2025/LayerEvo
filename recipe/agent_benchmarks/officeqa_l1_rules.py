"""Auditable rule edits with a separate whole-rule consistency review."""

import json
import re
import statistics

from recipe.agent_benchmarks.optimize_officeqa_l1 import CALCULATION, validate_skill
from recipe.agent_benchmarks.run_suite import ask, read, write
from recipe.agent_benchmarks.provider import tokenizer


def rule_list(skill):
    if not skill.strip():
        return []
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])|\n+', skill.strip())
    return [{'id': f'r{index:03d}', 'text': text.strip()} for index, text in
            enumerate((part for part in sentences if part.strip()), 1)]


def render_rules(rules):
    return '\n'.join(f"- [{rule['id']}] {rule['text']}" for rule in rules)


def validate_plan(plan, rules):
    if set(plan) != {'actions', 'rationale'} or not isinstance(plan['rationale'], str):
        raise ValueError('Return actions and a train-supported rationale only')
    actions = plan['actions']
    if not isinstance(actions, list) or not 1 <= len(actions) <= 48:
        raise ValueError('Plan must contain 1..48 explicit add/modify/delete/no_op actions')
    known = {rule['id'] for rule in rules}
    touched = set()
    for action in actions:
        if set(action) != {'action', 'rule_id', 'reason'}:
            raise ValueError('First plan actions only: action, rule_id, reason; no replacement text yet')
        kind, key = action['action'], action['rule_id']
        if kind not in {'add', 'modify', 'delete', 'no_op'} or not isinstance(key, str):
            raise ValueError('Unsupported rule action or invalid rule ID')
        if not isinstance(action['reason'], str) or not action['reason'].strip():
            raise ValueError('Every action needs an evidence-based reason')
        if key in touched:
            raise ValueError('A rule can be touched only once per atomic update')
        touched.add(key)
        if kind == 'no_op' and key == '*':
            if len(actions) != 1:
                raise ValueError('Whole-update no_op must be the only action')
        elif kind == 'add':
            if key in known or not re.fullmatch(r'new[1-9]\d*', key):
                raise ValueError('An added rule needs a fresh new1/new2 identifier')
        elif key not in known:
            raise ValueError('Modify/delete/per-rule no_op must refer to an existing rule ID')


def apply_edits(rules, plan, payload):
    validate_plan(plan, rules)
    if set(payload) != {'edits'} or not isinstance(payload['edits'], list):
        raise ValueError('Materialization must return only an edits list')
    required = {action['rule_id'] for action in plan['actions'] if action['action'] in {'add', 'modify'}}
    edits = {}
    for edit in payload['edits']:
        if set(edit) != {'rule_id', 'text'} or edit['rule_id'] in edits:
            raise ValueError('Each add/modify has exactly one rule_id/text entry')
        if not isinstance(edit['text'], str) or not 20 <= len(edit['text'].strip()) <= 3000:
            raise ValueError('A rule must contain 20..3000 characters')
        edits[edit['rule_id']] = edit['text'].strip()
    if set(edits) != required:
        raise ValueError('Edits must match the approved add/modify actions exactly; delete/no_op has no text')
    actions = {action['rule_id']: action['action'] for action in plan['actions']}
    output = []
    for rule in rules:
        if actions.get(rule['id']) == 'delete':
            continue
        output.append({'id': rule['id'], 'text': edits.get(rule['id'], rule['text'])})
    next_id = max((int(rule['id'][1:]) for rule in rules), default=0) + 1
    for action in plan['actions']:
        if action['action'] == 'add':
            output.append({'id': f'r{next_id:03d}', 'text': edits[action['rule_id']]})
            next_id += 1
    normalized = [re.sub(r'\s+', ' ', rule['text']).casefold() for rule in output]
    if len(normalized) != len(set(normalized)):
        raise ValueError('Duplicate rules must be merged or deleted')
    skill = render_rules(output)
    if skill or rules:
        validate_skill({'layer': 'L1', 'skills': skill})
    for function in re.findall(r'\bstatistics\.([A-Za-z_]\w*)', skill):
        if not callable(getattr(statistics, function, None)):
            raise ValueError(f'Unknown statistics function: {function}')
    return output


def validate_review(payload, rules):
    if set(payload) != {'consistent', 'conflicts'} or type(payload['consistent']) is not bool:
        raise ValueError('Review must return a boolean consistent and a conflicts list')
    if not isinstance(payload['conflicts'], list):
        raise ValueError('Conflicts must be a list')
    known = {rule['id'] for rule in rules}
    for conflict in payload['conflicts']:
        if set(conflict) != {'rule_ids', 'reason'} or not isinstance(conflict['rule_ids'], list):
            raise ValueError('Each conflict identifies rule_ids and reason')
        if not conflict['rule_ids'] or not set(conflict['rule_ids']) <= known or not conflict['reason']:
            raise ValueError('Conflict must refer to existing rules and explain the contradiction')
    if payload['consistent'] != (len(payload['conflicts']) == 0):
        raise ValueError('Consistency flag and conflict list disagree')


async def update_rules(reflector, current_skill, workflow, insights, directory, rules=None):
    original = rule_list(current_skill) if rules is None else rules
    compact = [{key: str(row.get(key, ''))[:240] for key in
                ['task_id', 'outcome', 'failure_class', 'failure_cause', 'required_vs_actual', 'reusable_rule']}
               for row in insights]
    context = {'current_rules': original, 'fixed_workflow': workflow, 'train_analyses': compact,
               'tool_contract': CALCULATION}
    directory.mkdir(parents=True, exist_ok=True)
    write(directory / 'input_rules.json', original)
    correction = []
    for attempt in range(1, 9):
        folder = directory / f'attempt{attempt:02d}'
        prompt = ('Update OfficeQA L1 through explicit rule operations. FIRST decide actions only; '
            'do not rewrite the full skill. Return {"actions":[{"action":"add|modify|delete|no_op",'
            '"rule_id":"existing rNNN, fresh new1 for add, or * for whole-update no_op",'
            '"reason":"train evidence or contract conflict"}],'
            '"rationale":"reason for update"}. Use no_op to explicitly keep an existing rule. '
            'If evidence does not justify any change and the current rules are consistent, return exactly '
            'one no_op action with rule_id="*"; do not invent changes. A whole-update no_op cannot be '
            'combined with other actions and still must pass the whole-rule consistency audit. '
            'Keep useful unaffected rules unchanged. Modify or delete '
            'all incorrect, conflicting, unsupported and redundant rules, including contradictions inside '
            'one rule. No memorized answers, question IDs, literal filenames or specific years in rule text. '
            'Respect the fixed history/loop settings; never change workflow, tools, weights or budgets. '
            'Exact requested periods cannot be replaced or interpolated unless the task explicitly requests it. '
            'No test scores or test trajectories are available.\n' + json.dumps(context, ensure_ascii=False)
            + '\nPrior rejected candidate conflicts: ' + json.dumps(correction, ensure_ascii=False))
        if len(tokenizer().encode(prompt)) > 23500:
            raise ValueError('Rule planning prompt exceeds reserved context')
        plan = await ask(reflector, prompt, folder / 'plan.json', lambda value: validate_plan(value, original))
        material = ('Now implement ONLY the previously decided add/modify operations. Return '
            '{"edits":[{"rule_id":"target ID from plan","text":"complete revised single rule"}]}. '
            'No text for delete or no_op actions. Never edit untouched or no_op rules. The complete rule set must remain '
            'consistent with itself, the tool contract and fixed workflow.\n' + json.dumps({
                'current_rules': original, 'plan': plan, 'tool_contract': CALCULATION,
                'fixed_workflow': workflow, 'prior_conflicts': correction}, ensure_ascii=False))
        unchanged = all(action['action'] == 'no_op' for action in plan['actions'])
        if unchanged:
            edits = {'edits': []}
            write(folder / 'edits.json', {'payload': edits, 'skipped': 'no_op; no materialization required'})
        else:
            edits = await ask(reflector, material, folder / 'edits.json',
                              lambda value: apply_edits(original, plan, value))
        candidate = apply_edits(original, plan, edits)
        write(folder / 'candidate_rules.json', candidate)
        review_prompt = ('Independently audit ALL proposed L1 rules for internal and cross-rule contradictions, '
            'conflicts with the authoritative tool contract or fixed workflow, and task-grounding errors. '
            'Look especially for scalar versus list requirements, unsupported calculator syntax, '
            'missing-year substitution, repeated searches, mutually exclusive requirements, and scope. '
            'Check retained rules too. Acknowledge conditional rules can coexist if conditions differ. '
            'Do not judge performance or propose a preferred strategy. Return '
            '{"consistent":true,"conflicts":[]} only if no conflict remains; otherwise '
            '{"consistent":false,"conflicts":[{"rule_ids":["r001"],"reason":"specific contradiction"}]}.\n'
            + json.dumps({'rules': candidate, 'tool_contract': CALCULATION, 'fixed_workflow': workflow}, ensure_ascii=False))
        review = await ask(reflector, review_prompt, folder / 'review.json',
                           lambda value: validate_review(value, candidate))
        if review['consistent']:
            result = {'layer': 'L1', 'skills': current_skill if unchanged else render_rules(candidate), 'rationale': plan['rationale'],
                      'rules': candidate, 'operations': plan['actions'], 'edits': edits['edits'],
                      'consistency_review': review, 'accepted_attempt': attempt,
                      'validation': 'syntax, exact edit targets, duplicates, known statistics functions, whole-rule model review'}
            write(directory / 'accepted.json', result)
            return result
        correction = review['conflicts']
    raise RuntimeError('L1 consistency review failed; no rule update applied')
