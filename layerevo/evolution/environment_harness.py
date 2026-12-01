"""Environment-side L2 v1.0 candidates and an evidence-driven revision loop."""

import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path


PROMPT = '''Design a training environment harness from observed failures. Return only
rules_code, in_env_actions, rationale. rules_code defines class _Rules(Rules), overriding
filter_action(action, env_state), modify_transition(action, raw_response, env_state), or
filter_observation(obs, env_state). Available names: Rules, Action, Blocked, Observation,
EnvResponse. No imports; no access to inner environments or verifiers. in_env_actions
contains {name, kwargs} actions replayed before the policy starts. Diagnose a specific
recoverable failure and explain how the mutation exercises it. Preserve the native goal
and evaluation. Follow the supplied environment constraints. Use the previous execution
feedback to repair your candidate; unchanged code is not a new experiment.'''


def validate_candidate(value):
    if not isinstance(value, dict) or set(value) != {'rules_code', 'in_env_actions', 'rationale'}:
        raise ValueError('Return rules_code, in_env_actions and rationale only')
    if not isinstance(value['rules_code'], str) or len(value['rules_code']) > 16000:
        raise ValueError('Rules source must be at most 16000 characters')
    if not isinstance(value['rationale'], str) or not 1 <= len(value['rationale']) <= 2000:
        raise ValueError('Provide a short diagnosis and intended effect')
    actions = value['in_env_actions']
    if not isinstance(actions, list) or len(actions) > 8:
        raise ValueError('Use at most eight setup actions')
    for action in actions:
        if (not isinstance(action, dict) or set(action) != {'name', 'kwargs'}
                or not isinstance(action['name'], str) or not action['name']
                or not isinstance(action['kwargs'], dict)):
            raise ValueError('Each setup action needs name and kwargs')
    if len(json.dumps(actions)) > 8000:
        raise ValueError('Setup actions exceed the payload budget')
    source = value['rules_code'].strip()
    if not source:
        return
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.ClassDef):
        raise ValueError('Rules source must contain one class only')
    cls = tree.body[0]
    if (cls.name != '_Rules' or len(cls.bases) != 1 or not isinstance(cls.bases[0], ast.Name)
            or cls.bases[0].id != 'Rules' or cls.decorator_list or cls.keywords):
        raise ValueError('Define class _Rules(Rules) without decorators')
    for member in cls.body:
        if isinstance(member, ast.Pass):
            continue
        if (not isinstance(member, ast.FunctionDef) or member.name not in
                {'filter_action', 'modify_transition', 'filter_observation'} or member.decorator_list):
            raise ValueError('Override only action, transition or observation hooks')
    forbidden = {'open', 'exec', 'eval', 'compile', '__import__', 'globals', 'locals',
                 'getattr', 'setattr', 'delattr', 'vars', 'input', 'breakpoint'}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise ValueError('Imports and external namespace access are forbidden')
        if isinstance(node, ast.Name) and (node.id in forbidden or node.id.startswith('__')):
            raise ValueError('Rules must use only their public hook inputs')
        if isinstance(node, ast.Attribute) and (node.attr.startswith('_') or node.attr in
                {'inner', 'session', 'evaluate', 'get_env_state', 'save_state', 'reset', 'step'}):
            raise ValueError('Direct environment or verifier access is forbidden')
    compile(tree, '<l2-v1-rules>', 'exec')


def fingerprint(candidate):
    return hashlib.sha256(json.dumps({key: candidate[key] for key in
        ('rules_code', 'in_env_actions')}, sort_keys=True).encode()).hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def evolve(propose, evaluate, baseline_traces, context, output, max_repairs=3):
    """Callbacks supply the model and environment without importing their dependencies."""
    if not baseline_traces or any(row.get('split') != 'train' for row in baseline_traces):
        raise ValueError('Designer evidence must consist only of training trajectories')
    if not 0 <= max_repairs <= 4:
        raise ValueError('Use at most four repairs (five total attempts)')
    output = Path(output)
    input_record = {'baseline_traces': baseline_traces, 'context': context, 'max_repairs': max_repairs}
    if (output / 'input.json').exists():
        previous = json.loads((output / 'input.json').read_text())
        if previous != input_record:
            same_evidence = all(previous[key] == input_record[key] for key in ('baseline_traces', 'context'))
            if not same_evidence or max_repairs < previous['max_repairs']:
                raise ValueError('Use a new directory when designer evidence or constraints change')
            if (output / 'result.json').exists():
                return json.loads((output / 'result.json').read_text())
            save(output / 'attempt_limit_upgrade.json', {'previous': previous['max_repairs'] + 1,
                'new': max_repairs + 1, 'cached_attempts_preserved': True})
    save(output / 'input.json', input_record)
    if (output / 'result.json').exists():
        return json.loads((output / 'result.json').read_text())
    history, seen = [], set()
    for index in range(max_repairs + 1):
        folder = output / f'candidate{index:02d}'
        if (folder / 'feedback.json').exists():
            feedback = json.loads((folder / 'feedback.json').read_text())
            candidate = json.loads((folder / 'candidate.json').read_text())
        else:
            request = {'baseline_traces': baseline_traces, 'context': context, 'history': history}
            save(folder / 'request.json', request)
            candidate = None
            try:
                candidate = propose(PROMPT, deepcopy(request))
                save(folder / 'candidate.json', candidate)
                validate_candidate(candidate)
                digest = fingerprint(candidate)
                if digest in seen:
                    raise ValueError('Candidate code and setup are unchanged')
                feedback = evaluate(deepcopy(candidate), folder)
                if not isinstance(feedback, dict) or type(feedback.get('accepted')) is not bool:
                    raise ValueError('Evaluator must return an explicit accepted flag')
            except (ValueError, SyntaxError, RuntimeError, TimeoutError) as error:
                if candidate is None and hasattr(error, 'managed_spec'):
                    candidate = {'proposed_spec': error.managed_spec}
                feedback = {'accepted': False, 'error': f'{type(error).__name__}: {error}'}
            save(folder / 'candidate.json', candidate)
            save(folder / 'feedback.json', feedback)
        try:
            seen.add(fingerprint(candidate))
        except (KeyError, TypeError):
            pass
        history.append({'candidate': candidate, 'feedback': feedback})
        if feedback['accepted']:
            result = {'version': 'L2 v1.0', 'accepted': True, 'candidate': candidate,
                      'feedback': feedback, 'repairs': index, 'evaluation_scope': context.get('scope', 'training trials')}
            save(output / 'result.json', result)
            return result
    result = {'version': 'L2 v1.0', 'accepted': False, 'history': history, 'repairs': max_repairs}
    save(output / 'result.json', result)
    return result
