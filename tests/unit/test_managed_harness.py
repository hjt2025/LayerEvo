from copy import deepcopy

import pytest

from layerevo.evolution.managed_harness import compile_spec, expression
from recipe.environment_harness.runtime import trial


SPEC = {'static_rules': [{'when': 'step_count == 0', 'message': 'Use the native observations and commands.'}],
        'feedback_rules': [{'when': "action == 'look'", 'message': 'Quoted "text", apostrophe\'s and\nnewlines remain text.'}],
        'action_rewrites': []}


@pytest.mark.parametrize('source', ['output == "x"', 'len(step_count) > 0',
    'observation.__class__', 'open("secret")', 'admissible_commands.startswith("go")',
    '[x for x in observation]', 'True; reward = 1'])
def test_managed_expressions_reject_historical_failure_patterns(source):
    with pytest.raises(ValueError): expression(source, 'bool')


def test_fixed_framework_handles_quotes_types_and_native_return_values():
    from benchmarks.alfworld.task import load_benchmark_tasks
    spec = deepcopy(SPEC)
    candidate = compile_spec(spec)
    assert spec == SPEC and candidate['in_env_actions'] == []
    trace = trial(candidate, {'benchmark': 'alfworld', 'task_id': load_benchmark_tasks('train')[0].task_id,
        'mode': 'interface_alignment', 'actions': [{'name': 'do', 'kwargs': {'text': 'look'}}]})
    assert trace['native_steps'] == 1 and not trace['success']
    assert '[Interface rules]' in trace['initial_observation']['text']
    step = trace['steps'][0]
    assert step['native_action'] == step['action']
    assert step['observation']['text'].startswith(step['native_observation']['text'])
    assert step['observation']['data'] == step['native_observation']['data']


def test_only_harness_arm_can_rewrite_and_replacement_must_be_legal():
    from benchmarks.alfworld.task import load_benchmark_tasks
    value = {'action_rewrites': [{'when': 'action.strip() in admissible_commands', 'replacement': 'action.strip()'}]}
    with pytest.raises(ValueError, match='cannot rewrite'): compile_spec(value)
    candidate = compile_spec(value, allow_action_rewrites=True)
    trace = trial(candidate, {'benchmark': 'alfworld', 'task_id': load_benchmark_tasks('train')[0].task_id,
        'mode': 'environment_optimization', 'actions': [{'name': 'do', 'kwargs': {'text': ' look '}}]})
    assert trace['native_steps'] == 1
    assert trace['steps'][0]['native_action']['kwargs']['text'] == 'look'
    with pytest.raises(ValueError): compile_spec({**SPEC, 'reward': 100})
