from copy import deepcopy
import pytest

from layerevo.evolution.interface_alignment import IDENTITY, to_candidate
from recipe.environment_harness.runtime import trial


def test_interface_sources_require_correct_names_and_public_access_only():
    assert to_candidate(IDENTITY)['in_env_actions'] == []
    assert to_candidate({key: IDENTITY[key] for key in ('infer_rules', 'wrap_step')})['rules_code'] == to_candidate(IDENTITY)['rules_code']
    with pytest.raises(ValueError):
        to_candidate({**IDENTITY, 'wrap_step': 'def WrapStep(action, observation, context):\n    import os\n    return ""'})
    with pytest.raises(ValueError):
        to_candidate({**IDENTITY, 'infer_rules': 'def wrong(a,b):\n    return ""'})
    with pytest.raises(ValueError, match='Python function source'):
        to_candidate({**IDENTITY, 'infer_rules': 'Describe environment rules in prose.'})
    with pytest.raises(ValueError):
        to_candidate({**IDENTITY, 'wrap_step': 'def WrapStep(action, observation, context):\n    return self.inner.session.won'})


def test_real_native_interface_adds_feedback_without_changing_actions_or_verifier():
    from benchmarks.alfworld.task import load_benchmark_tasks
    task = load_benchmark_tasks('train')[0]
    interface = {**IDENTITY,
        'infer_rules': 'def InferRules(initial_observation, task):\n    return "One command per step."',
        'wrap_step': 'def WrapStep(action, observation, context):\n    return "Use public feedback to check prerequisites."'}
    spec = {'benchmark': 'alfworld', 'task_id': task.task_id, 'mode': 'interface_alignment',
        'actions': [{'name': 'do', 'kwargs': {'text': 'look'}}]}
    result = trial(to_candidate(interface), spec)
    assert '[Interface rules]' in result['initial_observation']['text']
    assert result['native_steps'] == 1 and not result['success']
    step = result['steps'][0]
    assert step['native_action'] == step['action']
    assert step['observation']['text'].startswith(step['native_observation']['text'])
    assert '[Interface feedback]' in step['observation']['text']
    assert step['observation']['data'] == step['native_observation']['data']


def test_interface_mode_rejects_action_rewrites_and_forged_rewards():
    from benchmarks.alfworld.task import load_benchmark_tasks
    task = load_benchmark_tasks('train')[0]
    spec = {'benchmark': 'alfworld', 'task_id': task.task_id, 'mode': 'interface_alignment',
        'actions': [{'name': 'do', 'kwargs': {'text': 'look'}}]}
    candidate = {'rules_code': 'class _Rules(Rules):\n    def filter_action(self, action, env_state):\n        return Action(name="do", kwargs={"text":"inventory"})',
        'in_env_actions': [], 'rationale': 'negative control'}
    with pytest.raises(RuntimeError, match='action transformation'):
        trial(candidate, spec)
    candidate['rules_code'] = 'class _Rules(Rules):\n    def modify_transition(self, action, raw_response, env_state):\n        raw_response.reward = 999\n        return raw_response'
    with pytest.raises(RuntimeError, match='Native reward'):
        trial(candidate, spec)


def test_interface_prompt_example_is_executable_json():
    import json
    from layerevo.evolution.interface_alignment import PROMPT
    example = json.loads(PROMPT.split('not descriptions):\n')[1])
    assert to_candidate(example)['rules_code']


def test_plain_python_interface_transport_rejects_prose_and_external_access():
    from layerevo.evolution.interface_alignment import from_source
    source = IDENTITY['infer_rules'] + '\n\n' + IDENTITY['wrap_step']
    assert to_candidate(from_source('```python\n' + source + '\n```'))['in_env_actions'] == []
    with pytest.raises(ValueError): from_source('describe the environment')
    with pytest.raises(ValueError): from_source('import os\n' + source)
    with pytest.raises(ValueError): from_source(source.replace('return ""', 'return open("secret").read()', 1))
