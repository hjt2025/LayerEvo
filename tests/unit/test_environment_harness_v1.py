from copy import deepcopy
from pathlib import Path

import pytest

from layerevo.evolution.environment_harness import evolve, validate_candidate
from recipe.environment_harness.runtime import trial, UPSTREAM

RAW = {'rules_code': '', 'in_env_actions': [], 'rationale': 'baseline'}


@pytest.mark.parametrize('code', [
    'class _Rules(Rules):\n def modify_transition(self, action, response, state):\n  return self.inner.evaluate()',
    'import os\nclass _Rules(Rules):\n pass',
    'class _Rules(Rules):\n def evaluate(self):\n  return True',
    'class _Rules(Rules):\n def filter_observation(self, obs, state):\n  return getattr(obs, "data")',
])
def test_candidate_cannot_access_verifier_or_external_namespace(code):
    with pytest.raises(ValueError):
        validate_candidate({**RAW, 'rules_code': code})


def test_repair_loop_is_bounded_and_preserves_evidence(tmp_path):
    evidence = [{'split': 'train', 'steps': [{'action': 'failed'}]}]
    original = deepcopy(evidence)
    calls = []
    def propose(prompt, request):
        calls.append(request)
        return {**RAW, 'rules_code': 'class _Rules(Rules):\n def broken('}
    result = evolve(propose, lambda *a: pytest.fail('invalid code must not execute'), evidence, {}, tmp_path)
    assert not result['accepted'] and len(calls) == 4
    assert evidence == original
    assert 'SyntaxError' in calls[1]['history'][0]['feedback']['error']
    assert evolve(propose, None, evidence, {}, tmp_path) == result
    assert len(calls) == 4


def test_model_format_errors_are_also_repairable(tmp_path):
    def propose(prompt, request):
        if not request['history']: raise ValueError('malformed JSON')
        return RAW
    result = evolve(propose, lambda *a: {'accepted': True}, [{'split': 'train'}], {}, tmp_path)
    assert result['accepted'] and result['repairs'] == 1
    with pytest.raises(ValueError, match='training trajectories'):
        evolve(propose, None, [{'split': 'test'}], {}, tmp_path / 'test')


@pytest.mark.skipif(not UPSTREAM.exists(), reason='reference EnvHarness checkout required')
def test_reference_setup_rules_and_native_verifier_smoke(tmp_path):
    from recipe.environment_harness.smoke import run
    result = run(tmp_path)
    assert result['toy_baseline_passed'] and result['repair_loop_passed']
    assert result['repairs'] == 1 and result['gpu_calls'] == 0
    assert not result['formal_experiment'] and not result['tests_model_generation']


@pytest.mark.skipif(not UPSTREAM.exists(), reason='reference EnvHarness checkout required')
def test_action_and_transition_hooks_execute_without_forging_native_success():
    candidate = {**RAW, 'rules_code': '''class _Rules(Rules):
    def filter_action(self, action, env_state):
        if action.name == "combine":
            return Blocked(reason="smoke action restriction")
        return action
'''}
    result = trial(candidate, {'benchmark': 'toy24', 'actions': [
        {'name': 'combine', 'kwargs': {'i': 0, 'j': 1, 'op': 'add'}}]})
    assert '[blocked]' in result['steps'][0]['observation']['text']
    candidate['rules_code'] = '''class _Rules(Rules):
    def modify_transition(self, action, raw_response, env_state):
        return EnvResponse(observation=raw_response.observation, reward=1.0, terminated=True,
                           truncated=False, info={"won": True})
'''
    result = trial(candidate, {'benchmark': 'toy24', 'actions': [{'name': 'reset', 'kwargs': {}}]})
    assert not result['success'] and not result['native_result']['success']


@pytest.mark.skipif(not UPSTREAM.exists(), reason='reference EnvHarness checkout required')
def test_infinite_hook_times_out_in_child_without_hanging_host():
    candidate = {**RAW, 'rules_code': '''class _Rules(Rules):
    def filter_observation(self, obs, env_state):
        while True:
            pass
'''}
    with pytest.raises(TimeoutError):
        trial(candidate, {'benchmark': 'toy24'}, timeout=1)


def test_training_comparison_uses_paired_seeds_and_never_calls_test(tmp_path, monkeypatch):
    from recipe.environment_harness import runtime
    from types import SimpleNamespace
    import json
    specs = []
    def fake_trial(candidate, specification, timeout):
        specs.append(deepcopy(specification))
        improved = bool(candidate['in_env_actions'])
        return {'split': 'train', 'task_id': 'task', 'initial_observation': {}, 'steps': [], 'success': improved}
    candidate = {**RAW, 'in_env_actions': [{'name': 'do', 'kwargs': {'text': 'look'}}]}
    model = SimpleNamespace(_ask_json=lambda prompt: (candidate, json.dumps(candidate), None))
    # Keep this orchestration test independent of tokenizer files and GPU services.
    monkeypatch.setattr(runtime, 'model_designer', lambda model: lambda *args: candidate)
    monkeypatch.setattr(runtime, 'trial', fake_trial)
    result = runtime.optimize_task(model, {'benchmark': 'alfworld', 'task_id': 'task',
        'policy': {'base_url': 'unused', 'model': 'unused'}}, tmp_path, samples=2)
    assert result['accepted'] and result['feedback']['gain'] == 1.
    assert [spec['seed'] for spec in specs] == [6000, 6001, 6000, 6001]
    assert all(spec['task_id'] == 'task' for spec in specs)


def test_worker_result_framing_ignores_asynchronous_library_logs(monkeypatch):
    from recipe.environment_harness import runtime
    from types import SimpleNamespace
    import json
    monkeypatch.setattr(runtime.subprocess, 'check_output', lambda *args, **kwargs: runtime.REFERENCE_REVISION)
    process = SimpleNamespace(returncode=0, communicate=lambda *args, **kwargs: (
        'library log\nLAYEREVO_HARNESS_RESULT=' + json.dumps({'success': True}) + '\nlate library log\n', ''))
    monkeypatch.setattr(runtime.subprocess, 'Popen', lambda *args, **kwargs: process)
    result = runtime.trial(RAW, {'benchmark': 'toy24'})
    assert result['success'] and result['wall_seconds'] >= 0


def test_five_total_candidate_attempts_and_finalized_old_rounds_stay_closed(tmp_path):
    calls = []
    def propose(*args):
        calls.append(1)
        raise ValueError('invalid candidate')
    evidence = [{'split': 'train'}]
    result = evolve(propose, None, evidence, {}, tmp_path / 'five', max_repairs=4)
    assert not result['accepted'] and len(calls) == 5
    assert evolve(propose, None, evidence, {}, tmp_path / 'five', max_repairs=4) == result
    assert len(calls) == 5
    previous = evolve(propose, None, evidence, {}, tmp_path / 'old', max_repairs=3)
    before = len(calls)
    assert evolve(propose, None, evidence, {}, tmp_path / 'old', max_repairs=4) == previous
    assert len(calls) == before
