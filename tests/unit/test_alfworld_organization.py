import json
from types import SimpleNamespace

import pytest

from recipe.alfworld import text_baseline as runner, organization_evolution
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.asyncio
async def test_runtime_executes_management_calls_but_preserves_50_native_steps(tmp_path, monkeypatch):
    calls = []
    class Session:
        admissible_commands = ['look']
        initial_obs = 'Your task is to: find the object.'
        def __init__(self, path):
            self.n_steps = 0
            self.done = self.won = False
        def reset(self): return self.initial_obs
        def step(self, action):
            assert action == 'look'
            self.n_steps += 1
            self.done = self.n_steps == 50
            return 'Nothing happens.', 0., self.done
        def close(self): pass
    class Provider:
        kwargs = {'max_tokens': 4096}
        organization = {'planning': {'replan_every': 5},
            'memory': {'update_every': 4, 'max_chars': 512},
            'review': {'repeat_threshold': 3, 'no_effect_threshold': 2}}
        async def complete(self, messages, tools):
            assert tools == []
            management = 'This is an internal management call' in messages[-1].content
            calls.append('management' if management else 'actor')
            if management:
                assert self.kwargs['max_tokens'] == 1024
            elif len(calls) > 1:
                assert 'Internal runtime notes' in messages[-1].content
            return SimpleNamespace(content='Only observed facts.' if management else '<action>look</action>',
                finish_reason='stop', usage=SimpleNamespace(output_tokens=7))
    monkeypatch.setattr(runner, 'OfficialSession', Session)
    task = SimpleNamespace(task_id='case', task_type='pick', game_file='fake')
    result = await runner.run_one(task, Provider(), tmp_path)
    assert result['env_steps'] == 50 and not result['error']
    assert calls.count('actor') == 50 and calls.count('management') == 8
    assert result['management_calls'] == 8 and result['management_output_tokens'] == 56
    assert len((tmp_path / 'management.jsonl').read_text().splitlines()) == 8
    kinds = {json.loads(line)['kind'] for line in (tmp_path / 'management.jsonl').read_text().splitlines()}
    assert kinds == {'memory', 'planning', 'review'}
    assert Provider.kwargs['max_tokens'] == 4096


@pytest.mark.asyncio
async def test_direction_evolution_uses_operations_and_preserves_skill_and_weights(tmp_path, monkeypatch):
    current = {'skills': 'Fixed useful rules', 'adapter': None,
        'workflow': {'organization_version': 1, 'organization': {'context': {'history_turns': 16}}}}
    plan = {'roadmap': [{'direction': 'planning', 'goal': 'Track subgoals', 'evidence': 'Train tasks repeat actions'},
                        {'direction': 'memory', 'goal': 'Track observed facts', 'evidence': 'Train tasks forget locations'}],
        'actions': [{'action': 'add', 'direction': d, 'reason': 'Train evidence'} for d in ['planning', 'memory']],
        'rationale': 'Complementary independent state and plan management'}
    async def ask(reflector, prompt, path, validate):
        assert 'test success count' not in prompt
        value = plan if path.name == 'plan.json' else {'edits': {
            'planning': {'replan_every': 10}, 'memory': {'update_every': 8, 'max_chars': 1024}}}
        validate(value)
        write(path, value)
        return value
    monkeypatch.setattr(organization_evolution, 'ask', ask)
    monkeypatch.setattr(organization_evolution, 'tokenizer', lambda: SimpleNamespace(encode=lambda s: list(s.split())))
    state = await organization_evolution.evolve(None, [{'diagnosis': 'Repeats', 'reusable_rules': []}], current, tmp_path)
    assert state['skills'] == current['skills'] and state['adapter'] is None
    assert set(state['workflow']['organization']) == {'context', 'memory', 'planning'}
    assert read(tmp_path / 'organization_update.json')['train_only']


@pytest.mark.asyncio
async def test_broad_l2_runs_six_fresh_epochs_and_keeps_score_out_of_updates(tmp_path, monkeypatch):
    import hashlib
    from recipe.alfworld import run_organization as suite
    root, queue, priority, baseline = [tmp_path / name for name in ['run', 'queue', 'priority', 'baseline']]
    write(queue / 'status.json', {'state': 'complete'})
    write(priority / 'summary.json', {'errors': 0})
    write(baseline / 'baseline_test/summary.json', {'total': 134, 'passed': 70})
    write(baseline / 'baseline_test/manifest.json', {
        'prompt_sha256': hashlib.sha256(suite.arms.system_prompt().encode()).hexdigest(),
        'split_sha256': hashlib.sha256(__import__('pathlib').Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest()})
    events = []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): assert adapter is None
    async def sample(path, split, state, count):
        events.append((path.parent.name, split, state))
        return {'total': 312 if split == 'train' else 134,
                'passed': 80 - int(path.parent.name[-2:]), 'errors': 0}
    async def analyses(*args): return [{'diagnosis': 'Train evidence', 'reusable_rules': []}]
    async def evolve(reflector, insights, current, output, history=None):
        assert insights == [{'diagnosis': 'Train evidence', 'reusable_rules': []}]
        assert len(history) == int(output.name[-2:]) - 1
        write(output / 'organization_update.json', {'plan': {'train_only': True}})
        return {**current, 'workflow': {'organization_version': 1, 'organization': {'context': {'history_turns': 8}}}}
    monkeypatch.setattr(suite, 'DualBackend', Backend)
    monkeypatch.setattr(suite.arms, 'sample', sample)
    monkeypatch.setattr(suite.arms, 'analyses', analyses)
    monkeypatch.setattr(suite.arms, 'validate_training_actions', lambda *args: None)
    monkeypatch.setattr(suite.arms, 'ModelSelfReflector', lambda **kwargs: None)
    monkeypatch.setattr(suite, 'evolve', evolve)
    await suite.run(root, queue, priority, baseline, 6)
    assert len(events) == 12
    assert events[0][2]['workflow']['organization'] == {}
    assert all(event[2]['skills'] == '' and event[2]['adapter'] is None for event in events)
    assert read(root / 'status.json')['state'] == 'complete'
    assert read(root / 'best.json')['epoch'] == 1
    await suite.run(root, queue, priority, baseline, 6)
    assert len(events) == 12
