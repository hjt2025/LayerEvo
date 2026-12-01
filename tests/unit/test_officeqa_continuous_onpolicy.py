from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import officeqa_onpolicy as runner
from recipe.agent_benchmarks.optimize_officeqa_l1 import RETRIEVAL, CALCULATION
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.asyncio
@pytest.mark.parametrize('layer', ['L1', 'L2'])
async def test_epoch1_reuses_baseline_and_poor_epoch_still_drives_next_update(tmp_path, monkeypatch, layer):
    raw = {'skills': '', 'workflow': {}, 'adapter': None}
    ids = ['a', 'b']
    write(tmp_path / 'baseline_train/run_config.json', {'split': 'train', 'ids': ids, 'policy': raw})
    baseline = [{'uid': key, 'split': 'train', 'passed': key == 'a', 'exit_reason': 'done'} for key in ids]
    write(tmp_path / 'baseline_train/results.json', baseline)
    write(tmp_path / 'paired_baseline_test/results.json', baseline)
    events, inputs, updates = [], [], []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter=None): assert adapter is None
    async def phase(root, name, split, state, output, **kwargs):
        events.append((split, state))
        write(output / 'run_config.json', {'split': split, 'ids': ids, 'policy': state})
        write(output / 'results.json', [{'uid': key, 'split': split, 'passed': False,
                                        'exit_reason': 'done'} for key in ids])
    async def analyze(*args): return []
    async def ask(reflector, prompt, path, validate):
        number = len(updates) + 1
        payload = {'layer': layer, 'rationale': 'update regardless of poor score'}
        if layer == 'L1': payload['skills'] = RETRIEVAL + CALCULATION + '\nRevision ' + str(number)
        else: payload['workflow'] = {'history_turns': 16 if number == 1 else 8, 'loop_threshold': 5}
        validate(payload)
        updates.append(payload)
        return payload
    async def update_rules(reflector, skill, workflow, insights, directory, rules=None):
        assert workflow == {}
        payload = await ask(reflector, '', directory / 'plan.json', runner.validate_skill)
        return {**payload, 'rules': [{'id': 'r001', 'text': payload['skills']}],
                'operations': [{'action': 'add' if not skill else 'modify', 'rule_id': 'r001'}],
                'edits': [], 'consistency_review': {'consistent': True, 'conflicts': []}, 'accepted_attempt': 1}
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(runner, 'ModelSelfReflector', lambda **kwargs: None)
    monkeypatch.setattr(runner, 'phase', phase)
    monkeypatch.setattr(runner, 'analyze', analyze)
    monkeypatch.setattr(runner, 'ask', ask)
    monkeypatch.setattr(runner, 'update_rules', update_rules)
    monkeypatch.setattr(runner, 'tokenizer', lambda: SimpleNamespace(encode=lambda s: [1]))
    monkeypatch.setattr(runner, 'load_tasks', lambda *args: [SimpleNamespace(uid=key) for key in ids])
    monkeypatch.setattr(runner, 'paired_test', lambda *args: {'candidate_passed': 0, 'net_gain': -1})
    await runner.run_epoch(tmp_path, layer, 1)
    first = read(tmp_path / 'epoch0001/complete.json')
    assert [event[0] for event in events] == ['test']  # No new rollout in epoch1.
    assert first['baseline_roll_reused'] and first['train_passed'] == 1
    assert first['test_comparison']['net_gain'] == -1
    await runner.run_epoch(tmp_path, layer, 2)
    second = read(tmp_path / 'epoch0002/complete.json')
    assert [event[0] for event in events] == ['test', 'train', 'test']
    assert events[1][1] == first['output_state'] == second['input_state']
    assert second['train_passed'] == 0 and not second['baseline_roll_reused']
    assert second['output_state'] != first['output_state']
    assert second['output_state']['adapter'] is None
    assert (second['output_state']['workflow'] == {}) if layer == 'L1' else (second['output_state']['skills'] == '')
    assert len(updates) == 2
