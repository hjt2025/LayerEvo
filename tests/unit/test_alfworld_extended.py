from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, extended
from recipe.agent_benchmarks.run_suite import read, write


def test_rule_edit_preserves_untouched_rules_and_supports_modify_delete():
    rules = [{'id': 'r001', 'text': 'Keep this useful rule exactly unchanged.'},
             {'id': 'r002', 'text': 'An incorrect old rule to replace.'},
             {'id': 'r003', 'text': 'A redundant rule to remove entirely.'}]
    plan = {'actions': [{'action': kind, 'rule_id': key, 'reason': 'Train evidence'}
                        for kind, key in [('modify', 'r002'), ('delete', 'r003'), ('add', 'new1')]],
            'rationale': 'Correct train-observed failures'}
    result = arms.apply_rules(plan, {'edits': [
        {'rule_id': 'r002', 'text': 'Check observed object state before performing transformations.'},
        {'rule_id': 'new1', 'text': 'Use observed names verbatim in environment commands.'}]}, rules)
    assert result[0] == rules[0]
    assert [r['id'] for r in result] == ['r001', 'r002', 'r004']
    assert result[1]['text'].startswith('Check observed')


def test_cross_selection_and_layer_freeze():
    records = [{'epoch': e, 'test': {'passed': p}} for e, p in [(1, 70), (2, 74), (3, 74), (4, 61)]]
    assert extended.best_epoch(records)['epoch'] == 2
    initial = {**arms.RAW, 'workflow': {'history_turns': 16}}
    extended.preserved_layers('L1', initial, {**initial, 'skills': 'New rules'})
    with pytest.raises(ValueError, match='fixed layer'):
        extended.preserved_layers('L1', initial, arms.RAW)


@pytest.mark.asyncio
async def test_six_epochs_resample_current_policy_despite_score_decline_and_resume(tmp_path, monkeypatch):
    events = []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): assert adapter is None
    async def sample(output, split, state, samples):
        events.append((output.parent.name, split, state['skills'], state['workflow']))
        return {'total': 312 if split == 'train' else 134,
                'passed': 80 - int(output.parent.name[-2:]), 'errors': 0}
    async def analyses(*args): return []
    async def evolve(layer, reflector, insights, output, current=None):
        return {**current, 'skills': current['skills'] + ' updated'}
    monkeypatch.setattr(extended, 'DualBackend', Backend)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda *args: None)
    monkeypatch.setattr(arms, 'analyses', analyses)
    monkeypatch.setattr(arms, 'evolve', evolve)
    monkeypatch.setattr(arms, 'ModelSelfReflector', lambda **kwargs: None)
    initial = {**arms.RAW, 'workflow': {'history_turns': 16}}
    records = await extended.sequence(tmp_path, 'cross', 'L1', initial, 6)
    assert len(records) == 6 and len(events) == 12
    assert [e[2] for e in events if e[1] == 'train'] == [' updated' * i for i in range(6)]
    assert all(e[3] == initial['workflow'] for e in events)
    assert read(tmp_path / 'cross/best.json')['epoch'] == 1
    # Existing updates and samples resume under their recorded parents.
    events.clear()
    again = await extended.sequence(tmp_path, 'cross', 'L1', initial, 6)
    assert again == records
    assert read(tmp_path / 'cross/epochs.json') == records
