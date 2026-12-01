import asyncio
import json

import pytest

from recipe.agent_benchmarks import officeqa_rounds40 as runner
from recipe.agent_benchmarks.run_suite import read, write


def source(tmp_path):
    root = tmp_path/'original'
    splits = {'train': [f't{i}' for i in range(50)],
              'val': [f'v{i}' for i in range(24)],
              'test': [f'e{i}' for i in range(172)]}
    write(root/'splits.json', splits)
    for name in ['split_manifest.json', 'manifest.json', 'train_items.json',
                 'val_items.json', 'test_items.json']:
        write(root/name, {})
    return root


def test_rounds40_rejects_default_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.office, 'MAX_TOOL_TURNS', 24)
    with pytest.raises(ValueError, match='requires'):
        runner.prepare_source(tmp_path/'new', source(tmp_path))


def test_fresh_baseline_precedes_all_three_independent_arms(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.office, 'MAX_TOOL_TURNS', 40)
    original = source(tmp_path)
    root = tmp_path/'new'
    events = []

    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): pass

    async def phase(output, ids, policy, samples, label):
        assert not policy['skills'] and not policy['skill_entries']
        assert len(ids) == 172 and samples == 1
        events.append('baseline')
        result = {'state': 'complete', 'total': 172, 'passed': 30, 'errors': 0}
        write(output/'summary.json', result)
        return result

    async def arm(output, after, **kwargs):
        assert events[0] == 'baseline' and read(after)['state'] == 'complete'
        assert kwargs['benchmarks'] == ['officeqa']
        assert 'reuse_from' not in kwargs
        assert read(kwargs['sources']['officeqa']/'baseline/summary.json')['passed'] == 30
        assert kwargs['child_label'] in {f'v{x}_40rounds_20261125' for x in ['23', '24', '25']}
        events.append(kwargs['variant'])
        return {'state': 'complete'}

    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(runner.office, 'phase', phase)
    monkeypatch.setattr(runner.skillopt_v21, 'run', arm)
    result = asyncio.run(runner.run(root, original))
    assert events == ['baseline', 'v2.3', 'v2.4', 'v2.5']
    assert result['state'] == 'complete'
    assert not (root/'source/epoch01').exists()
    assert json.loads((root/'protocol.json').read_text())['max_tool_turns'] == 40
