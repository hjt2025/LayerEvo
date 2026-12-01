import hashlib

import pytest

from recipe.alfworld import continue_rl as suite
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.asyncio
async def test_append_three_epochs_preserves_parent_adapters_and_completed_history(tmp_path, monkeypatch):
    root, source, baseline = [tmp_path / name for name in ['continued', 'original', 'baseline']]
    write(source / 'status.json', {'state': 'complete'})
    write(source / 'manifest.json', {
        'prompt_sha256': hashlib.sha256(suite.arms.system_prompt().encode()).hexdigest(),
        'observation_template_sha256': hashlib.sha256(suite.arms.OBSERVATION_TEMPLATE.encode()).hexdigest()})
    old = [{'epoch': epoch, 'state': {'adapter': f'adapter{epoch}'},
            'test': {'total': 134, 'passed': 60 + epoch}} for epoch in range(1, 4)]
    write(source / 'L3_RL/epochs.json', old)
    write(source / 'L3_RL/epoch03/train/result.json', {'adapter': 'adapter3'})
    calls = []
    async def rl(run_root, baseline_root, output=None, initial_adapter=None):
        epoch = int(output.name[-2:])
        calls.append((epoch, initial_adapter))
        write(output / 'train/result.json', {'adapter': f'adapter{epoch}'})
        return {'total': 134, 'passed': 70 - epoch, 'errors': 0}
    monkeypatch.setattr(suite.arms, 'rl', rl)
    await suite.run(root, source, baseline)
    assert calls == [(4, 'adapter3'), (5, 'adapter4'), (6, 'adapter5')]
    assert read(source / 'L3_RL/epochs.json') == old
    assert [r['epoch'] for r in read(root / 'epochs.json')] == [1, 2, 3, 4, 5, 6]
    assert read(root / 'summary.json')['additional_epochs'] == 3
    await suite.run(root, source, baseline)
    assert len(calls) == 3
