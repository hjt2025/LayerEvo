import pytest

from recipe.alfworld import run_l1_variant as runner
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.parametrize('version', ['v3'])
@pytest.mark.asyncio
async def test_variants_wait_for_predecessor_and_resume_completed_three_epoch_runs(tmp_path, monkeypatch, version):
    root, previous = tmp_path / version, tmp_path / 'previous'
    first = tmp_path / 'v0/L1/epoch01/train'
    events = []
    async def sleep(seconds):
        assert read(root / 'status.json')['state'] == 'waiting_for_predecessor'
        events.append('wait')
        write(previous / 'summary.json', {'state': 'complete'})
    async def sequence(*args, **kwargs):
        module = runner.wiki_l1 if version == 'v3' else runner.document_l1
        assert args[4] == 3 and args[3]['skills'] == '' and args[3]['omit_initial_skill']
        assert kwargs['analyses_fn'] is module.analyses and kwargs['evolve_fn'] is module.evolve
        assert kwargs['first_train_source'] == first
        events.append('run')
        return []
    monkeypatch.setattr(runner.asyncio, 'sleep', sleep)
    monkeypatch.setattr(runner, 'sequence', sequence)
    await runner.run(root, version, previous, first)
    assert events == ['wait', 'run']
    assert read(root / 'manifest.json')['protocol']['initial_skill'] is None
    assert read(root / 'status.json')['state'] == 'complete'
    await runner.run(root, version, previous, first)
    assert events == ['wait', 'run']
