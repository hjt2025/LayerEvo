import os
from pathlib import Path

import pytest

from recipe.alfworld import replica_baselines as runner
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.asyncio
async def test_paired_baselines_are_isolated_three_runs_and_resume_without_new_calls(tmp_path, monkeypatch):
    calls = []
    async def evaluate(phase, **kwargs):
        group = phase.parent.parent.name
        assert kwargs['shared'] and kwargs['concurrency'] == 2
        assert kwargs['split'] == 'test' and kwargs['samples_per_task'] == 1
        assert kwargs['state'] == {**runner.arms.RAW, 'omit_initial_skill': True}
        assert os.environ['LAYEREVO_INFERENCE_BASE_URL'] == {
            'dual4090d': 'http://127.0.0.1:18095/v1', 'single4090': 'http://127.0.0.1:18096/v1'}[group]
        calls.append((group, kwargs['seed']))
        passed = (30 if group == 'dual4090d' else 28) + (kwargs['seed'] - 6000) * 4
        write(phase / 'summary.json', {'state': 'complete', 'total': 134, 'errors': 0,
            'passed': passed, 'accuracy': passed / 134})
    monkeypatch.setattr(runner.text_baseline, 'evaluate', evaluate)
    for group, port in [('dual4090d', 18095), ('single4090', 18096)]:
        await runner.run(tmp_path, group, f'http://127.0.0.1:{port}/v1')
        await runner.run(tmp_path, group, f'http://127.0.0.1:{port}/v1')
    assert calls == [(g, s) for g in ['dual4090d', 'single4090'] for s in [6000, 6001, 6002]]
    result = read(tmp_path / 'comparison.json')
    assert result['complete'] and result['paired_passed_differences'] == [2, 2, 2]
    assert result['groups']['dual4090d']['mean_passed'] == 34


@pytest.mark.asyncio
async def test_infrastructure_replay_is_whole_phase_and_bounded(tmp_path, monkeypatch):
    calls = []
    async def evaluate(phase, **kwargs):
        calls.append(phase)
        write(phase / 'summary.json', {'state': 'complete_with_infrastructure_errors',
            'total': 134, 'errors': 2, 'passed': 30, 'accuracy': 30 / 134})
    monkeypatch.setattr(runner.text_baseline, 'evaluate', evaluate)
    await runner.run(tmp_path, 'dual4090d', 'http://127.0.0.1:18095/v1')
    assert [p.name for p in calls] == ['attempt01', 'attempt02']
    assert read(tmp_path / 'dual4090d/status.json')['state'] == 'failed_infrastructure_replay_limit'
    assert not (tmp_path / 'dual4090d/summary.json').exists()


@pytest.mark.asyncio
async def test_adaptive_worker_supplies_live_episode_limiter(tmp_path, monkeypatch):
    write(tmp_path / 'dual4090d_admission.json', {'limit': 4})
    calls = []
    async def evaluate(phase, **kwargs):
        limiter = kwargs['episode_limiter']
        assert limiter.limit == 4
        async with limiter:
            assert limiter.active == 1
        calls.append(phase)
        write(phase / 'summary.json', {'state': 'complete', 'total': 134, 'errors': 0,
            'passed': 34, 'accuracy': 34 / 134})
    monkeypatch.setattr(runner.text_baseline, 'evaluate', evaluate)
    await runner.run(tmp_path, 'dual4090d', 'http://127.0.0.1:18095/v1', concurrency=4, adaptive=True)
    assert len(calls) == 3 and read(tmp_path / 'dual4090d/manifest.json')['adaptive_concurrency']
