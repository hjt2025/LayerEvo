import os

import pytest

from recipe.alfworld import expert_baseline as runner
from recipe.agent_benchmarks.run_suite import read, write


def reference():
    return {'state': 'complete', 'mean_accuracy': 40 / 134,
        'runs': [{'seed': seed, 'passed': 40} for seed in [6000, 6001, 6002]]}


@pytest.mark.asyncio
async def test_expert_waits_then_uses_official_prompt_and_paired_seeds_without_evolution(tmp_path, monkeypatch):
    baseline, root = tmp_path / 'baseline', tmp_path / 'expert'
    root.mkdir()
    config = tmp_path / 'admission.json'
    write(config, {'limit': 2})
    events = []
    async def sleep(_):
        assert read(root / 'status.json')['state'] == 'waiting_for_no_skill_baseline'
        events.append('wait')
        write(baseline / 'summary.json', reference())
    async def evaluate(phase, **kwargs):
        assert (baseline / 'summary.json').exists()
        assert kwargs['state'] == {**runner.arms.RAW, 'omit_initial_skill': False}
        assert kwargs['shared'] and kwargs['split'] == 'test' and kwargs['samples_per_task'] == 1
        assert kwargs['max_output_tokens'] == 4096
        assert kwargs['episode_limiter'].limit == 2
        assert os.environ['LAYEREVO_INFERENCE_BASE_URL'] == 'http://127.0.0.1:18098/v1'
        events.append(kwargs['seed'])
        write(phase / 'summary.json', {'state': 'complete', 'errors': 0, 'total': 134,
            'passed': 50, 'accuracy': 50 / 134})
    monkeypatch.setattr(runner.asyncio, 'sleep', sleep)
    monkeypatch.setattr(runner.text_baseline, 'evaluate', evaluate)
    await runner.run(root, baseline, 'http://127.0.0.1:18098/v1', config)
    assert events == ['wait', 6000, 6001, 6002]
    assert (root / 'official_skill.md').read_bytes() == runner.text_baseline.INITIAL_SKILL.read_bytes()
    manifest = read(root / 'manifest.json')
    assert manifest['evolved_layers'] == [] and manifest['training_tasks_used'] == 0
    assert runner.text_baseline.initial_skill() in runner.text_baseline.system_prompt(True)
    assert read(root / 'summary.json')['paired_passed_differences'] == [10, 10, 10]
    await runner.run(root, baseline, 'http://127.0.0.1:18098/v1', config)
    assert events == ['wait', 6000, 6001, 6002]


@pytest.mark.asyncio
async def test_expert_replays_only_whole_failed_phase_and_stops_at_two_attempts(tmp_path, monkeypatch):
    root, baseline = tmp_path / 'expert', tmp_path / 'baseline'
    root.mkdir()
    write(baseline / 'summary.json', reference())
    config = tmp_path / 'admission.json'
    write(config, {'limit': 2})
    phases = []
    async def evaluate(phase, **kwargs):
        phases.append(phase.name)
        write(phase / 'summary.json', {'state': 'complete_with_infrastructure_errors',
            'errors': 1, 'total': 134})
    monkeypatch.setattr(runner.text_baseline, 'evaluate', evaluate)
    await runner.run(root, baseline, 'http://127.0.0.1:18098/v1', config)
    assert phases == ['attempt01', 'attempt02']
    assert read(root / 'status.json')['state'] == 'failed_infrastructure_replay_limit'
    assert not (root / 'summary.json').exists()


@pytest.mark.asyncio
async def test_dual_gpu_expert_uses_matching_baseline_and_reports_correct_hardware(tmp_path, monkeypatch):
    root, baseline = tmp_path / 'expert_dual', tmp_path / 'dual4090d'
    root.mkdir()
    write(baseline / 'summary.json', reference())
    config = tmp_path / 'dual_admission.json'
    write(config, {'limit': 12})
    async def evaluate(phase, **kwargs):
        assert os.environ['LAYEREVO_INFERENCE_BASE_URL'] == 'http://127.0.0.1:18097/v1'
        assert kwargs['state']['omit_initial_skill'] is False
        assert kwargs['episode_limiter'].limit == 12
        write(phase / 'summary.json', {'state': 'complete', 'errors': 0, 'total': 134,
            'passed': 60, 'accuracy': 60 / 134})
    monkeypatch.setattr(runner.text_baseline, 'evaluate', evaluate)
    await runner.run(root, baseline, 'http://127.0.0.1:18097/v1', config, group='dual4090d')
    manifest = read(root / 'manifest.json')
    assert manifest['hardware'] == ['local RTX4090D', 'lab RTX4090D']
    assert manifest['baseline'] == str(baseline)
    assert read(root / 'summary.json')['paired_passed_differences'] == [20, 20, 20]
