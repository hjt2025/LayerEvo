import asyncio
from pathlib import Path
from recipe.agent_benchmarks import alfworld_cloud_suite as suite
from recipe.agent_benchmarks.run_suite import read, write


def test_remaining_l1_queue_passes_a_path_for_cold_trajectory_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, 'RUNS', tmp_path)
    skill = tmp_path / 'skill.md'; skill.write_text('frozen skill')
    monkeypatch.setattr(suite, 'V17_SKILL_PATH', skill)
    source = tmp_path / 'source'; reuse = tmp_path / 'v29'
    write(source / 'baseline/summary.json', {'state': 'complete'})
    async def ensure(): return source
    monkeypatch.setattr(suite, 'ensure_alfworld_source', ensure)
    called = []
    async def run(root, after, **kwargs):
        assert isinstance(kwargs['reuse_from'], Path)
        assert kwargs['reuse_from'] == reuse
        called.append(kwargs['variant'])
        write(tmp_path / f'alfworld_l1_{kwargs["child_label"]}/summary.json',
              {'state': 'complete', 'selected_test_score': 40})
    monkeypatch.setattr(suite.skillopt_v21, 'run', run)
    result = asyncio.run(suite.run_suite(tmp_path / 'queue', phase1_arms=(),
        phase2_variants=('v2.4', 'v2.6', 'v2.1'), reuse_source=reuse))
    assert called == ['v2.4', 'v2.6', 'v2.1']
    assert result['state'] == 'complete' and not result['errors']
    result = asyncio.run(suite.run_suite(tmp_path / 'queue', phase1_arms=(),
        phase2_variants=('v2.4', 'v2.6', 'v2.1'), reuse_source=reuse))
    assert len(called) == 3  # Completed runs are never rerun.


def test_alfworld_reuse_accepts_only_pinned_label_change(tmp_path):
    import hashlib
    import pytest
    from recipe.alfworld import v21_adapter as adapter
    root = tmp_path / 'epoch01/train'
    policy = {'skills': '', 'workflow': {}, 'adapter': None}
    descriptor = {'benchmark': 'alfworld', 'label': 'source-label', 'ids': ['a'], 'samples': 8,
                  'policy': policy, 'max_env_steps': adapter.MAX_ENV_STEPS,
                  'max_output_tokens': adapter.MAX_OUTPUT_TOKENS}
    write(root / 'input.json', descriptor)
    original = (root / 'input.json').read_bytes()
    write(root / 'summary.json', {'state': 'complete', 'errors': 0})
    write(tmp_path / 'trajectory_reuse.json', {'sha256': {'input.json': hashlib.sha256(original).hexdigest()}})
    assert asyncio.run(adapter.phase(root, ['a'], policy, 8, 'new-label'))['state'] == 'complete'
    assert (root / 'input.json').read_bytes() == original
    with pytest.raises(ValueError, match='policy mismatch'):
        asyncio.run(adapter.phase(root, ['a'], {**policy, 'skills': 'different'}, 8, 'new-label'))
    (tmp_path / 'trajectory_reuse.json').unlink()
    with pytest.raises(ValueError, match='policy mismatch'):
        asyncio.run(adapter.phase(root, ['a'], policy, 8, 'new-label'))


def test_external_queue_routes_reflection_to_external_endpoint(tmp_path, monkeypatch):
    from recipe.agent_benchmarks import skillopt_v21 as runner
    monkeypatch.setenv('LAYEREVO_EXTERNAL_BACKEND', '1')
    monkeypatch.setenv('LAYEREVO_INFERENCE_BASE_URL', 'http://cloud/v1')
    monkeypatch.setattr(runner, 'RUNS', tmp_path)
    async def wait(*args): pass
    monkeypatch.setattr(runner, 'wait_for', wait)
    monkeypatch.setattr(runner, 'prepare', lambda *args: None)
    async def sheet(root, after, **kwargs):
        assert kwargs['reflection_base_url'] == 'http://cloud/v1'
        write(root / 'summary.json', {'baseline': {}, 'selected_test_score': 1})
    monkeypatch.setattr(runner.sheet, 'run', sheet)
    write(tmp_path / 'ctrl/backend_state.json', {'external': True})
    result = asyncio.run(runner.run(tmp_path / 'ctrl', tmp_path / 'done',
        sources={'alfworld': tmp_path / 'source'}, variant='v2.4', benchmarks=['alfworld'], child_label='external'))
    assert result['state'] == 'complete'


def test_external_cached_run_does_not_manage_local_gpu_services(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from recipe.spreadsheet_evolution import v17 as runner
    monkeypatch.setenv('LAYEREVO_EXTERNAL_BACKEND', '1')
    monkeypatch.setattr(runner, 'DualBackend', lambda *a, **k: (_ for _ in ()).throw(AssertionError('local GPU touched')))
    monkeypatch.setattr(runner.compact_l1, 'reflector', lambda **kwargs: SimpleNamespace())
    write(tmp_path / 'done', {'state': 'complete'})
    root = tmp_path / 'run'
    write(root / 'splits.json', {'train': ['train'], 'val': [], 'test': ['test']})
    write(tmp_path / 'baseline.json', {'state': 'complete', 'errors': 0, 'total': 1, 'passed': 1})
    for epoch in (1, 2, 3):
        write(root / f'epoch{epoch:02d}/result.json', {'state': {'skills': ''}, 'selected_test_score': 1})
    asyncio.run(runner.run(root, tmp_path / 'done', split_validator=lambda _: None,
                           baseline_reference=tmp_path / 'baseline.json'))
    assert read(root / 'summary.json')['state'] == 'complete'
