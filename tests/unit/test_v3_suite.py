import asyncio
from copy import deepcopy
from pathlib import Path

import pytest

from recipe.agent_benchmarks import v3


def test_cold_start_has_no_rollout_or_test_then_two_joint_epochs(tmp_path, monkeypatch):
    splits = {'train': ['a', 'b'], 'val': ['c'], 'test': ['heldout']}
    monkeypatch.setattr(v3, 'prepare', lambda *args: splits)
    monkeypatch.setattr(v3, 'reflector', lambda *args: object())
    calls = []

    async def update(root, epoch, train, state, model, status):
        assert train == ['a', 'b', 'c']
        assert 'heldout' not in train
        calls.append(('update', epoch))
        return {**state, 'skills': f'skill-{epoch}', 'skill_memory_path': f'bank-{epoch}'}

    async def phase(root, bmk, ids, train, state, samples, label, base):
        epoch = int(root.parent.name[-2:])
        calls.append((root.name, epoch, state['skills'], state['skill_memory_path'], samples))
        assert state['skill_memory_path'] == f'bank-{epoch - 1 if samples == 8 else epoch}'
        assert ids == (train if samples == 8 else splits['test'])
        return {'state': 'complete', 'total': len(ids) * samples, 'passed': 0, 'errors': 0}

    monkeypatch.setattr(v3, 'update_l1', update)
    monkeypatch.setattr(v3, 'augmented_phase', phase)
    result = asyncio.run(v3.run_benchmark(tmp_path, 'docvqa', 'local', lambda *args: None))
    assert result['state'] == 'complete'
    assert result['epochs'][0]['test'] is None
    assert len([x for x in calls if x[0] == 'test']) == 2
    assert calls[0] == ('update', 1)
    assert all(x[1] in (2, 3) for x in calls if x[0] in ('train', 'test'))
    assert result['final_state']['skills'] == 'skill-3'  # no test-based rollback
    calls.clear()
    asyncio.run(v3.run_benchmark(tmp_path, 'docvqa', 'local', lambda *args: None))
    assert not calls


def test_no_bank_cannot_silently_become_l1_only(tmp_path, monkeypatch):
    monkeypatch.setattr(v3, 'prepare', lambda *args: {'train': ['a'], 'val': [], 'test': ['z']})
    monkeypatch.setattr(v3, 'reflector', lambda *args: object())
    async def update(*args):
        return deepcopy(v3.INITIAL)
    monkeypatch.setattr(v3, 'update_l1', update)
    with pytest.raises(ValueError, match='No training experience bank'):
        asyncio.run(v3.run_benchmark(tmp_path, 'docvqa', 'local', lambda *args: None))


@pytest.mark.parametrize('benchmark', list(v3.SOURCES))
def test_joint_retrieval_is_gated_and_uses_current_training_bank(tmp_path, monkeypatch, benchmark):
    from types import SimpleNamespace
    root = tmp_path / 'arm' / 'epoch02' / 'train'
    seen = {}
    async def lookup(folder, ids, state, seed, train, query, cache, **kwargs):
        assert state['case_memory_bank_path'] == 'current-bank'
        assert kwargs == {'dynamic': benchmark not in v3.SINGLE_TURN,
                          'compact_contrastive': True, 'min_semantic': 0.48}
        assert train == ['train']
        seen['lookup'] = True
        return {**state, '_case_memory_file': 'lookup', '_case_memory_dynamic': kwargs['dynamic']}
    async def phase(folder, ids, state, samples, label, **kwargs):
        assert state['_case_memory_file'] == 'lookup'
        return {'state': 'complete'}
    adapter = SimpleNamespace(items=lambda: {'train': {'question': 'task'}}, phase=phase)
    if benchmark == 'spreadsheetbench':
        adapter.BENCH = tmp_path
        path = tmp_path / 'data/spreadsheetbench_verified_400/dataset.json'
        v3.write(path, [{'id': 'train', 'instruction': 'task'}])
    monkeypatch.setitem(v3.skillopt_v21.ADAPTERS, benchmark, adapter)
    monkeypatch.setattr(v3, 'prepare_lookup', lookup)
    asyncio.run(v3.augmented_phase(root, benchmark, ['train'], ['train'],
                {'skill_memory_path': 'current-bank'}, 8, 'run', 'local'))
    assert seen['lookup']


def test_alfworld_empty_skill_is_rejected_even_if_bank_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(v3, 'prepare', lambda *args: {'train': ['a'], 'val': [], 'test': ['z']})
    monkeypatch.setattr(v3, 'reflector', lambda *args: object())
    async def update(*args):
        return {**deepcopy(v3.INITIAL), 'skill_memory_path': 'bank'}
    monkeypatch.setattr(v3, 'update_l1', update)
    with pytest.raises(ValueError, match='ALFWorld L1 is empty'):
        asyncio.run(v3.run_benchmark(tmp_path, 'alfworld', 'local', lambda *args: None))


def test_single_arm_shared_backend_never_restarts_replicas(tmp_path, monkeypatch):
    prepared, executed = [], []
    monkeypatch.setattr(v3, 'prepare', lambda root, benchmark: prepared.append(benchmark))
    monkeypatch.setattr(v3, 'health', lambda port: port in (18090, 18091))
    monkeypatch.setattr(v3, 'DualBackend', lambda *a, **k: pytest.fail('shared replicas must not restart'))
    async def one(root, benchmark, api, callback):
        executed.append(benchmark)
        return {'state': 'complete'}
    monkeypatch.setattr(v3, 'run_benchmark', one)
    asyncio.run(v3.run(tmp_path, benchmarks=['alfworld'], shared_backend=True))
    assert prepared == executed == ['alfworld']
    assert v3.read(tmp_path / 'backend_state.json')['shared'] is True
