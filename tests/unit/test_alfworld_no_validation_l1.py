from copy import deepcopy
from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, no_validation_l1 as runner
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.asyncio
async def test_full_epoch_rolls_test_each_epoch_no_validation_or_score_based_rollback(tmp_path, monkeypatch):
    root, source = tmp_path / 'v14', tmp_path / 'shared/epoch01/train'
    tasks = [SimpleNamespace(task_id=f'train:{i}') for i in range(39)]
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    events, roll_states, calls = [], {}, []
    crash = True
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): assert adapter is None
    async def sample(path, split, state, samples):
        assert split != 'val', 'No validation calls are permitted'
        cache = path / 'summary.json'
        if cache.exists(): return read(cache)
        epoch = 1 if path == source else int(path.parent.name[5:])
        if split == 'train':
            assert samples == 8 and path.name == 'train'
            assert not list((root / f'L1/epoch{epoch:02d}').glob('task*/update.json'))
            roll_states[epoch] = deepcopy(state)
            events.append(('roll312', epoch))
            value = {'state': 'complete', 'total': 312, 'tasks': 39, 'samples_per_task': 8, 'errors': 0}
        else:
            assert split == 'test' and samples == 1
            assert len(list(path.parent.glob('task*/update.json'))) == 39
            events.append(('test134', epoch))
            value = {'state': 'complete', 'total': 134, 'tasks': 134, 'samples_per_task': 1,
                'passed': {1: 30, 2: 1, 3: 20}[epoch], 'errors': 0}
        write(cache, value)
        return value
    async def analyses(model, phase, output):
        assert read(phase / 'summary.json')['total'] == 312
        assert model.max_evolution_attempts == 5
        cache = output / 'all.json'
        if cache.exists(): return read(cache)
        rows = [{'task_id': t.task_id} for t in tasks]
        write(cache, rows)
        events.append(('reflect39', len(roll_states)))
        return rows
    async def evolve(layer, model, insights, output, current, experience_epoch):
        nonlocal crash
        assert (output.parent / 'analyses/all.json').exists()
        if output.name == 'task06' and experience_epoch == 1 and crash:
            crash = False
            raise RuntimeError('simulated interruption')
        calls.append((experience_epoch, output.name))
        return {**current, 'skills': current['skills'] + 'x', 'skill_memory_path': str(output / 'memory.json')}
    module = SimpleNamespace(reflector=lambda **kw: SimpleNamespace(), analyses=analyses, evolve=evolve)
    monkeypatch.setattr(runner, 'load_benchmark_tasks', lambda split: tasks)
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda path: None)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        await runner.sequence(root, initial, module=module, first_train_source=source)
    result = await runner.sequence(root, initial, module=module, first_train_source=source)
    assert [e for e in events if e[0] == 'roll312'] == [('roll312', 1), ('roll312', 2), ('roll312', 3)]
    assert [e for e in events if e[0] == 'test134'] == [('test134', 1), ('test134', 2), ('test134', 3)]
    assert [len(roll_states[e]['skills']) for e in (1, 2, 3)] == [0, 39, 78]
    assert len(result['selected_state']['skills']) == 117 and result['test']['passed'] == 20
    assert result['selection'] == 'last epoch' and result['validation_tasks_used'] == 0
    assert len(calls) == 117
    assert read(root / 'L1/epoch01/train_source.json')['source'] == str(source.resolve())
    assert not list(root.glob('**/validation')) and not list(root.glob('**/gate.json'))
    assert await runner.sequence(root, initial, module=module, first_train_source=source) == result
    assert len(calls) == 117
    update = root / 'L1/epoch01/task02/update.json'
    saved = read(update);saved['rollout_state']['skills'] = 'wrong source';write(update, saved)
    with pytest.raises(ValueError, match='rollout source'):
        await runner.sequence(root, initial, module=module, first_train_source=source)
