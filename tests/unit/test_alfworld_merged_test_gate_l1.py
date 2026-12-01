from copy import deepcopy
from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, merged_test_gate_l1 as runner
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.parametrize('score,threshold,accepted', [(33, 34, False), (34, 34, True), (40, 34, True), (38, 40, False)])
def test_gate_uses_current_threshold_and_never_promotes_below_it(score, threshold, accepted):
    parent = {**arms.RAW, 'skills': 'old', 'skill_entries': [], 'skill_memory_path': 'old-memory'}
    candidate = {**parent, 'skills': 'new', 'skill_memory_path': 'new-train-memory'}
    test = {'state': 'complete', 'total': 134, 'tasks': 134, 'samples_per_task': 1, 'passed': score, 'errors': 0}
    kept, selected = runner.select_skill(parent, candidate, threshold, test)
    assert kept == accepted and selected['skills'] == ('new' if accepted else 'old')
    assert selected['skill_memory_path'] == 'new-train-memory'
    with pytest.raises(ValueError, match='clean'):
        runner.select_skill(parent, candidate, threshold, {**test, 'errors': 1})


@pytest.mark.asyncio
async def test_full_epoch_test_gate_accepts_ties_rejects_drops_retains_memory_and_resumes(tmp_path, monkeypatch):
    root = tmp_path / 'v17'
    tasks = [SimpleNamespace(task_id=f'train:{i}') for i in range(57)]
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
        epoch = int(path.parent.name[5:])
        if split == 'train':
            assert samples == 8 and path.name == 'train'
            assert not list((root / f'L1/epoch{epoch:02d}').glob('task*/update.json'))
            roll_states[epoch] = deepcopy(state)
            events.append(('roll456', epoch))
            value = {'state': 'complete', 'total': 456, 'tasks': 57, 'samples_per_task': 8, 'errors': 0}
        else:
            assert split == 'test' and samples == 1
            assert len(list(path.parent.glob('task*/update.json'))) == 57
            events.append(('test134', epoch))
            value = {'state': 'complete', 'total': 134, 'tasks': 134, 'samples_per_task': 1,
                'passed': {1: 40, 2: 1, 3: 40}[epoch], 'errors': 0}
        write(cache, value)
        return value
    async def analyses(model, phase, output):
        assert read(phase / 'summary.json')['total'] == 456
        assert model.max_evolution_attempts == 5
        assert model.max_skill_characters == 24000
        cache = output / 'all.json'
        if cache.exists(): return read(cache)
        rows = [{'task_id': t.task_id} for t in tasks]
        write(cache, rows)
        events.append(('reflect57', len(roll_states)))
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
    monkeypatch.setattr(runner, 'training_tasks', lambda: tasks)
    async def sample_train(path, state):
        return await sample(path, 'train', state, 8)
    monkeypatch.setattr(runner, 'sample_train', sample_train)
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda path: None)
    baseline = {'state': 'complete', 'total': 134, 'tasks': 134, 'samples_per_task': 1, 'passed': 34, 'errors': 0}
    with pytest.raises(RuntimeError, match='simulated interruption'):
        await runner.sequence(root, initial, baseline, module=module)
    result = await runner.sequence(root, initial, baseline, module=module)
    assert [e for e in events if e[0] == 'roll456'] == [('roll456', 1), ('roll456', 2), ('roll456', 3)]
    assert [e for e in events if e[0] == 'test134'] == [('test134', 1), ('test134', 2), ('test134', 3)]
    assert [len(roll_states[e]['skills']) for e in (1, 2, 3)] == [0, 57, 57]
    assert len(result['selected_state']['skills']) == 114 and result['selected_test_score'] == 40
    assert [e['accepted'] for e in result['epochs']] == [True, False, True]
    assert result['test_selected_exploratory'] and not result['test_feedback_to_generator']
    assert roll_states[3]['skill_memory_path'].endswith('epoch02/task57/memory.json')
    assert result['validation_tasks_used'] == 0
    assert len(calls) == 171
    assert not list(root.glob('**/validation'))
    assert len(list(root.glob('**/gate.json'))) == 3
    assert await runner.sequence(root, initial, baseline, module=module) == result
    assert len(calls) == 171
    update = root / 'L1/epoch01/task02/update.json'
    saved = read(update);saved['rollout_state']['skills'] = 'wrong source';write(update, saved)
    with pytest.raises(ValueError, match='rollout source'):
        await runner.sequence(root, initial, baseline, module=module)


def test_training_union_is_disjoint_from_tests(monkeypatch, tmp_path):
    parts = {s: [SimpleNamespace(task_id=f'{s}:{i}', split=s, game_file=str(tmp_path / f'{s}-{i}'))
                 for i in range(n)] for s, n in [('train', 39), ('val', 18), ('test', 134)]}
    monkeypatch.setattr(runner, 'load_benchmark_tasks', lambda s: parts[s])
    tasks = runner.training_tasks()
    assert len(tasks) == 57 and {t.split for t in tasks} == {'train', 'val'}
    parts['test'][0].game_file = parts['val'][0].game_file
    with pytest.raises(ValueError, match='disjoint'):
        runner.training_tasks()


@pytest.mark.asyncio
async def test_merged_sampling_includes_all_val_attempts_without_copying_or_test_leakage(tmp_path, monkeypatch):
    parts = {s: [SimpleNamespace(task_id=f'{s}:{i}', split=s) for i in range(n)]
             for s, n in [('train', 39), ('val', 18)]}
    monkeypatch.setattr(runner, 'training_tasks', lambda: parts['train'] + parts['val'])
    monkeypatch.setattr(runner, 'load_benchmark_tasks', lambda s: parts[s])
    calls = []
    async def sample(path, split, state, samples):
        assert split in ('train', 'val') and samples == 8
        calls.append(split)
        for task in parts[split]:
            for index in range(1, 9):
                folder = path / 'tasks' / task.task_id.replace(':', '_') / f'sample{index:02d}'
                write(folder / 'result.json', {'task_id': task.task_id, 'split': split,
                    'sample_index': index, 'passed': index == 1, 'error': None})
                write(folder / 'attempt.json', {'actions': [{'action': 'go to countertop 1', 'observation': 'ok'}]})
        result = {'state': 'complete', 'tasks': len(parts[split]), 'total': len(parts[split]) * 8,
                  'passed': len(parts[split]), 'samples_per_task': 8, 'errors': 0}
        write(path / 'summary.json', result)
        write(path / 'status.json', result)
        return result
    monkeypatch.setattr(arms, 'sample', sample)
    state = {**arms.RAW, 'omit_initial_skill': True}
    result = await runner.sample_train(tmp_path, state)
    assert result['total'] == 456 and result['tasks'] == 57 and result['passed'] == 57
    assert calls == ['train', 'val']
    assert len(runner.training_evidence(tmp_path)) == 57
    assert all(p.is_symlink() for p in (tmp_path / 'tasks').iterdir())
    assert await runner.sample_train(tmp_path, state) == result and len(calls) == 2
    path = next((tmp_path / 'partitions/val/tasks').glob('*/sample01/result.json'))
    row = read(path);row['split'] = 'test';write(path, row)
    with pytest.raises(ValueError, match='never test'):
        runner.training_evidence(tmp_path)


@pytest.mark.parametrize('patch', [{'total': 312}, {'tasks': 39}, {'errors': 1}, {'samples_per_task': 1}])
def test_reject_incomplete_merged_roll(patch):
    summary = {'state': 'complete', 'total': 456, 'tasks': 57, 'errors': 0, 'samples_per_task': 8}
    with pytest.raises(ValueError, match='57 x 8'):
        runner.validate_roll({**summary, **patch})
