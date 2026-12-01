from copy import deepcopy
from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, merged_online_l1 as runner
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.asyncio
async def test_merged_online_updates_include_val_preserve_order_no_rollback_and_resume(tmp_path, monkeypatch):
    root = tmp_path / 'v18'
    tasks = [SimpleNamespace(task_id=f'{split}:{i}', split=split)
             for split, count in [('train', 39), ('val', 18)] for i in range(count)]
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    events, test_inputs = [], []
    crash = True
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): pass
    async def sample(path, split, state, samples, task_ids=None):
        if (path / 'summary.json').exists(): return read(path / 'summary.json')
        epoch = int((path.parent if split == 'test' else path.parent.parent).name[5:])
        if split in ('train', 'val'):
            assert len(task_ids) == 1 and samples == 8
            assert task_ids[0].startswith(split + ':')
            events.append(('roll', epoch, path.parent.name, deepcopy(state)))
            result = {'total': 8, 'tasks': 1, 'samples_per_task': 8, 'errors': 0}
        else:
            assert samples == 1 and task_ids is None
            assert len(list(path.parent.glob('task*/update.json'))) == 57
            test_inputs.append(deepcopy(state))
            result = {'total': 134, 'tasks': 134, 'samples_per_task': 1,
                'passed': {1: 40, 2: 1, 3: 25}[epoch], 'errors': 0}
        write(path / 'summary.json', result)
        return result
    async def analyses(model, phase, output, task_ids):
        assert read(phase / 'summary.json')['total'] == 8
        return [{'task_id': task_ids[0]}]
    async def evolve(layer, model, insights, output, current, experience_epoch):
        nonlocal crash
        assert model.max_evolution_attempts == 5 and not model.allow_no_op
        assert model.max_skill_characters == 2400
        if experience_epoch == 2 and output.name == 'task03' and crash:
            crash = False
            raise RuntimeError('simulated interruption')
        events.append(('update', experience_epoch, output.name, deepcopy(current)))
        if experience_epoch == 2 and output.name == 'task04':
            raise ModelAttemptsExhausted({'path': 'test', 'last_error': 'bad proposal'})
        return {**current, 'skills': current['skills'] + 'x'}
    monkeypatch.setattr(runner, 'training_tasks', lambda: tasks)
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda path: None)
    module = SimpleNamespace(reflector=lambda **kw: SimpleNamespace(), analyses=analyses, evolve=evolve)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        await runner.sequence(root, initial, 3, module=module)
    result = await runner.sequence(root, initial, 3, module=module)
    assert len([x for x in events if x[0] == 'roll']) == 171
    assert len([x for x in events if x[0] == 'update']) == 171
    for roll, update in zip(events[::2], events[1::2]):
        assert roll[0] == 'roll' and update[0] == 'update' and roll[1:] == update[1:]
    assert [len(s['skills']) for s in test_inputs] == [57, 113, 170]
    assert result['selected_state']['skills'] == 'x' * 170
    assert result['test']['passed'] == 25 and result['selection'] == 'last epoch'
    assert result['epochs'][1]['skipped_updates'] == 1
    assert not list(root.glob('**/validation')) and not list(root.glob('**/gate.json'))
    assert await runner.sequence(root, initial, 3, module=module) == result
    saved = read(root / 'L1/epoch01/task01/update.json')
    saved['input_state']['skills'] = 'wrong parent'
    write(root / 'L1/epoch01/task01/update.json', saved)
    with pytest.raises(ValueError, match='different parent'):
        await runner.sequence(root, initial, 3, module=module)


@pytest.mark.parametrize('split', ['train', 'val'])
def test_evidence_accepts_only_current_merged_training_task(tmp_path, monkeypatch, split):
    task = SimpleNamespace(task_id=f'{split}:0', split=split)
    monkeypatch.setattr(runner, 'training_tasks', lambda: [task])
    for i in range(1, 9):
        folder = tmp_path / 'tasks' / task.task_id.replace(':', '_') / f'sample{i:02d}'
        write(folder / 'result.json', {'task_id': task.task_id, 'split': split, 'sample_index': i,
                                     'passed': i < 4, 'error': None})
        write(folder / 'attempt.json', {'actions': [{'action': 'look', 'observation': 'room'}]})
    evidence = runner.training_evidence(tmp_path, [task.task_id])
    assert len(evidence[task.task_id]) == 8
    with pytest.raises(ValueError, match='never test'):
        runner.training_evidence(tmp_path, ['test:0'])
    bad = next(tmp_path.glob('tasks/*/sample01/result.json'))
    row = read(bad);row['split'] = 'test';write(bad, row)
    with pytest.raises(ValueError, match='test evidence'):
        runner.training_evidence(tmp_path, [task.task_id])
