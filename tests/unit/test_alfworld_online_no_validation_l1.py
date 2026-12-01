from copy import deepcopy
from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, online_no_validation_l1 as runner
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.asyncio
async def test_online_reuse_no_validation_no_rollback_and_resume(tmp_path, monkeypatch):
    root, source = tmp_path / 'v15', tmp_path / 'v1'
    tasks = [SimpleNamespace(task_id=f'train:{i}') for i in range(39)]
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    state = deepcopy(initial)
    for index, task in enumerate(tasks, 1):
        step = source / f'L1/epoch01/task{index:02d}'
        output = {**state, 'skills': state['skills'] + 'x'}
        write(step / 'update.json', {'epoch': 1, 'task_index': index, 'task_id': task.task_id,
            'input_state': state, 'samples_per_task': 8, 'output_state': output, 'train_only': True})
        write(step / 'train/summary.json', {'total': 8, 'tasks': 1, 'samples_per_task': 8, 'errors': 0})
        state = output
    events, test_inputs = [], []
    crash = True
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): pass
    async def sample(path, split, state, samples, task_ids=None):
        assert split != 'val'
        if (path / 'summary.json').exists(): return read(path / 'summary.json')
        epoch = int((path.parent if split == 'test' else path.parent.parent).name[5:])
        if split == 'train':
            assert len(task_ids) == 1 and samples == 8
            events.append(('roll', epoch, path.parent.name, deepcopy(state)))
            result = {'total': 8, 'tasks': 1, 'samples_per_task': 8, 'errors': 0}
        else:
            assert samples == 1 and task_ids is None
            assert len(list(path.parent.glob('task*/update.json'))) == 39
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
        if experience_epoch == 2 and output.name == 'task03' and crash:
            crash = False
            raise RuntimeError('simulated interruption')
        events.append(('update', experience_epoch, output.name, deepcopy(current)))
        if experience_epoch == 2 and output.name == 'task04':
            raise ModelAttemptsExhausted({'path': 'test', 'last_error': 'bad proposal'})
        return {**current, 'skills': current['skills'] + 'x'}
    monkeypatch.setattr(runner, 'load_benchmark_tasks', lambda split: tasks)
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda path: None)
    module = SimpleNamespace(reflector=lambda **kw: SimpleNamespace(), analyses=analyses, evolve=evolve)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        await runner.sequence(root, initial, 3, module=module, reuse_source=source)
    result = await runner.sequence(root, initial, 3, module=module, reuse_source=source)
    assert len([x for x in events if x[0] == 'roll']) == 78
    assert len([x for x in events if x[0] == 'update']) == 78
    for roll, update in zip(events[::2], events[1::2]):
        assert roll[0] == 'roll' and update[0] == 'update' and roll[1:] == update[1:]
    assert [len(s['skills']) for s in test_inputs] == [39, 77, 116]
    assert result['selected_state']['skills'] == 'x' * 116
    assert result['test']['passed'] == 25 and result['selection'] == 'last epoch'
    assert [e['reused_updates'] for e in result['epochs']] == [39, 0, 0]
    assert result['epochs'][1]['skipped_updates'] == 1
    assert not list(root.glob('**/validation')) and not list(root.glob('**/gate.json'))
    assert await runner.sequence(root, initial, 3, module=module, reuse_source=source) == result
    saved = read(source / 'L1/epoch01/task01/update.json')
    saved['input_state']['skills'] = 'wrong parent'
    write(source / 'L1/epoch01/task01/update.json', saved)
    with pytest.raises(ValueError, match='different parent'):
        await runner.sequence(tmp_path / 'bad', initial, 3, module=module, reuse_source=source)
