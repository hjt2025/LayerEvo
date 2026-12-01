from copy import deepcopy
from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, epoch_roll_l1
from recipe.agent_benchmarks.run_suite import read, write


def validation(passed):
    return {'state': 'complete', 'total': 18, 'tasks': 18,
        'samples_per_task': 1, 'passed': passed, 'errors': 0}


def test_inference_endpoint_override_is_process_scoped_and_keeps_sampling_settings(monkeypatch):
    from layerevo.providers import litellm_provider
    from recipe.agent_benchmarks.provider import ToolProvider
    monkeypatch.setattr(litellm_provider, '_register_model_if_unknown', lambda model: None)
    monkeypatch.delenv('LAYEREVO_INFERENCE_BASE_URL', raising=False)
    original = ToolProvider(max_tokens=4096, seed=6001)
    monkeypatch.setenv('LAYEREVO_INFERENCE_BASE_URL', 'http://127.0.0.1:18094/v1')
    isolated = ToolProvider(max_tokens=4096, seed=6001)
    assert original.kwargs['api_base'] == 'http://127.0.0.1:18092/v1'
    assert isolated.kwargs['api_base'] == 'http://127.0.0.1:18094/v1'
    assert {k: v for k, v in original.kwargs.items() if k != 'api_base'} == {
        k: v for k, v in isolated.kwargs.items() if k != 'api_base'}


@pytest.mark.parametrize('changed', [{'total': 311}, {'tasks': 38},
    {'samples_per_task': 7}, {'errors': 1}, {'state': 'running'}])
def test_incomplete_epoch_cannot_enter_reflection(changed):
    summary = {'state': 'complete', 'total': 312, 'tasks': 39, 'samples_per_task': 8, 'errors': 0}
    epoch_roll_l1.validate_roll(summary)
    with pytest.raises(ValueError, match='before any reflection'):
        epoch_roll_l1.validate_roll({**summary, **changed})


@pytest.mark.asyncio
async def test_full_roll_precedes_reflection_and_serial_updates_with_resume_and_rollback(tmp_path, monkeypatch):
    tasks = [SimpleNamespace(task_id=f'train:{i}') for i in range(39)]
    events, roll_inputs, update_inputs = [], {}, {}
    crash = True
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): assert adapter is None
    async def sample(path, split, state, samples):
        cache = path / 'summary.json'
        if cache.exists(): return read(cache)
        if split == 'train':
            assert samples == 8 and path.name == 'train'
            epoch = int(path.parent.name[5:])
            assert not list(path.parent.glob('task*/update.json'))
            roll_inputs[epoch] = deepcopy(state)
            events.append(('roll312', epoch))
            value = {'state': 'complete', 'total': 312, 'tasks': 39, 'samples_per_task': 8, 'errors': 0}
        elif split == 'val':
            if path.name == 'initial_validation': value = validation(5)
            else:
                epoch = int(path.parent.name[5:])
                assert len(list(path.parent.glob('task*/update.json'))) == 39
                events.append(('validation', epoch))
                value = validation({1: 6, 2: 4, 3: 6}[epoch])
        else:
            assert split == 'test' and path.name == 'final_test'
            events.append(('test',))
            value = {'total': 134, 'passed': 30, 'errors': 0}
        write(cache, value)
        return value
    async def analyses(model, phase, output):
        assert read(phase / 'summary.json')['total'] == 312
        cache = output / 'all.json'
        if cache.exists(): return read(cache)
        epoch = int(phase.parent.name[5:])
        events.append(('reflect39', epoch))
        value = [{'task_id': task.task_id} for task in reversed(tasks)]
        write(cache, value)
        return value
    async def evolve(layer, model, insights, output, current, experience_epoch):
        nonlocal crash
        epoch = experience_epoch
        index = int(output.name[4:])
        assert model.allow_no_op is False
        assert insights[0]['task_id'] == tasks[index - 1].task_id
        assert insights[0]['source_phase'] == str((output.parent / 'train').resolve())
        assert read(output.parent / 'analyses/all.json')
        if epoch == 1 and index == 17 and crash:
            crash = False
            raise RuntimeError('simulated crash after sixteen saved updates')
        update_inputs[epoch, index] = deepcopy(current)
        events.append(('update', epoch, index))
        return {**current, 'skills': current['skills'] + 'x', 'skill_entries': [{'id': f'r{index:03d}'}],
            'skill_memory_path': str(output / 'memory.json')}
    monkeypatch.setattr(epoch_roll_l1, 'load_benchmark_tasks', lambda split: tasks)
    monkeypatch.setattr(epoch_roll_l1, 'DualBackend', Backend)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda path: None)
    module = SimpleNamespace(reflector=lambda **kwargs: SimpleNamespace(), analyses=analyses, evolve=evolve)
    with pytest.raises(RuntimeError, match='simulated crash'):
        await epoch_roll_l1.sequence(tmp_path, initial, module=module)
    assert len(list((tmp_path / 'L1/epoch01').glob('task*/update.json'))) == 16
    summary = await epoch_roll_l1.sequence(tmp_path, initial, module=module)
    assert [e for e in events if e[0] == 'roll312'] == [('roll312', 1), ('roll312', 2), ('roll312', 3)]
    assert [e for e in events if e[0] == 'reflect39'] == [('reflect39', 1), ('reflect39', 2), ('reflect39', 3)]
    assert len([e for e in events if e[0] == 'update']) == 117
    assert events[:4] == [('roll312', 1), ('reflect39', 1), ('update', 1, 1), ('update', 1, 2)]
    assert roll_inputs[1]['skills'] == '' and update_inputs[1, 2]['skills'] == 'x'
    assert roll_inputs[2]['skills'] == roll_inputs[3]['skills'] == 'x' * 39
    assert 'epoch02/task39/' in roll_inputs[3]['skill_memory_path']
    assert [row['accepted'] for row in summary['epochs']] == [True, False, True]
    assert len(summary['selected_state']['skills']) == 78
    source = read(tmp_path / 'L1/epoch01/task39/update.json')
    assert source['rollout_state']['skills'] == '' and len(source['input_state']['skills']) == 38
    events.clear()
    assert await epoch_roll_l1.sequence(tmp_path, initial, module=module) == summary
    assert not events
    source['rollout_state']['skills'] = 'wrong sampling policy'
    write(tmp_path / 'L1/epoch01/task39/update.json', source)
    with pytest.raises(ValueError, match='rollout provenance'):
        await epoch_roll_l1.sequence(tmp_path, initial, module=module)
