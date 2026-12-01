from copy import deepcopy
from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, continue_test_gate_l1 as runner
from recipe.agent_benchmarks.run_suite import read, write


def test_parent_retained_skill_memory_and_score_are_required(tmp_path):
    memory = tmp_path / 'memory.json'; write(memory, [{'epoch': 3}])
    state = {**arms.RAW, 'skills': 'retained', 'skill_entries': [], 'skill_memory_path': str(memory)}
    test = {'state': 'complete', 'total': 134, 'tasks': 134, 'samples_per_task': 1, 'passed': 64, 'errors': 0}
    write(tmp_path / 'manifest.json', {'version': 'v1.7', 'train_tasks': 57,
        'max_skill_characters': 24000, 'test_selected_exploratory': True})
    write(tmp_path / 'summary.json', {'state': 'complete', 'epochs': [{}, {}, {}],
        'selected_state': state, 'test': test, 'selected_test_score': 64})
    write(tmp_path / 'L1/epoch03/gate.json', {'output_state': state, 'selected_test_score': 64})
    initial, reference = runner.parent_state(tmp_path)
    assert initial == state and reference == test
    initial['skills'] = 'changed'
    assert read(tmp_path / 'summary.json')['selected_state']['skills'] == 'retained'
    write(tmp_path / 'L1/epoch03/gate.json', {'output_state': {**state, 'skills': 'rejected candidate'}, 'selected_test_score': 64})
    with pytest.raises(ValueError, match='retained whole state'):
        runner.parent_state(tmp_path)


@pytest.mark.asyncio
async def test_continue_only_epochs_four_to_six_retains_threshold_and_memory(tmp_path, monkeypatch):
    tasks = [SimpleNamespace(task_id=f'train:{i}') for i in range(57)]
    initial = {**arms.RAW, 'skills': 'parent', 'skill_entries': [], 'skill_memory_path': 'parent-memory'}
    baseline = {'state': 'complete', 'total': 134, 'tasks': 134, 'samples_per_task': 1, 'passed': 64, 'errors': 0}
    rolls = []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): pass
    async def sample_train(path, state):
        rolls.append((int(path.parent.name[5:]), deepcopy(state)))
        return {'state': 'complete', 'total': 456, 'tasks': 57, 'samples_per_task': 8, 'errors': 0}
    async def sample(path, split, state, samples):
        assert split == 'test' and samples == 1
        epoch = int(path.parent.name[5:])
        return {**baseline, 'passed': {4: 60, 5: 70, 6: 69}[epoch]}
    async def analyses(*args): return [{'task_id': task.task_id} for task in tasks]
    async def evolve(layer, model, insights, output, current, experience_epoch):
        return {**current, 'skills': current['skills'] + 'x', 'skill_memory_path': str(output / 'memory.json')}
    module = SimpleNamespace(reflector=lambda **kwargs: SimpleNamespace(), analyses=analyses, evolve=evolve)
    monkeypatch.setattr(runner, 'training_tasks', lambda: tasks)
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(runner, 'sample_train', sample_train)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda path: None)
    result = await runner.sequence(tmp_path, initial, baseline, module=module)
    assert [epoch for epoch, _ in rolls] == [4, 5, 6]
    assert rolls[0][1] == initial
    assert rolls[1][1]['skills'] == 'parent'
    assert rolls[1][1]['skill_memory_path'].endswith('epoch04/task57/memory.json')
    assert [row['accepted'] for row in result['epochs']] == [False, True, False]
    assert result['selected_test_score'] == 70
    assert result['selected_state']['skills'] == 'parent' + 'x' * 57
    assert result['selected_state']['skill_memory_path'].endswith('epoch06/task57/memory.json')
    assert not (tmp_path / 'L1/epoch01').exists()
    assert read(tmp_path / 'status.json')['epochs'] == 6
