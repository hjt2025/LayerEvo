from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from layerevo.evolution import skill_direct
from recipe.alfworld import arms, direct_l1
from recipe.agent_benchmarks.run_suite import read, write


def validation(passed):
    return {'total': 18, 'tasks': 18, 'samples_per_task': 1, 'passed': passed, 'errors': 0}


def test_direct_skill_requires_changed_generalizable_complete_document():
    previous = '## Search\nInspect observed state before acting.'
    skill_direct.validate({'skill': previous + '\nCheck the environment goal after transfer.'}, previous)
    for value in ({'skill': previous}, {'skill': 'Too short'}, {'skill': 'Go to cabinet 3 and take the target object.'},
                  {'skill': 'A supported correction from m0001 is repeated here.'}, {'skill': previous, 'plan': []}):
        with pytest.raises(ValueError): direct_l1.validate_candidate(value, previous)


@pytest.mark.asyncio
async def test_generation_uses_only_current_skill_and_current_reflection(tmp_path, monkeypatch):
    reflection = {'task_id': 'train:a', 'applicability': 'Object transfer',
        'successful_procedure': {'steps': ['Acquire and transfer the object'], 'completion': 'Goal confirmed',
                                 'evidence': {'sample': 1, 'steps': [1, 2]}}, 'failure_lessons': []}
    current = {**arms.RAW, 'omit_initial_skill': True}
    monkeypatch.setattr(arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    for name in ('evolve', 'organize_memory'):
        monkeypatch.setattr(direct_l1.memory_l1, name, lambda *args, **kwargs: pytest.fail('Memory stages must not run'))
    async def ask(model, prompt, path, validate):
        data = json.loads(prompt.rsplit('\n', 1)[1])
        assert set(data) == {'current_skill', 'reflection', 'base_protocol', 'fixed_workflow'}
        assert set(data['reflection']) == {'applicability', 'successful_procedure', 'failure_lessons'}
        assert model.response_format['json_schema']['name'] == 'direct_skill'
        value = {'skill': '## Object transfer\nAcquire the object, reach the destination, transfer it, and check the goal.'}
        validate(value)
        return value
    monkeypatch.setattr(direct_l1, 'ask', ask)
    result = await direct_l1.generate(SimpleNamespace(), current, reflection, tmp_path)
    assert set(result) == set(current) and result['skills']
    assert current['skills'] == ''


@pytest.mark.asyncio
async def test_each_direct_update_is_validated_before_next_task_and_rejection_rolls_back(tmp_path, monkeypatch):
    tasks = [SimpleNamespace(task_id=f'train:{i}') for i in range(39)]
    events, inputs = [], {}
    initial = {**arms.RAW, 'omit_initial_skill': True}
    class Backend:
        def __init__(self, *args, **kwargs): assert kwargs['tool_calling']
        async def ensure(self, adapter): assert adapter is None
    async def sample(path, split, state, samples, task_ids=None):
        if path.name == 'initial_validation': return validation(5)
        if split == 'test':
            events.append(('final_test',))
            return {'total': 134, 'passed': 34, 'errors': 0}
        epoch = int(path.parent.parent.name[-2:])
        index = int(path.parent.name[-2:])
        if split == 'train':
            assert samples == 8 and task_ids == [tasks[index - 1].task_id]
            inputs[epoch, index] = deepcopy(state)
            events.append(('roll', epoch, index))
            return {'total': 8, 'passed': 1, 'errors': 0}
        assert split == 'val' and samples == 1 and task_ids is None
        events.append(('validate', epoch, index))
        return validation(6 if index % 2 else 4)
    async def analyses(model, phase, output, task_ids):
        assert events[-1][0] == 'roll'
        events.append(('reflect', *events[-1][1:]))
        return [{'task_id': task_ids[0], 'applicability': 'Observed operation',
                 'successful_procedure': None, 'failure_lessons': []}]
    async def generate(model, current, reflection, output):
        assert events[-1][0] == 'reflect'
        events.append(('generate', *events[-1][1:]))
        return {**current, 'skills': current['skills'] + 'step '}
    monkeypatch.setattr(direct_l1.task_module, 'load_benchmark_tasks', lambda split: tasks)
    monkeypatch.setattr(direct_l1, 'DualBackend', Backend)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda path: None)
    monkeypatch.setattr(direct_l1.compact_l1, 'analyses', analyses)
    monkeypatch.setattr(direct_l1.compact_l1, 'reflector', lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(direct_l1, 'generate', generate)
    result = await direct_l1.sequence(tmp_path, initial, 3)
    assert events[:8] == [('roll', 1, 1), ('reflect', 1, 1), ('generate', 1, 1), ('validate', 1, 1),
                          ('roll', 1, 2), ('reflect', 1, 2), ('generate', 1, 2), ('validate', 1, 2)]
    assert sum(e[0] == 'validate' for e in events) == 117
    assert inputs[1, 2]['skills'] == 'step ' and inputs[1, 3]['skills'] == 'step '
    assert result['validation']['passed'] == 6 and [e['accepted'] for e in result['epochs']] == [20, 20, 20]
    assert all('skill_memory_path' not in state for state in inputs.values())
    assert len(list(tmp_path.glob('L1/epoch*/task*/update.json'))) == 117
    assert not list(tmp_path.rglob('experience_memory.json')) and not list(tmp_path.rglob('memory_outline.json'))
    events.clear()
    assert await direct_l1.sequence(tmp_path, initial, 3) == result
    assert events == [('final_test',)]
    saved = read(tmp_path / 'L1/epoch01/task02/update.json')
    saved['accepted'] = True
    write(tmp_path / 'L1/epoch01/task02/update.json', saved)
    with pytest.raises(ValueError, match='inconsistent'):
        await direct_l1.sequence(tmp_path, initial, 3)


def test_failed_validation_cannot_accept_a_direct_proposal():
    failed = {**validation(8), 'errors': 1}
    with pytest.raises(ValueError): direct_l1.select(arms.RAW, {**arms.RAW, 'skills': 'Candidate'}, validation(5), failed)


@pytest.mark.asyncio
async def test_v6_waits_for_predecessor_and_records_independent_protocol(tmp_path, monkeypatch):
    root, previous = tmp_path / 'v6', tmp_path / 'v5'
    events = []
    async def sleep(seconds):
        assert read(root / 'status.json')['state'] == 'waiting_for_predecessor'
        events.append('wait'); write(previous / 'summary.json', {'state': 'complete'})
    async def sequence(root, initial, epochs, phase_guard):
        assert initial['skills'] == '' and initial['omit_initial_skill'] and epochs == 3
        assert 'skill_memory_path' not in initial and 'skill_entries' not in initial
        events.append('run'); write(root / 'summary.json', {'state': 'complete'})
        return {'state': 'complete'}
    monkeypatch.setattr(direct_l1.asyncio, 'sleep', sleep)
    monkeypatch.setattr(direct_l1, 'sequence', sequence)
    await direct_l1.run(root, previous)
    manifest = read(root / 'manifest.json')
    assert not manifest['experience_bank'] and not manifest['memory_organization'] and not manifest['action_planning']
    assert 'every proposed update' in manifest['validation_gate'] and not manifest['test_selection']
    assert events == ['wait', 'run']
    await direct_l1.run(root, previous)
    assert events == ['wait', 'run']
