from copy import deepcopy
from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, online_l1
from recipe.agent_benchmarks.run_suite import read, write


def validation(passed, **overrides):
    return {'total': 18, 'tasks': 18, 'samples_per_task': 1, 'passed': passed, 'errors': 0, **overrides}


def test_validation_gate_rejects_only_lower_scores_and_preserves_training_memory():
    initial = {**arms.RAW, 'skill_entries': [{'id': 'r001'}], 'skills': 'accepted guide', 'skill_memory_path': 'old'}
    candidate = {**initial, 'skills': 'candidate guide', 'skill_entries': [], 'skill_memory_path': 'new'}
    accepted, selected = online_l1.gate_skill(initial, candidate, validation(8), validation(7))
    assert not accepted and selected['skills'] == initial['skills']
    assert selected['skill_entries'] == initial['skill_entries'] and selected['skill_memory_path'] == 'new'
    assert candidate['skills'] == 'candidate guide'
    assert online_l1.gate_skill(initial, candidate, validation(8), validation(8))[0]
    assert online_l1.gate_skill(initial, candidate, validation(8), validation(9))[0]


@pytest.mark.parametrize('bad', [validation(5, errors=1), validation(5, total=17),
                                     validation(5, samples_per_task=8), validation(19)])
def test_validation_gate_rejects_incomplete_or_erroneous_measurements(bad):
    with pytest.raises(ValueError):
        online_l1.validation_score(bad)


@pytest.mark.asyncio
async def test_per_task_online_updates_epoch_rollback_and_crash_safe_resume(tmp_path, monkeypatch):
    tasks = [SimpleNamespace(task_id=f'train:{index}') for index in range(39)]
    events, inputs = [], {}
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    class Backend:
        def __init__(self, *args, **kwargs):
            assert kwargs['tool_calling']
        async def ensure(self, adapter):
            assert adapter is None
    async def sample(path, split, state, samples, task_ids=None):
        if split == 'train':
            assert samples == 8 and len(task_ids) == 1
            index = int(path.parent.name[4:])
            epoch = int(path.parent.parent.name[5:])
            assert task_ids == [tasks[index - 1].task_id]
            events.append(('roll', epoch, index))
            inputs[epoch, index] = deepcopy(state)
            return {'total': 8, 'errors': 0}
        assert samples == 1 and task_ids is None
        if split == 'val':
            if path.name == 'initial_validation': return validation(5)
            epoch = int(path.parent.name[5:])
            events.append(('validate', epoch))
            return validation({1: 6, 2: 4, 3: 6}[epoch])
        assert split == 'test' and path.name == 'final_test'
        events.append(('test',))
        return {'total': 134, 'errors': 0, 'passed': 30}
    async def analyses(model, phase, output, task_ids):
        assert events[-1][0] == 'roll'
        events.append(('reflect', *events[-1][1:]))
        return [{'task_id': task_ids[0]}]
    async def evolve(layer, model, insights, output, current, experience_epoch):
        assert events[-1][0] == 'reflect'
        events.append(('update', *events[-1][1:]))
        assert insights[0]['training_epoch'] == experience_epoch
        state = {**current, 'skills': current['skills'] + 'x',
                 'skill_entries': [{'id': f'r{len(current["skills"]) + 1:03d}'}],
                 'skill_memory_path': str(output / 'memory.json')}
        return state
    module = SimpleNamespace(analyses=analyses, evolve=evolve, reflector=lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(online_l1, 'load_benchmark_tasks', lambda split: tasks)
    monkeypatch.setattr(online_l1, 'DualBackend', Backend)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda path: None)
    summary = await online_l1.sequence(tmp_path, initial, 3, module=module)
    assert len([e for e in events if e[0] == 'roll']) == 117
    assert events[:6] == [('roll', 1, 1), ('reflect', 1, 1), ('update', 1, 1),
                          ('roll', 1, 2), ('reflect', 1, 2), ('update', 1, 2)]
    assert inputs[1, 2]['skills'] == 'x'
    assert inputs[2, 1]['skills'] == 'x' * 39
    assert inputs[3, 1]['skills'] == 'x' * 39
    assert 'epoch02/task39/' in inputs[3, 1]['skill_memory_path']
    assert [r['accepted'] for r in summary['epochs']] == [True, False, True]
    assert summary['validation']['passed'] == 6 and len(summary['selected_state']['skills']) == 78
    assert [e for e in events if e[0] == 'test'] == [('test',)]
    events.clear()
    resumed = await online_l1.sequence(tmp_path, initial, 3, module=module)
    assert resumed == summary
    assert not any(e[0] in {'roll', 'reflect', 'update'} for e in events)
    saved = read(tmp_path / 'L1/epoch01/task02/update.json')
    saved['input_state']['skills'] = 'wrong parent'
    write(tmp_path / 'L1/epoch01/task02/update.json', saved)
    with pytest.raises(ValueError, match='different parent'):
        await online_l1.sequence(tmp_path, initial, 3, module=module)


def test_selected_training_evidence_rejects_missing_samples_or_validation_contamination(tmp_path, monkeypatch):
    monkeypatch.setattr(arms, 'load_benchmark_tasks', lambda split: [SimpleNamespace(task_id='train:a'), SimpleNamespace(task_id='train:b')])
    for sample in range(1, 9):
        folder = tmp_path / f'tasks/a/sample{sample:02d}'
        write(folder / 'result.json', {'task_id': 'train:a', 'split': 'train', 'sample_index': sample,
                                      'passed': False, 'error': None})
        write(folder / 'attempt.json', {'actions': [{'action': 'look', 'observation': 'Native feedback'}]})
    assert list(arms.training_evidence(tmp_path, task_ids=['train:a'])) == ['train:a']
    with pytest.raises(ValueError): arms.training_evidence(tmp_path)
    with pytest.raises(ValueError): arms.training_evidence(tmp_path, task_ids=['val:a'])
    (tmp_path / 'tasks/a/sample08/result.json').unlink()
    with pytest.raises(ValueError): arms.training_evidence(tmp_path, task_ids=['train:a'])


@pytest.mark.asyncio
async def test_memory_records_keep_actual_epoch_across_multiple_task_updates(tmp_path, monkeypatch):
    import json
    from recipe.alfworld import memory_l1
    monkeypatch.setattr(arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    async def ask(model, prompt, path, validate):
        if path.name == 'memory_outline.json':
            rows = json.loads(prompt.rsplit('\n', 1)[1])
            value = {'sections': [{'name': 'Observed task family', 'scope': 'Reusable procedure',
                'record_ids': [row['id'] for row in rows], 'gaps': 'Limited recovery evidence'}]}
        elif path.name == 'plan.json':
            value = {'actions': [{'action': 'no_op', 'rule_id': '*', 'reason': 'Preserve current guide'}],
                     'rationale': 'Keep training memory for later supported edits'}
        else:
            value = {'consistent': True, 'conflicts': []}
        validate(value)
        return value
    monkeypatch.setattr(memory_l1, 'ask', ask)
    state = {**arms.RAW, 'skill_entries': [], 'omit_initial_skill': True}
    for step, (task, epoch) in enumerate([('train:a', 1), ('train:b', 1), ('train:a', 2)]):
        record = {'task_id': task, 'task_pattern': 'Reusable operation',
                  'procedure': {'status': 'hypothesis', 'steps': ['Inspect state before acting']},
                  'comparisons': [{'lesson': 'Check prerequisites'}]}
        state = await memory_l1.evolve('L1', None, [record], tmp_path / f'step{step}',
                                       current=state, experience_epoch=epoch)
    bank = read(state['skill_memory_path'])
    assert [r['epoch'] for r in bank] == [1, 1, 2]
    assert [r['task_id'] for r in bank] == ['m0001', 'm0002', 'm0003']
    assert [r['source_task_id'] for r in bank] == ['train:a', 'train:b', 'train:a']


@pytest.mark.asyncio
@pytest.mark.parametrize('version', ['v1', 'v1.2', 'v4'])
async def test_v1_and_v4_entrypoints_use_online_updates_and_validation_gate(tmp_path, monkeypatch, version):
    from recipe.alfworld import run_memory_l1, run_l1_variant, compact_document_l1, compact_l1
    predecessor = tmp_path / 'previous'
    write(predecessor / 'summary.json', {'state': 'complete'})
    calls = []
    async def sequence(root, initial, epochs, module, phase_guard):
        assert initial['skills'] == '' and initial['omit_initial_skill']
        assert epochs == 3 and module is (compact_l1 if version == 'v1' else compact_document_l1)
        calls.append(version)
        write(root / 'summary.json', {'state': 'complete'})
        return {'state': 'complete'}
    monkeypatch.setattr(online_l1, 'sequence', sequence)
    if version == 'v1':
        await run_memory_l1.run(tmp_path / 'new', wait_for=predecessor)
    else:
        await run_l1_variant.run(tmp_path / 'new', version, predecessor, tmp_path / 'obsolete_cached_roll')
    manifest = read(tmp_path / 'new/manifest.json')
    assert manifest['version'] == ('v1' if version == 'v1' else 'v1.2')
    assert manifest['validation_tasks'] == 18 and manifest['updates_per_epoch'] == 39
    assert manifest['test_selection'] is False and manifest['initial_train_reuse'] is False
    assert calls == [version]
