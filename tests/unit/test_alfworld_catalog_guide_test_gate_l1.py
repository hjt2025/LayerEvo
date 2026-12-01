from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, catalog_guide_test_gate_l1 as runner
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.asyncio
async def test_merged_epoch_test_gate_keeps_training_catalog_on_runtime_rollback(tmp_path, monkeypatch):
    tasks = [SimpleNamespace(task_id=f'train:{i}') for i in range(57)]
    calls = []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): pass
    async def sample_train(path, state):
        return {'state': 'complete', 'total': 456, 'tasks': 57, 'samples_per_task': 8, 'errors': 0}
    baseline = {'state': 'complete', 'total': 134, 'tasks': 134, 'samples_per_task': 1, 'errors': 0, 'passed': 34}
    async def sample(path, split, state, samples):
        assert split == 'test' and samples == 1
        epoch = int(path.parent.name[5:])
        return {**baseline, 'passed': {1: 40, 2: 45, 3: 35}[epoch]}
    async def analyses(model, phase, output):
        assert model.max_skill_characters == 24000
        return [{'task_id': t.task_id} for t in tasks]
    async def evolve(model, insights, output, current, epoch, source_phase):
        assert len(insights) == 57
        calls.append(epoch)
        return {**current, 'skills': f'guide-{epoch}', 'skill_entries': [{'id': 'principles', 'text': f'guide-{epoch}'}],
            'skill_memory_path': f'memory-{epoch}', 'procedure_catalog_path': f'catalog-{epoch}'}
    module = SimpleNamespace(reflector=lambda **kw: SimpleNamespace(), analyses=analyses, evolve=evolve)
    monkeypatch.setattr(runner, 'training_tasks', lambda: tasks)
    monkeypatch.setattr(runner, 'sample_train', sample_train)
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda path: None)
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    result = await runner.sequence(tmp_path, initial, baseline, module=module)
    assert calls == [1, 2, 3]
    assert [row['accepted'] for row in result['epochs']] == [True, True, False]
    assert result['selected_test_score'] == 45
    selected = result['selected_state']
    assert selected['skills'] == 'guide-2' and selected['procedure_catalog_path'] == 'catalog-3'
    assert selected['skill_memory_path'] == 'memory-3'
    assert len(list(tmp_path.glob('L1/epoch*/guide/update.json'))) == 3
    assert await runner.sequence(tmp_path, deepcopy(initial), baseline, module=module) == result
    assert calls == [1, 2, 3]
    assert not list(tmp_path.glob('**/validation'))


@pytest.mark.asyncio
async def test_catalog_and_three_parts_are_compiled_once_from_all_epoch_experience(tmp_path, monkeypatch):
    monkeypatch.setattr(arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda s: range(len(s) // 4)))
    phase = tmp_path / 'train'
    insights = []
    for i in range(2):
        task_id = f'train:{i}'
        folder = phase / 'tasks' / task_id.replace(':', '_') / 'sample01'
        write(folder / 'initial_observation.json', {'observation': f'Deliver object role {i}'})
        write(folder / 'attempt.json', {'task_id': task_id, 'actions': [
            {'action': 'take item from source', 'observation': 'held'},
            {'action': 'move item to destination', 'observation': 'delivered'}]})
        insights.append({'task_id': task_id, 'applicability': f'delivery condition {i}',
            'successful_procedure': {'steps': ['acquire', 'deliver'], 'completion': 'delivered',
                'evidence': {'sample': 1, 'steps': [1, 2]}}, 'failure_lessons': []})
    calls = []
    async def ask(model, prompt, path, validate):
        if path.exists():
            value = read(path); validate(value); return value
        calls.append(path.name)
        if path.name.startswith('catalog_patch'):
            assert 'delivery condition 0' in prompt and 'delivery condition 1' in prompt
            value = {'add': [{'goal': 'deliver the required objects',
                'conditions': 'source and destination identified', 'steps': ['acquire', 'deliver'],
                'completion': 'all required objects delivered', 'recovery': 'check possession then resume acquisition',
                'evidence': ['m0001', 'm0002']}], 'modify': [], 'delete': []}
        elif path.name.startswith('review'):
            value = {'consistent': True, 'issues': []}
        else:
            context = json.loads(prompt.split('\n')[-1])
            assert 'evidence' not in context['catalog'][0]
            assert 'id' not in context['catalog'][0]
            assert 'm0001' not in prompt and 'm0002' not in prompt
            assert 'move item to destination' in prompt
            value = {'paragraphs': ['Recognize the goal, acquire and deliver each required object; verify completion.' + ' Explanation.' * 400]}
        validate(value); write(path, value); return value
    monkeypatch.setattr(runner, 'ask', ask)
    state = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    result = await runner.evolve(SimpleNamespace(), insights, tmp_path / 'guide', state, 1, phase)
    assert len(read(result['skill_memory_path'])) == 2
    assert len(read(result['procedure_catalog_path'])) == 1
    assert all('## ' + title in result['skills'] for title in runner.catalog.PARTS.values())
    assert sum(name in ['principles.json', 'workflows.json', 'recovery.json'] for name in calls) == 3
    assert read(tmp_path / 'guide/guide_update.json')['accepted']
    assert 12000 < len(result['skills']) <= 24000
