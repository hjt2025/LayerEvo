from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, catalog_guide_l1 as runner
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.asyncio
async def test_one_guide_per_full_epoch_and_validation_rolls_back_only_runtime(tmp_path, monkeypatch):
    tasks = [SimpleNamespace(task_id=f'train:{i}') for i in range(39)]
    calls = []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): pass
    async def sample(path, split, state, samples):
        cached = path / 'summary.json'
        if cached.exists(): return read(cached)
        if split == 'train':
            assert samples == 8
            result = {'state': 'complete', 'total': 312, 'tasks': 39, 'samples_per_task': 8, 'errors': 0}
        elif split == 'val':
            epoch = 0 if path.name == 'initial_validation' else int(path.parent.name[5:])
            result = {'state': 'complete', 'total': 18, 'tasks': 18, 'samples_per_task': 1, 'errors': 0,
                'passed': {0: 7, 1: 6, 2: 8, 3: 7}[epoch]}
        else:
            assert state['skills'] == 'guide-2'
            result = {'state': 'complete', 'total': 134, 'tasks': 134, 'samples_per_task': 1, 'errors': 0, 'passed': 50}
        write(cached, result)
        return result
    async def analyses(model, phase, output):
        assert read(phase / 'summary.json')['total'] == 312
        return [{'task_id': t.task_id} for t in tasks]
    async def evolve(model, insights, output, current, epoch, source_phase):
        assert len(insights) == 39
        calls.append(epoch)
        return {**current, 'skills': f'guide-{epoch}', 'skill_entries': [{'id': 'principles', 'text': f'guide-{epoch}'}],
            'skill_memory_path': f'memory-{epoch}', 'procedure_catalog_path': f'catalog-{epoch}'}
    module = SimpleNamespace(reflector=lambda **kw: SimpleNamespace(), analyses=analyses, evolve=evolve)
    monkeypatch.setattr(runner, 'load_benchmark_tasks', lambda split: tasks)
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda path: None)
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    result = await runner.sequence(tmp_path, initial, module=module)
    assert calls == [1, 2, 3]
    assert [row['accepted'] for row in result['epochs']] == [False, True, False]
    selected = result['selected_state']
    assert selected['skills'] == 'guide-2' and selected['procedure_catalog_path'] == 'catalog-3'
    assert selected['skill_memory_path'] == 'memory-3'
    assert len(list(tmp_path.glob('L1/epoch*/guide/update.json'))) == 3
    assert await runner.sequence(tmp_path, deepcopy(initial), module=module) == result
    assert calls == [1, 2, 3]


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
            value = {'paragraphs': ['Recognize the goal, acquire and deliver each required object; verify completion.']}
        validate(value); write(path, value); return value
    monkeypatch.setattr(runner, 'ask', ask)
    state = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    result = await runner.evolve(SimpleNamespace(), insights, tmp_path / 'guide', state, 1, phase)
    assert len(read(result['skill_memory_path'])) == 2
    assert len(read(result['procedure_catalog_path'])) == 1
    assert all('## ' + title in result['skills'] for title in runner.catalog.PARTS.values())
    assert sum(name in ['principles.json', 'workflows.json', 'recovery.json'] for name in calls) == 3
    assert read(tmp_path / 'guide/guide_update.json')['accepted']


@pytest.mark.asyncio
async def test_review_repairs_receive_original_feedback_and_keep_rejection(tmp_path, monkeypatch):
    from recipe.alfworld import catalog_compile
    monkeypatch.setattr(arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda s: range(len(s) // 4)))
    monkeypatch.setattr(catalog_compile, 'raw_context', lambda guide, records: [
        {'attempts': [{'environment_success': True, 'steps': [
            {'action': 'move item to target', 'observation': 'Goal achieved.'}]}]}])
    procedures = [{'id': 'p001', 'goal': 'deliver', 'conditions': 'holding', 'steps': ['deliver'],
        'completion': 'delivered', 'recovery': 'resume delivery', 'evidence': ['m0001']}]
    records = [{'task_id': 'm0001'}]
    writes = []
    async def ask(model, prompt, path, validate):
        if path.name.startswith('review'):
            value = {'consistent': False, 'issues': ['Guide says discard item; raw feedback requires delivery.']}
        else:
            context = json.loads(prompt.split('\n')[-1])
            assert context['raw_evidence'][0]['attempts'][0]['environment_success']
            assert 'Goal achieved.' in prompt and 'm0001' not in prompt and 'p001' not in prompt
            if path.parent.name != 'compile00':
                assert context['issues'] == ['Guide says discard item; raw feedback requires delivery.']
            writes.append(path)
            value = {'paragraphs': ['Identify the task goal and deliver the held object to the specified destination.']}
        validate(value)
        return value
    result = await catalog_compile.compile_guide(SimpleNamespace(), procedures, records,
        {**arms.RAW, 'skill_entries': []}, tmp_path, runner.guide, ask)
    assert result is None  # Review is never bypassed even when the writer produces valid text.
    assert len(writes) == 3 * (runner.guide.MAX_REPAIRS + 1)
    assert not (tmp_path / 'SKILL.md').exists()
