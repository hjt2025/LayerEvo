import json
from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
from recipe.agent_benchmarks.run_suite import ask, read, write


def reject(value):
    if value != {'ok': True}:
        raise ValueError('missing required evidence')


@pytest.mark.asyncio
async def test_library_review_exhaustion_skips_after_five_cached_edit_attempts(tmp_path, monkeypatch):
    from recipe.alfworld import memory_l1
    monkeypatch.setattr(memory_l1.skill_memory, 'merge_experiences', lambda *args: [])
    async def organize(*args): return {'sections': []}
    async def unexpected_ask(*args): raise AssertionError('Must not start a sixth edit attempt')
    monkeypatch.setattr(memory_l1, 'organize_memory', organize)
    monkeypatch.setattr(memory_l1, 'ask', unexpected_ask)
    monkeypatch.setattr(memory_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda s: []))
    monkeypatch.setattr(memory_l1.arms, 'system_prompt', lambda **kw: '')
    for attempt in range(1, 6):
        write(tmp_path / f'edit_attempt{attempt:02d}/materialization_failed.json',
            {'conflicts': [{'reason': 'contradictory candidate'}]})
    current = {'skills': '', 'skill_entries': [], 'workflow': {}}
    for _ in range(2):
        with pytest.raises(ModelAttemptsExhausted) as caught:
            await memory_l1.evolve('L1', SimpleNamespace(max_evolution_attempts=5), [], tmp_path,
                current=current, experience_epoch=1)
        assert caught.value.details['attempts'] == 5


@pytest.mark.asyncio
async def test_attempts_persist_across_restarts_and_do_not_multiply_inner_retries(tmp_path):
    class Crash(BaseException): pass
    calls = []
    class Model:
        max_evolution_attempts = 5
        def _ask_json(self, prompt): raise AssertionError('Implicit parser retry must not be used')
        def _ask_json_once(self, prompt):
            calls.append(prompt)
            if len(calls) == 2: raise Crash()
            return {}, '{}', SimpleNamespace(usage=None)
    path = tmp_path / 'outline.json'
    with pytest.raises(Crash): await ask(Model(), 'Organize evidence', path, reject)
    assert read(tmp_path / 'outline_attempt_budget.json')['attempts'] == 2
    with pytest.raises(ModelAttemptsExhausted): await ask(Model(), 'Organize evidence', path, reject)
    assert len(calls) == 5
    with pytest.raises(ModelAttemptsExhausted): await ask(Model(), 'Organize evidence; corrected instructions', path, reject)
    assert len(calls) == 5
    with pytest.raises(ModelAttemptsExhausted): await ask(Model(), 'Organize evidence', path, reject)
    assert len(calls) == 5


@pytest.mark.asyncio
async def test_existing_exhausted_retry_is_skipped_but_valid_cache_is_kept(tmp_path):
    class Model:
        max_evolution_attempts = 5
        def _ask_json(self, prompt): raise AssertionError('Must not send another request')
    path = tmp_path / 'outline.json'
    write(tmp_path / 'outline_retry.json', {'attempt': 8, 'error': 'missing coverage', 'payload': {}})
    with pytest.raises(ModelAttemptsExhausted) as result:
        await ask(Model(), 'Organize', path, reject)
    assert result.value.details['attempts'] == 5
    write(path, {'payload': {'ok': True}})
    assert await ask(Model(), 'Organize', path, reject) == {'ok': True}


@pytest.mark.asyncio
async def test_successful_retry_is_cached_and_provider_errors_are_bounded(tmp_path):
    calls = []
    class Model:
        max_evolution_attempts = 5
        def _ask_json(self, prompt):
            calls.append(prompt)
            if len(calls) == 1: raise TimeoutError('provider timeout')
            return {'ok': True}, '{"ok":true}', SimpleNamespace(usage=None)
    path = tmp_path / 'reflection.json'
    assert await ask(Model(), 'Reflect', path, reject) == {'ok': True}
    assert await ask(Model(), 'Reflect', path, reject) == {'ok': True}
    assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['online', 'epoch_roll'])
async def test_exhausted_reflection_or_update_skips_only_its_task_and_resumes(tmp_path, monkeypatch, mode):
    from recipe.alfworld import arms, online_l1, epoch_roll_l1
    runner = online_l1 if mode == 'online' else epoch_roll_l1
    tasks = [SimpleNamespace(task_id=f'train:{i}') for i in range(39)]
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    failures = {'path': '/test/reflection.json', 'limit': 5, 'attempts': 5, 'last_error': 'bad schema'}
    updates = []
    class Backend:
        def __init__(self, *a, **kw): pass
        async def ensure(self, adapter): pass
    async def sample(path, split, state, samples, task_ids=None):
        if split == 'train':
            return {'state': 'complete', 'total': 8 if task_ids else 312,
                'tasks': 1 if task_ids else 39, 'samples_per_task': 8, 'errors': 0}
        return {'total': 18 if split == 'val' else 134, 'tasks': 18 if split == 'val' else 134,
            'samples_per_task': 1, 'passed': 5, 'errors': 0}
    async def analyses(model, phase, output, task_ids=None):
        assert model.max_evolution_attempts == 5
        return [{'task_id': task.task_id, **({'_reflection_failure': failures} if task.task_id == 'train:0' else {})}
            for task in tasks if task_ids is None or task.task_id in task_ids]
    async def evolve(layer, model, insights, output, current, experience_epoch):
        if insights[0]['task_id'] == 'train:1': raise ModelAttemptsExhausted(failures)
        updates.append(insights[0]['task_id'])
        return {**current, 'skills': current['skills'] + 'x'}
    monkeypatch.setattr(runner, 'load_benchmark_tasks', lambda split: tasks)
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda path: None)
    module = SimpleNamespace(reflector=lambda **kw: SimpleNamespace(), analyses=analyses, evolve=evolve)
    summary = await runner.sequence(tmp_path, initial, 1, module=module)
    assert len(summary['selected_state']['skills']) == 37 and len(updates) == 37
    for index in (1, 2):
        saved = read(tmp_path / f'L1/epoch01/task{index:02d}/update.json')
        assert saved['skipped'] and saved['output_state'] == saved['input_state']
        assert (tmp_path / f'L1/epoch01/task{index:02d}/skipped.json').exists()
    assert await runner.sequence(tmp_path, initial, 1, module=module) == summary
    assert len(updates) == 37
