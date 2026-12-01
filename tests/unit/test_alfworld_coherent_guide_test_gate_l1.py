from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, coherent_guide_test_gate_l1 as guide
from recipe.alfworld.online_l1 import gate_skill
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
from recipe.agent_benchmarks.run_suite import read, write


def insight(tmp_path):
    phase = tmp_path / 'raw'
    folder = phase / 'tasks/train_0/sample01'
    write(folder / 'attempt.json', {'task_id': 'train:0', 'actions': [
        {'action': 'take item from source', 'observation': 'You hold the item'},
        {'action': 'move item to destination', 'observation': 'Item delivered'}]})
    write(folder / 'initial_observation.json', {'observation': 'Put item at destination'})
    return {'task_id': 'train:0', 'source_phase': str(phase), 'applicability': 'Deliver a required object',
        'successful_procedure': {'steps': ['Acquire object', 'Deliver object'],
            'completion': 'Required object delivered', 'evidence': {'sample': 1, 'steps': [1, 2]}},
        'failure_lessons': []}


@pytest.mark.asyncio
@pytest.mark.parametrize('accepted', [True, False])
async def test_whole_guide_repairs_existing_draft_and_retains_memory_on_failure(tmp_path, monkeypatch, accepted):
    monkeypatch.setattr(arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda s: list(range(len(s) // 4))))
    calls, repair_inputs = [], []
    async def ask(model, prompt, path, validate):
        if path.exists():
            value = read(path);validate(value);return value
        calls.append(str(path))
        if path.name.startswith('outline_'):
            value = {key: 'Supported end-to-end task structure m0001' for key in guide.PARTS}
        elif path.name.startswith('review'):
            consistent = accepted and path.parent.name == 'guide_attempt01'
            value = {'consistent': consistent, 'issues': [] if consistent else ['Final delivery omitted']}
        else:
            context = json.loads(prompt.split('\n')[-1])
            repair_inputs.append((path.parent.name, context['current_whole_guide']))
            assert 'take item from source' in prompt and 'move item to destination' in prompt
            assert 'Raw observations outrank reflection' in prompt
            value = {'text': f"### {context['part']}\nRecognize the goal, acquire the item, deliver it and verify all conditions."}
        validate(value);write(path, value);return value
    monkeypatch.setattr(guide, 'ask', ask)
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    output = tmp_path / 'update'
    result = await guide.evolve('L1', SimpleNamespace(max_evolution_attempts=5), [insight(tmp_path)],
        output, current=initial, experience_epoch=1)
    assert initial['skills'] == '' and initial['skill_entries'] == []
    assert len(read(result['skill_memory_path'])) == 1
    record = read(output / 'guide_update.json')
    assert record['accepted'] == accepted
    if accepted:
        assert [e['id'] for e in result['skill_entries']] == list(guide.PARTS)
        assert len(result['skills']) <= 24000
        assert all('## ' + title in result['skills'] for title in guide.PARTS.values())
        assert 'm0001' not in result['skills']
        assert len([x for x in calls if '/review' in x]) == 2
        assert 'Recognize the goal' in next(text for attempt, text in repair_inputs if attempt == 'guide_attempt01')
        previous = {'total': 18, 'tasks': 18, 'samples_per_task': 1, 'passed': 8, 'errors': 0}
        kept, selected = gate_skill(initial, result, previous, {**previous, 'passed': 7})
        assert not kept and selected['skills'] == '' and selected['skill_entries'] == []
        assert selected['skill_memory_path'] == result['skill_memory_path']
    else:
        assert result['skills'] == '' and record['memory_retained']
        assert len([x for x in calls if '/review' in x]) == 4
    before = len(calls)
    assert await guide.evolve('L1', SimpleNamespace(max_evolution_attempts=5), [insight(tmp_path)],
        output, current=deepcopy(initial), experience_epoch=1) == result
    assert len(calls) == before


@pytest.mark.asyncio
async def test_format_retry_exhaustion_preserves_new_training_memory(tmp_path, monkeypatch):
    async def exhausted(*args, **kwargs):
        raise ModelAttemptsExhausted({'path': 'outline', 'attempts': 5, 'last_error': 'invalid format'})
    monkeypatch.setattr(guide, 'organize', exhausted)
    state = {**arms.RAW, 'skill_entries': [], 'omit_initial_skill': True}
    result = await guide.evolve('L1', SimpleNamespace(), [insight(tmp_path)], tmp_path / 'update',
                                current=state, experience_epoch=1)
    assert not read(tmp_path / 'update/guide_update.json')['accepted']
    assert read(result['skill_memory_path'])[0]['source_task_id'] == 'train:0'


def test_runtime_guide_excludes_metadata_and_enforces_whole_budget():
    with pytest.raises(ValueError):
        guide.validate_text({'text': 'Use m0001 as task instructions'})
    with pytest.raises(ValueError):
        guide.validate_text({'text': 'x' * (guide.PART_BUDGET + 1)})
    assert len(guide.render({key: 'x' * guide.PART_BUDGET for key in guide.PARTS})) <= guide.MAX_CHARACTERS


def test_host_normalizes_heading_levels_without_rejecting_or_dropping_content():
    text = '# Recognition\nIdentify the full goal.\n## Delivery\nDeliver all required objects.\n### Checks\nVerify completion.'
    guide.validate_text({'text': text})
    normalized = guide.normalize_headings(text)
    assert normalized == '### Recognition\nIdentify the full goal.\n### Delivery\nDeliver all required objects.\n### Checks\nVerify completion.'
    assert guide.normalize_headings(normalized) == normalized


from recipe.alfworld import coherent_guide_test_gate_l1 as runner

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
