from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, coherent_guide_l1 as guide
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
        assert len(result['skills']) <= 12000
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
