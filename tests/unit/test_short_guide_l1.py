import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import short_guide_l1 as guide
from recipe.agent_benchmarks.provider import tokenizer
from recipe.agent_benchmarks.run_suite import read


def experience():
    return {'task_id': 'task:a', 'applicability': 'Failed evidence search',
        'successful_procedure': None,
        'other_reflection': {'observed_problems': ['OBSERVED: regex search returned no matches'],
            'unverified_suggestions': ['UNVERIFIED: try a smaller window']}}


def edit():
    return {'actions': [{'action': 'add', 'section': 'locate', 'target': '',
        'text': 'Use a literal keyword with grep, as required by its tool contract.'}]}


def test_failure_only_experience_updates_a_short_guide_and_is_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr('recipe.agent_benchmarks.provider.tokenizer', lambda: SimpleNamespace(encode=lambda t: range(len(t)//4)))
    calls = []
    async def ask(model, prompt, path, validate):
        calls.append(path.name)
        assert 'OBSERVED:' in prompt and 'UNVERIFIED:' in prompt
        payload = edit() if path.name == 'edits.json' else {'consistent': True, 'issues': []}
        validate(payload); return payload
    monkeypatch.setattr(guide, 'ask', ask)
    model = SimpleNamespace(base_protocol='grep supports literal patterns only', reflection_input_tokens=23500)
    current = {'skills': '', 'skill_entries': [], 'workflow': {}}
    result = asyncio.run(guide.evolve('L1', model, [experience()], tmp_path, current, 1))
    assert calls == ['edits.json', 'review.json']
    assert 'literal keyword' in result['skills'] and len(result['skills']) <= 4000
    assert all('## '+title in result['skills'] for title in guide.SECTIONS.values())
    assert read(tmp_path/'experience_memory.json')[0]['successful_procedure'] is None
    assert current['skills'] == ''


def test_three_failed_reviews_preserve_the_previous_skill_and_new_experience(tmp_path, monkeypatch):
    monkeypatch.setattr('recipe.agent_benchmarks.provider.tokenizer', lambda: SimpleNamespace(encode=lambda t: range(len(t)//4)))
    calls = []
    async def ask(model, prompt, path, validate):
        calls.append(path.name)
        payload = edit() if path.name == 'edits.json' else {'consistent': False, 'issues': ['Unsupported claim']}
        validate(payload); return payload
    monkeypatch.setattr(guide, 'ask', ask)
    current = {'skills': '', 'skill_entries': [], 'workflow': {}}
    result = asyncio.run(guide.evolve('L1', SimpleNamespace(base_protocol='Contract'),
        [experience()], tmp_path, current, 1))
    assert calls.count('review.json') == 3
    assert result['skills'] == current['skills'] and result['skill_entries'] == []
    assert read(tmp_path/'skipped.json')['experience_preserved'] is True


def test_runtime_state_reconstructs_the_accepted_guide_without_hidden_rollback_state():
    empty = guide.sections([])
    candidate = guide.apply(empty, edit())
    accepted = [{'id': key, 'rules': candidate[key]} for key in guide.SECTIONS]
    assert guide.render(guide.sections(accepted)) == guide.render(candidate)
    assert guide.sections([]) == empty
    with pytest.raises(ValueError, match='exactly'):
        guide.apply(candidate, {'actions': [{'action': 'modify', 'section': 'locate',
            'target': 'not an existing rule', 'text': 'replacement'}]})
