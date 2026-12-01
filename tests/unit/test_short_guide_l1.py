import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import short_guide_l1 as guide
from recipe.agent_benchmarks.provider import tokenizer
from recipe.agent_benchmarks.run_suite import read
from recipe.officeqa import skillopt_skill_eval as public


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


def test_public_skill_evaluation_injects_the_original_text_without_evolving_or_rerunning_baseline(tmp_path, monkeypatch):
    from recipe.agent_benchmarks.run_suite import write
    source=tmp_path/'source'; skill=tmp_path/'official.md'; skill.write_text('# Original skill\nUnchanged rule.\n')
    write(source/'splits.json', {'train': [], 'val': [], 'test': ['task:a']})
    write(source/'baseline/summary.json', {'state': 'complete', 'errors': 0, 'total': 1, 'passed': 0})
    monkeypatch.setattr(public.office, 'validate_splits', lambda s: None)
    calls = []
    async def phase(root, ids, state, samples, label):
        calls.append((root, ids, state, samples))
        assert state['skills'] == skill.read_text() and state['adapter'] is None
        return {'state': 'complete', 'total': 1, 'passed': 1}
    monkeypatch.setattr(public.office, 'phase', phase)
    root = tmp_path/'eval'
    result = asyncio.run(public.run(root, source, skill, 'https://example.com/original'))
    assert result['delta_correct'] == 1 and len(calls) == 1
    assert read(root/'manifest.json')['skill_modified'] is False
    asyncio.run(public.run(root, source, skill, 'https://example.com/original'))
    assert len(calls) == 1


def test_spreadsheet_public_skill_uses_all_280_test_items_with_existing_baseline(tmp_path, monkeypatch):
    from recipe.agent_benchmarks.run_suite import write
    from recipe.spreadsheet_evolution import v17 as sheet
    source = tmp_path/'source'
    splits = {'train': [str(i) for i in range(80)], 'val': [str(i) for i in range(80, 120)],
              'test': [str(i) for i in range(120, 400)]}
    write(source/'splits.json', splits)
    write(source/'baseline/summary.json', {'state': 'complete', 'errors': 0, 'total': 280, 'passed': 48})
    skill = tmp_path/'skill.md'; skill.write_text('# Original spreadsheet skill\nInspect then write.\n')
    calls = []
    async def phase(root, ids, state, samples, label):
        calls.append(root)
        assert ids == splits['test'] and samples == 1
        assert state['skills'] == skill.read_text() and state['adapter'] is None
        return {'state': 'complete', 'total': 280, 'passed': 60}
    monkeypatch.setattr(sheet, 'phase', phase)
    output = tmp_path/'eval'
    result = asyncio.run(public.run(output, source, skill, 'https://example.com/skill', 'spreadsheetbench'))
    assert len(calls) == 1 and result['delta_correct'] == 12
    manifest = read(output/'manifest.json')
    assert manifest['max_code_generation_rounds'] == 30 and manifest['max_completion_tokens'] == 4096
    assert manifest['split_counts'] == {'train': 80, 'val': 40, 'test': 280}
