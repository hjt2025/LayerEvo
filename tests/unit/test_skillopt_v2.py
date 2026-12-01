import pytest

from recipe.alfworld.skillopt_v2 import START, END, apply_patch, validate_pool, split_guidance


def edit(op, target='', content=''):
    return {'op': op, 'target': target, 'content': content, 'support': ['t0001']}


def test_document_edits_are_atomic_exact_and_preserve_protected_guidance():
    text = '# Search\nInspect containers.\n\n' + START + '\nPreserve observed facts.\n' + END
    updated = apply_patch(text, [edit('replace', 'Inspect containers.', 'Open observed closed containers.'),
                                 edit('append', content='## Recovery\nChange strategy after failed preconditions.')])
    assert 'Open observed closed containers.' in updated
    assert split_guidance(updated)[1] == 'Preserve observed facts.'
    assert apply_patch(text, [edit('replace', 'Preserve observed facts.', 'Unsupported')]) == text
    assert apply_patch('repeat repeat', [edit('delete', 'repeat')]) == 'repeat'
    with pytest.raises(ValueError): apply_patch('# Search\n' + START + '\nGo to cabinet 3\n' + END, [])
    with pytest.raises(ValueError): apply_patch('', [edit('append', content='Use t0001 as evidence.')])
    assert apply_patch(text, []) == text


def test_patch_support_cannot_be_invented():
    value = {'reasoning': 'Observed repeated pattern', 'edits': [edit('append', content='Use observable prerequisites.')]}
    validate_pool(value, {'t0001'})
    with pytest.raises(ValueError): validate_pool(value, {'t0002'})


def test_empty_skill_uses_official_fallback_and_skipping_semantics():
    from recipe.alfworld.skillopt_v2 import edit_applicability
    pool = [edit('replace', '', 'An invented replacement'),
            edit('append', content='## Procedure\nCheck prerequisites.'),
            edit('insert_after', '# Missing heading', 'Another instruction')]
    checks = edit_applicability('', pool)
    assert [row['applicable_alone'] for row in checks] == [True, True, True]
    assert apply_patch('', [pool[0]]) == ''
    assert 'Another instruction' in apply_patch('', [pool[2]])
    assert pool[0]['op'] == 'replace' and pool[2]['target'] == '# Missing heading'


@pytest.mark.parametrize('skill,edits', [
    ('', [edit('append', 'ignored heading', '## Search\nInspect observations.')]),
    ('', [edit('insert_after', '# Missing', '## Search\nInspect observations.')]),
    ('', [edit('replace', '', 'Cannot replace an empty target')]),
    ('text text', [edit('replace', 'text', 'changed')]),
    ('text text', [edit('delete', 'text', 'ignored content')]),
    ('# Search\nOriginal text', [edit('insert_after', '# Search', 'New section')]),
    ('# Search\nOriginal text', [edit('replace', '# Absent', 'Skipped')]),
    ('# Search\n' + START + '\nProtected advice\n' + END,
     [edit('insert_after', '# Absent', 'New section'), edit('delete', 'Protected advice')]),
])
def test_document_operations_match_pinned_official_source(skill, edits):
    from recipe.alfworld.upstream.skillopt_skill import apply_patch as official
    assert apply_patch(skill, edits) == official(skill, {'edits': edits}).strip()


def test_provenance_lines_are_removed_from_runtime_content_but_metadata_is_retained():
    patch = edit('append', 'ignored', '## Search\\nInspect observations.\\n**Support**: t0001,t0002')
    result = apply_patch('', [patch])
    assert result == '## Search\nInspect observations.'
    assert patch['support'] == ['t0001'] and 't0001' in patch['content']


def test_vendored_official_source_matches_pinned_checksum():
    import hashlib
    import json
    from pathlib import Path
    from recipe.alfworld.upstream import skillopt_skill
    path = Path(skillopt_skill.__file__)
    record = json.loads(path.with_suffix('.source.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']


def test_merge_transport_uses_strict_edit_schema_without_changing_actor_budget():
    from types import SimpleNamespace
    from recipe.alfworld.skillopt_v2 import merge_reflector
    model = SimpleNamespace(max_tokens=4096, response_format={'type': 'json_object'})
    merge = merge_reflector(model, {'t0002', 't0001'})
    assert model.max_tokens == 4096 and model.response_format == {'type': 'json_object'}
    assert merge.max_tokens == 16384
    assert merge_reflector(model, {'t0001'}, input_tokens=14336).max_tokens == 16384
    assert merge_reflector(model, {'t0001'}, input_tokens=20000).max_tokens == 10720
    assert merge_reflector(model, {'t0001'}, input_tokens=22528).max_tokens == 8192
    with pytest.raises(ValueError, match='insufficient context'):
        merge_reflector(model, {'t0001'}, input_tokens=22529)
    schema = merge.response_format['json_schema']['schema']
    assert set(schema['properties']) == {'reasoning', 'edits'} and not schema['additionalProperties']
    item = schema['properties']['edits']['items']
    assert item['properties']['support']['items']['enum'] == ['t0001', 't0002']
    assert merge_reflector(model, set()).response_format['json_schema']['schema']['properties']['edits']['maxItems'] == 0


@pytest.mark.asyncio
async def test_skillopt_style_update_ranks_applies_and_keeps_train_success_counts(tmp_path, monkeypatch):
    from recipe.alfworld import skillopt_v2 as optimizer
    rows = [{'id': 't0001', 'task_id': 'train:a', 'passed': True}, {'id': 't0002', 'task_id': 'train:b', 'passed': False}]
    patch = edit('append', content='## Procedure\nConfirm observed prerequisites before acting.')
    patches = [{'source_type': 'success', 'reasoning': 'Successful procedure', 'edits': [patch]}]
    async def ask(reflector, prompt, path, validate):
        if path.name.startswith('merge_'):
            value = {'reasoning': 'Keep supported procedure', 'edits': [patch]}
        elif path.name.startswith('selection_'):
            value = {'reasoning': 'Supported and complementary', 'selected_indices': [0]}
        else:
            value = {'consistent': True, 'reason': 'Matches evidence'}
        validate(value)
        return value
    monkeypatch.setattr(optimizer, 'ask', ask)
    from types import SimpleNamespace
    monkeypatch.setattr(optimizer.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    current = {**optimizer.arms.RAW, 'omit_initial_skill': True}
    result = await optimizer.evolve('L1', None, [{'records': rows, 'patches': patches}], tmp_path, current)
    assert result['skills'].startswith('## Procedure')
    assert result['train_success_counts'] == {'train:a': 1, 'train:b': 0}
    assert result['adapter'] is None and result['omit_initial_skill']


@pytest.mark.asyncio
async def test_later_epoch_uses_train_comparison_for_protected_slow_update(tmp_path, monkeypatch):
    from recipe.alfworld import skillopt_v2 as optimizer
    rows = [{'id': 't0001', 'task_id': 'train:a', 'passed': True}]
    async def ask(reflector, prompt, path, validate):
        if path.name.startswith('merge_'):
            value = {'reasoning': 'No supported fast edit', 'edits': []}
        elif path.name.startswith('selection_'):
            value = {'reasoning': 'Retain current document', 'selected_indices': []}
        elif path.name == 'slow_update.json':
            assert 'previous_input_skill' in prompt and '"before": 0, "now": 1' in prompt
            value = {'reasoning': 'Sampled improvement', 'guidance': 'Confirm prerequisites before acting.'}
        else:
            value = {'consistent': True, 'reason': 'Consistent'}
        validate(value)
        return value
    monkeypatch.setattr(optimizer, 'ask', ask)
    from types import SimpleNamespace
    monkeypatch.setattr(optimizer.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    current = {**optimizer.arms.RAW, 'skills': '## Search\nInspect observed containers.',
               'previous_input_skill': '', 'train_success_counts': {'train:a': 0}}
    result = await optimizer.evolve('L1', None, [{'records': rows, 'patches': []}], tmp_path, current)
    assert split_guidance(result['skills'])[1] == 'Confirm prerequisites before acting.'
    assert result['previous_input_skill'] == current['skills']


@pytest.mark.asyncio
async def test_v2_waits_for_v1_and_runs_three_epochs(tmp_path, monkeypatch):
    from recipe.alfworld import run_skillopt_v2 as runner
    from recipe.agent_benchmarks.run_suite import read, write
    previous = tmp_path / 'v1'
    root = tmp_path / 'v2'
    events = []
    async def sleep(seconds):
        assert read(root / 'status.json')['state'] == 'waiting_for_v1'
        events.append('wait')
        write(previous / 'summary.json', {'state': 'complete'})
    async def sequence(*args, **kwargs):
        assert read(previous / 'summary.json')['state'] == 'complete'
        assert args[4] == 3
        assert kwargs['evolve_fn'] is runner.skillopt_v2.evolve
        events.append('run')
        return []
    monkeypatch.setattr(runner.asyncio, 'sleep', sleep)
    monkeypatch.setattr(runner, 'sequence', sequence)
    await runner.run(root, previous)
    assert events == ['wait', 'run']
    assert read(root / 'manifest.json')['version'] == 'v2'
    assert read(root / 'status.json')['state'] == 'complete'
