from copy import deepcopy
from types import SimpleNamespace

import pytest

from layerevo.evolution.skill_memory import merge_experiences, validate_outline
from layerevo.evolution.skill_reflection import reflection_format
from recipe.alfworld import memory_l1, structured_l1


def analysis():
    return {'task_id': 'task:a', 'task_pattern': 'Transfer an object after changing its state',
        'diagnosis': 'Missing precondition', 'reusable_rules': ['Check possession'],
        'comparisons': [{'success_sample': 1, 'failure_sample': 2, 'success_step': 1, 'failure_step': 1,
                         'difference': 'Different object possession', 'lesson': 'Check preconditions'}],
        'procedure': {'applicability': 'A state change must precede transfer',
                      'steps': ['Acquire the requested object.', 'Apply the required state change.', 'Deliver to the requested location.'],
                      'completion': 'Native feedback confirms the goal', 'recovery': 'Inspect the missing precondition',
                      'status': 'observed_success', 'success_sample': 1, 'evidence_steps': [1]}}


def test_memory_preserves_prior_success_procedures_and_complete_outline_coverage():
    source = analysis()
    first = merge_experiences([], [source], 1)
    second = merge_experiences(first, [source], 2)
    assert len(first) == 1 and len(second) == 2
    assert second[0] == first[0] and second[0]['procedure']['steps'] == source['procedure']['steps']
    assert [r['task_id'] for r in second] == ['m0001', 'm0002']
    outline = {'sections': [{'name': 'Stateful transfer', 'scope': 'Transform then deliver',
                            'record_ids': ['m0001', 'm0002'], 'gaps': 'Limited recovery evidence'}]}
    validate_outline(outline, second)
    outline['sections'][0]['record_ids'] = ['m0002']
    with pytest.raises(ValueError): validate_outline(outline, second)


@pytest.mark.asyncio
async def test_online_memory_organization_enforces_required_fields_and_real_record_ids(tmp_path, monkeypatch):
    import jsonschema
    from layerevo.evolution.skill_memory import outline_format
    records = merge_experiences([], [analysis()], 1)
    value = {'sections': [{'name': 'Transfer', 'scope': 'Deliver a held object',
                           'record_ids': ['m0001'], 'gaps': ''}]}
    schema = outline_format(records)['json_schema']['schema']
    jsonschema.validate(value, schema)
    missing = deepcopy(value)
    del missing['sections'][0]['gaps']
    with pytest.raises(jsonschema.ValidationError): jsonschema.validate(missing, schema)
    unknown = deepcopy(value)
    unknown['sections'][0]['record_ids'] = ['m9999']
    with pytest.raises(jsonschema.ValidationError): jsonschema.validate(unknown, schema)
    model = SimpleNamespace(structured_skill_edits=True)
    monkeypatch.setattr(memory_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: range(len(text))))
    async def ask(constrained, prompt, path, validate):
        assert constrained is not model
        assert constrained.response_format == outline_format(records)
        validate(value)
        return value
    monkeypatch.setattr(memory_l1, 'ask', ask)
    assert await memory_l1.organize_memory(model, records, tmp_path) == value
    assert not hasattr(model, 'response_format')


def test_memory_index_preserves_complete_step_pattern_and_lesson_text():
    value = merge_experiences([], [analysis()], 1)[0]
    long_text = 'Observe prerequisites and perform dependent operations. ' * 30 + 'FINAL_CHECK'
    value['task_pattern'] = long_text
    value['procedure']['steps'] = [long_text]
    value['comparisons'][0]['lesson'] = long_text
    index = memory_l1.memory_index([value])
    assert index[0]['pattern'] == long_text
    assert index[0]['steps'] == [long_text]
    assert index[0]['lesson'] == long_text
    index[0]['steps'].append('Another step')
    assert value['procedure']['steps'] == [long_text]


@pytest.mark.asyncio
async def test_materialization_failure_replans_and_resume_skips_rejected_operation(tmp_path, monkeypatch):
    from recipe.agent_benchmarks.run_suite import write
    calls = []
    async def organize(model, records, output):
        return {'sections': [{'name': 'Transfer', 'scope': 'Deliver held input',
            'record_ids': ['m0001'], 'gaps': ''}]}
    monkeypatch.setattr(memory_l1, 'organize_memory', organize)
    monkeypatch.setattr(memory_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    async def ask(model, prompt, path, validate):
        calls.append((path.parent.name, path.name))
        if path.name == 'plan.json':
            if path.parent.name == 'edit_attempt02':
                assert '12000-character limit' in prompt and 'Replan the update' in prompt
            value = {'actions': [{'action': 'add', 'rule_id': 'new1', 'reason': 'm0001 supports an acquisition procedure'}],
                     'rationale': 'Capture supported prerequisites'}
        elif path.name == 'skill_new1.json':
            if path.parent.name == 'edit_attempt01':
                write(path.with_name('skill_new1_retry.json'), {'error': 'Exceeds 12000-character limit'})
                raise RuntimeError('Model did not produce a valid evolution proposal; resume from cached trajectories')
            value = {'edits': [{'rule_id': 'new1', 'skill': {'category': 'transfer',
                'title': 'Acquire then deliver', 'applicability': 'An observed object must be delivered',
                'steps': ['Observe access prerequisites.', 'Acquire the input and confirm possession.'],
                'completion': 'Native feedback confirms delivery.', 'recovery': 'Recheck the failed prerequisite.'},
                'evidence': [{'task_id': 'm0001', 'comparison_index': 0}]}]}
        else:
            value = {'consistent': True, 'conflicts': []}
        validate(value)
        return value
    monkeypatch.setattr(memory_l1, 'ask', ask)
    initial = {**memory_l1.arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    model = SimpleNamespace(structured_skill_edits=True, allow_no_op=False)
    result = await memory_l1.evolve('L1', model, [analysis()], tmp_path, current=initial)
    assert len(result['skill_entries']) == 1
    assert (tmp_path / 'edit_attempt01/materialization_failed.json').exists()
    calls.clear()
    await memory_l1.evolve('L1', model, [analysis()], tmp_path, current=initial)
    assert not any(folder == 'edit_attempt01' for folder, _ in calls)


def test_memory_references_allowed_in_provenance_but_rejected_in_runtime_fields():
    entry = {'id': 'r001', 'skill': {'title': 'Check possession', 'steps': ['Confirm the object is held.']},
             'evidence': [{'task_id': 'm0001', 'comparison_index': 0}]}
    assert 'm0001' not in memory_l1.render_runtime([entry])
    entry['skill']['steps'][0] += ' EVIDENCE: m0001 confirms this.'
    with pytest.raises(ValueError, match='remove them from all skill fields'):
        memory_l1.render_runtime([entry])


@pytest.mark.asyncio
async def test_cached_invalid_materialization_is_regenerated_instead_of_reused_forever(tmp_path):
    from recipe.agent_benchmarks.run_suite import ask, read, write
    path = tmp_path / 'skill_new1.json'
    bad = {'entries': [{'id': 'r001', 'skill': {'steps': ['Cite m0001 in runtime']}}]}
    good = {'entries': [{'id': 'r001', 'skill': {'steps': ['Inspect the observed state before acting.']},
                         'evidence': [{'task_id': 'm0001', 'comparison_index': 0}]}]}
    write(path, {'payload': bad})
    class Model:
        def _ask_json(self, prompt):
            return good, 'valid', SimpleNamespace(usage=None)
    result = await ask(Model(), 'Materialize skill', path, lambda v: memory_l1.render_runtime(v['entries']))
    assert result == good and read(path)['payload'] == good
    assert list(tmp_path.glob('skill_new1.invalid.*.json'))


@pytest.mark.asyncio
async def test_full_step_organization_batches_and_merges_every_record_without_truncation(tmp_path, monkeypatch):
    import json
    records = []
    for i in range(3):
        row = analysis()
        row['task_id'] = f'task:{i}'
        row['procedure']['steps'] = ['x' * 14000 + f'COMPLETE_END_{i}']
        records.append(row)
    records = merge_experiences([], records, 1)
    monkeypatch.setattr(memory_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: range(len(text))))
    observed = []
    async def ask(model, prompt, path, validate):
        assert len(prompt) <= 23500
        rows = json.loads(prompt.rsplit('\n', 1)[1])
        if path.name.startswith('memory_outline_batch'):
            assert len(rows) == 1 and rows[0]['steps'][0].startswith('x' * 14000)
            assert 'COMPLETE_END_' in rows[0]['steps'][0]
            observed.append(rows[0]['id'])
            value = {'sections': [{'name': 'Task family ' + rows[0]['id'], 'scope': 'A complete supported procedure',
                                   'record_ids': [rows[0]['id']], 'gaps': 'Limited recovery evidence'}]}
        else:
            assert path.name == 'memory_outline.json'
            value = {'sections': [section for outline in rows for section in outline['sections']]}
        validate(value)
        return value
    monkeypatch.setattr(memory_l1, 'ask', ask)
    outline = await memory_l1.organize_memory(None, records, tmp_path)
    assert set(observed) == {'m0001', 'm0002', 'm0003'}
    validate_outline(outline, records)
    receipt = json.loads((tmp_path / 'memory_organization.json').read_text())
    assert receipt['batches'] == 3 and receipt['field_truncation'] is False and receipt['merge_levels'] == 1


def test_organization_rejects_an_oversized_single_record_instead_of_silently_cutting_steps(monkeypatch):
    monkeypatch.setattr(memory_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: range(len(text))))
    with pytest.raises(ValueError, match='One complete memory item'):
        memory_l1.organization_batches([{'steps': ['x' * 30000]}], 'Organize full records')


def test_reflection_requires_real_success_evidence_and_marks_all_failure_hypotheses():
    records = [{'sample': 1, 'passed': True, 'steps': [{}]}, {'sample': 2, 'passed': False, 'steps': [{}]}]
    value = analysis()
    del value['task_id']
    memory_l1.validate_reflection(value, records)
    value['procedure']['evidence_steps'] = [99]
    with pytest.raises(ValueError): memory_l1.validate_reflection(value, records)
    value['procedure'].update(status='hypothesis', success_sample=None, evidence_steps=[])
    value['comparisons'][0].update(success_sample=None, success_step=None)
    memory_l1.validate_reflection(value, [records[1]])


@pytest.mark.asyncio
async def test_online_mode_rejects_no_op_in_plan_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    async def ask(model, prompt, path, validate):
        if path.name == 'memory_outline.json':
            value = {'sections': [{'name': 'Stateful transfer', 'scope': 'Transform then deliver',
                                   'record_ids': ['m0001'], 'gaps': 'Limited recovery evidence'}]}
        else:
            assert 'add|modify|delete|no_op' not in prompt
            value = {'actions': [{'action': 'no_op', 'rule_id': '*', 'reason': 'Keep'}], 'rationale': 'Keep'}
        validate(value)
        return value
    monkeypatch.setattr(memory_l1, 'ask', ask)
    with pytest.raises(ValueError, match='no_op is disabled'):
        await memory_l1.evolve('L1', SimpleNamespace(allow_no_op=False), [analysis()], tmp_path,
                              current={**memory_l1.arms.RAW, 'skill_entries': [], 'omit_initial_skill': True})


def test_reflection_transport_keeps_nested_fields_outcomes_and_call_isolation():
    rows = [{'sample': 1, 'passed': True, 'steps': [{}]}, {'sample': 2, 'passed': False, 'steps': [{}]}]
    schema = reflection_format(rows)['json_schema']['schema']
    assert schema['additionalProperties'] is False
    assert schema['properties']['reusable_rules']['items']['type'] == 'string'
    assert 'success_sample' not in schema['properties']
    procedure = schema['properties']['procedure']
    assert procedure['properties']['success_sample']['enum'] == [1]
    failure = reflection_format([rows[1]])['json_schema']['schema']['properties']['procedure']
    assert failure['properties']['status']['enum'] == ['hypothesis']
    assert failure['properties']['evidence_steps']['maxItems'] == 0
    model = SimpleNamespace(response_format={'type': 'json_object'})
    constrained = memory_l1.evidence_reflector(model, rows)
    assert model.response_format == {'type': 'json_object'}
    assert constrained.response_format['type'] == 'json_schema'


@pytest.mark.asyncio
async def test_outline_then_individual_materialization_retains_memory_and_dynamic_categories(tmp_path, monkeypatch):
    events = []
    def tokenizer(): return SimpleNamespace(encode=lambda text: text.split())
    async def ask(reflector, prompt, path, validate):
        events.append(path.name)
        if path.name == 'memory_outline.json':
            value = {'sections': [{'name': 'Stateful transfer', 'scope': 'State before transfer',
                                  'record_ids': ['m0001'], 'gaps': 'None observed'}]}
        elif path.name == 'plan.json':
            value = {'actions': [{'action': 'add', 'rule_id': 'new1', 'reason': 'm0001 supports the procedure'}], 'rationale': 'Cover missing procedure'}
        elif path.name == 'skill_new1.json':
            assert 'Acquire the requested object.' in prompt
            proc = analysis()['procedure']
            skill = {key: proc[key] for key in ['applicability', 'steps', 'completion', 'recovery']}
            value = {'edits': [{'rule_id': 'new1', 'skill': {**skill, 'title': 'Verified stateful transfer',
                               'category': 'learned_stateful_transfer'},
                               'evidence': [{'task_id': 'm0001', 'comparison_index': 0}]}]}
        else:
            value = {'consistent': True, 'conflicts': []}
        validate(value)
        return value
    monkeypatch.setattr(memory_l1.arms, 'tokenizer', tokenizer)
    monkeypatch.setattr(memory_l1, 'ask', ask)
    current = {**memory_l1.arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    state = await memory_l1.evolve('L1', None, [analysis()], tmp_path, current=current)
    assert events == ['memory_outline.json', 'plan.json', 'skill_new1.json', 'review.json']
    assert state['skill_entries'][0]['skill']['category'] == 'learned_stateful_transfer'
    assert 'm0001' not in state['skills'] and state['workflow'] == {}
    assert (tmp_path / 'experience_memory.json').exists()


@pytest.mark.asyncio
async def test_three_epoch_entry_reuses_initial_collection_and_selects_memory_callbacks(tmp_path, monkeypatch):
    from recipe.alfworld import run_memory_l1 as runner
    from recipe.agent_benchmarks.run_suite import read, write
    root = tmp_path / 'run'
    previous = tmp_path / 'previous'
    source = previous / 'L1/epoch01/train'
    write(root / 'handoff.json', {'reused_initial_train': str(source)})
    calls = []
    async def sequence(*args, **kwargs):
        calls.append((args, kwargs))
        assert args[4] == 3
        assert kwargs['first_train_source'] == source
        assert kwargs['analyses_fn'] is memory_l1.analyses
        assert kwargs['evolve_fn'] is memory_l1.evolve
        assert kwargs['reflector_fn'] is memory_l1.reflector
        return []
    monkeypatch.setattr(runner, 'sequence', sequence)
    await runner.run_legacy(root, previous)
    assert read(root / 'manifest.json')['epochs'] == 3
    assert read(root / 'status.json')['state'] == 'complete'
    await runner.run_legacy(root, previous)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_v1_waits_for_complete_v0_before_reusing_collection(tmp_path, monkeypatch):
    from recipe.alfworld import run_memory_l1 as runner
    from recipe.agent_benchmarks.run_suite import read, write
    previous = tmp_path / 'v0'
    root = tmp_path / 'v1'
    source = previous / 'L1/epoch01/train'
    write(source / 'summary.json', {'errors': 0})
    write(previous / 'status.json', {'state': 'running'})
    events = []
    async def sleep(seconds):
        assert read(root / 'status.json')['state'] == 'waiting_for_v0'
        assert not (root / 'handoff.json').exists()
        events.append('wait')
        write(previous / 'summary.json', {'state': 'complete'})
    async def sequence(*args, **kwargs):
        assert read(previous / 'summary.json')['state'] == 'complete'
        assert kwargs['first_train_source'] == source
        events.append('run')
        return []
    monkeypatch.setattr(runner.asyncio, 'sleep', sleep)
    monkeypatch.setattr(runner, 'sequence', sequence)
    await runner.run_legacy(root, previous, wait_for=previous)
    assert events == ['wait', 'run']
    assert read(previous / 'status.json')['state'] == 'running'
