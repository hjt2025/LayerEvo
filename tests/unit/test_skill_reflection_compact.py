from copy import deepcopy
from types import SimpleNamespace

import pytest

from layerevo.evolution import skill_reflection_compact as compact
from recipe.alfworld import compact_l1, memory_l1
from recipe.agent_benchmarks.run_suite import write


def records():
    return [{'sample': i, 'passed': i == 1,
             'steps': [{'action': 'inspect', 'observation': 'Object located'},
                       {'action': 'transfer', 'observation': 'Goal confirmed'}]} for i in range(1, 9)]


def reflection():
    return {'applicability': 'Transfer an observed object to its requested destination',
        'successful_procedure': {'steps': ['Locate the object and confirm access.',
            'Acquire the object, reach the destination, and transfer it.'],
            'completion': 'Environment confirms the requested goal', 'evidence': {'sample': 1, 'steps': [1, 2]}},
        'failure_lessons': [{'trigger': 'Transfer has no effect before reaching the destination',
            'correction': 'Reach the observed destination before transferring',
            'evidence': {'failure_sample': 2, 'failure_steps': [2], 'success_sample': 1, 'success_steps': [1, 2]}}]}


def test_compact_schema_has_only_three_model_generated_fields():
    schema = compact.reflection_format(records())['json_schema']['schema']
    assert set(schema['properties']) == {'applicability', 'successful_procedure', 'failure_lessons'}
    assert schema['properties']['successful_procedure']['properties']['evidence']['properties']['sample']['enum'] == [1]
    failed = [{**row, 'passed': False} for row in records()]
    assert compact.reflection_format(failed)['json_schema']['schema']['properties']['successful_procedure'] == {'type': 'null'}


@pytest.mark.parametrize('passed', [True, False])
def test_uniform_outcome_schema_has_no_impossible_nested_array_constraints(passed):
    rows = [{**row, 'passed': passed} for row in records()]
    schema = compact.reflection_format(rows)['json_schema']['schema']
    def check(value):
        if isinstance(value, dict):
            if 'minItems' in value and 'maxItems' in value:
                assert value['minItems'] <= value['maxItems']
            for child in value.values(): check(child)
        elif isinstance(value, list):
            for child in value: check(child)
    check(schema)
    if passed:
        lessons = schema['properties']['failure_lessons']
        assert lessons['maxItems'] == 0 and lessons['items'] == {'type': 'null'}


def test_planning_schema_disallows_nonexistent_rule_edits_and_no_op():
    schema = compact.planning_format([])['json_schema']['schema']
    choices = schema['properties']['actions']['items']['anyOf']
    assert len(choices) == 1
    assert choices[0]['properties']['action']['enum'] == ['add']
    assert 'new1' in choices[0]['properties']['rule_id']['enum']
    assert 'm0001' not in choices[0]['properties']['rule_id']['enum']
    choices = compact.planning_format([{'id': 'r003'}])['json_schema']['schema']['properties']['actions']['items']['anyOf']
    assert choices[1]['properties']['rule_id']['enum'] == ['r003']
    assert choices[1]['properties']['action']['enum'] == ['modify', 'delete']


def test_materialization_schema_keeps_required_skill_fields_and_real_evidence_ids():
    row = compact.to_memory({'task_id': 'm0001', **reflection()})
    schema = compact.materialization_format('new1', [row])['json_schema']['schema']
    edit = schema['properties']['edits']['items']
    assert edit['properties']['rule_id']['enum'] == ['new1']
    assert set(edit['properties']['skill']['required']) == {'category', 'title', 'applicability', 'steps', 'completion', 'recovery'}
    assert edit['properties']['evidence']['items']['properties']['task_id']['enum'] == ['m0001']


@pytest.mark.parametrize('kind', ['mixed', 'all_success', 'all_failure'])
def test_outcomes_determine_presence_of_successful_workflow_and_failure_lessons(kind):
    import jsonschema
    rows, value = records(), reflection()
    if kind == 'all_failure':
        rows = [{**row, 'passed': False} for row in rows]
        value['successful_procedure'] = None
        value['failure_lessons'][0]['evidence'].update(success_sample=None, success_steps=[])
    elif kind == 'all_success':
        rows = [{**row, 'passed': True} for row in rows]
        value['failure_lessons'] = []
    compact.validate(value, rows)
    jsonschema.validate(value, compact.reflection_format(rows)['json_schema']['schema'])
    memory = compact.to_memory({'task_id': 'train:a', **value})
    assert memory['procedure']['status'] == ('hypothesis' if kind == 'all_failure' else 'observed_success')
    if kind == 'all_failure':
        assert memory['procedure']['steps'] == [] and memory['failure_lesson_status'] == ['hypothesis']
    view = compact.record_view(memory)
    assert 'comparisons' not in view and 'procedure' not in view and 'task_pattern' not in view
    assert view['successful_procedure'] == value['successful_procedure']


@pytest.mark.parametrize('corrupt', ['wrong_success', 'bad_step', 'empty_success', 'missing_procedure',
                                     'false_evidence', 'extra_diagnosis', 'invisible', 'unsorted'])
def test_reflection_rejects_outcome_mismatch_invalid_refs_and_missing_success_workflow(corrupt):
    rows, value, visible = records(), reflection(), None
    if corrupt == 'wrong_success': value['successful_procedure']['evidence']['sample'] = 2
    if corrupt == 'bad_step': value['failure_lessons'][0]['evidence']['failure_steps'] = [99]
    if corrupt == 'empty_success': value['failure_lessons'][0]['evidence']['success_steps'] = []
    if corrupt == 'missing_procedure': value['successful_procedure'] = None
    if corrupt == 'false_evidence': value['failure_lessons'][0]['evidence']['success_sample'] = None
    if corrupt == 'extra_diagnosis': value['diagnosis'] = 'Redundant text'
    if corrupt == 'invisible': visible = {row['sample']: {1} for row in rows}
    if corrupt == 'unsorted': value['successful_procedure']['evidence']['steps'] = [2, 1]
    with pytest.raises(ValueError): compact.validate(value, rows, visible=visible)


def test_all_failure_cannot_claim_successful_procedure():
    with pytest.raises(ValueError, match='successful_procedure:null'):
        compact.validate(reflection(), [{**row, 'passed': False} for row in records()])


def test_memory_index_preserves_full_success_steps_and_all_failure_lessons():
    value = reflection()
    value['successful_procedure']['steps'][0] = 'Long complete step ' * 100
    value['failure_lessons'].append(deepcopy(value['failure_lessons'][0]))
    row = compact.to_memory({'task_id': 'train:a', **value})
    row.update(task_id='m0001', epoch=1)
    index = memory_l1.memory_index([row])[0]
    assert index['steps'] == value['successful_procedure']['steps']
    assert index['failure_lessons'] == value['failure_lessons']
    assert index['completion'] == value['successful_procedure']['completion']
    assert memory_l1.experience_view(row) == compact.record_view(row)


@pytest.mark.asyncio
async def test_adapter_saves_three_field_reflection_with_strict_outcome_schema(tmp_path, monkeypatch):
    task = 'train:a'
    write(tmp_path / 'train/tasks/train_a/sample01/initial_observation.json', {'observation': 'Public task and room'})
    monkeypatch.setattr(compact_l1.arms, 'training_evidence', lambda phase, task_ids: {task: records()})
    monkeypatch.setattr(compact_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    model = SimpleNamespace(response_format={'type': 'json_object'})
    async def ask(reflector, prompt, path, validate):
        assert 'successful_procedure' in prompt and 'diagnosis' not in prompt
        assert 'Public task and room' in prompt
        assert reflector.response_format['json_schema']['name'] == 'compact_skill_reflection'
        value = reflection(); validate(value); return value
    monkeypatch.setattr(compact_l1, 'ask', ask)
    result = await compact_l1.analyses(model, tmp_path / 'train', tmp_path / 'analysis', task_ids=[task])
    assert set(result[0]) == {'task_id', 'applicability', 'successful_procedure', 'failure_lessons'}
    assert model.response_format == {'type': 'json_object'}


@pytest.mark.asyncio
async def test_compact_record_reaches_skill_materialization_without_redundant_legacy_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    async def ask(model, prompt, path, validate):
        if path.name == 'memory_outline.json':
            value = {'sections': [{'name': 'Stateful transfer', 'scope': 'Acquire then deliver',
                                   'record_ids': ['m0001'], 'gaps': 'Limited recovery evidence'}]}
        elif path.name == 'plan.json':
            value = {'actions': [{'action': 'add', 'rule_id': 'new1', 'reason': 'Preserve successful workflow in m0001'}],
                     'rationale': 'Keep the full successful procedure'}
        elif path.name == 'skill_new1.json':
            assert 'successful_procedure' in prompt and 'failure_lessons' in prompt
            assert '"comparisons"' not in prompt and '"task_pattern"' not in prompt
            source = reflection()
            value = {'edits': [{'rule_id': 'new1', 'skill': {'category': 'Stateful transfer',
                'title': 'Acquire and deliver an observed object', 'applicability': source['applicability'],
                'steps': source['successful_procedure']['steps'],
                'completion': source['successful_procedure']['completion'],
                'recovery': source['failure_lessons'][0]['correction']},
                'evidence': [{'task_id': 'm0001', 'comparison_index': 0}]}]}
        else:
            value = {'consistent': True, 'conflicts': []}
        validate(value); return value
    monkeypatch.setattr(memory_l1, 'ask', ask)
    result = await compact_l1.evolve('L1', SimpleNamespace(allow_no_op=False),
        [{'task_id': 'train:a', **reflection()}], tmp_path,
        current={**memory_l1.arms.RAW, 'skill_entries': [], 'omit_initial_skill': True}, experience_epoch=1)
    assert 'Acquire the object, reach the destination, and transfer it.' in result['skills']


@pytest.mark.asyncio
async def test_v4_document_is_created_before_compact_reflection(tmp_path, monkeypatch):
    task = 'train:a'
    write(tmp_path / 'train/tasks/train_a/sample01/initial_observation.json', {'observation': 'Public goal'})
    monkeypatch.setattr(compact_l1.arms, 'training_evidence', lambda phase, task_ids: {task: records()})
    monkeypatch.setattr(compact_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    events = []
    async def ask(model, prompt, path, validate):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.parent.name == 'intermediate_documents':
            events.append('document')
            value = {'task_summary': 'Transfer an observed object',
                'attempts': [{'sample': row['sample'], 'passed': row['passed'], 'key_steps': [1, 2],
                              'explanation': 'Observed action feedback'} for row in records()],
                'successful_procedure': ['Acquire and transfer the object'],
                'failure_causes': [{'samples': [2], 'cause': 'Missing observed prerequisite',
                    'correction': 'Inspect prerequisite', 'verified_success_sample': 1}],
                'invariants': ['Use observed action names'], 'uncertainties': ['Limited recovery evidence']}
        else:
            events.append('reflection')
            assert (path.parent / 'intermediate_documents/train_a.md').exists()
            value = reflection()
        validate(value); return value
    monkeypatch.setattr(compact_l1, 'ask', ask)
    result = await compact_l1.analyses(SimpleNamespace(), tmp_path / 'train', tmp_path / 'analysis',
                                       task_ids=[task], intermediate_documents=True)
    assert events == ['document', 'reflection']
    assert result[0]['successful_procedure'] == reflection()['successful_procedure']
