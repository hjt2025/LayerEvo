import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import isolated_l1 as isolated
from recipe.agent_benchmarks.run_suite import read, write
from recipe.alfworld import memory_l1


def tool_step(name, pattern, feedback, commentary='FAILED_NARRATIVE'):
    return {'action': json.dumps({'role': 'assistant', 'content': commentary, 'tool_calls': [
        {'function': {'name': name, 'arguments': json.dumps({'pattern': pattern})}}]}),
        'observation': json.dumps([{'result': feedback}])}


def attempts():
    return [{'task_id': 'task:a', 'sample': i, 'passed': i == 1, 'initial_observation': 'Public task',
        'steps': [tool_step('grep', 'FAILED_REGEX.*', '[no matches]'),
                  tool_step('read', 'successful', 'OBSERVED_SUCCESS: amount=4.826; unit=percent'),
                  {'action': json.dumps({'role': 'assistant', 'content': '<answer>0.272</answer>'}),
                   'observation': ''}] if i == 1 else [
                       tool_step('read', 'FAILED_TRAJECTORY', 'A successful read inside a failed attempt')]}
        for i in range(1, 9)]


def test_partition_removes_unsuccessful_operations_and_model_claims_before_summarizing():
    rows = attempts(); before = deepcopy(rows)
    yes, other, provenance = isolated.operation_views(rows)
    positive = json.dumps(yes)
    assert 'OBSERVED_SUCCESS' in positive and '0.272' in positive
    assert all(secret not in positive for secret in ['FAILED_REGEX', 'FAILED_NARRATIVE', 'FAILED_TRAJECTORY'])
    assert 'FAILED_REGEX' in json.dumps(other) and len(yes) == 1
    assert provenance[0]['included_original_steps'] == [2, 3]
    assert rows == before


def test_successful_code_retains_executed_program_without_failed_program_or_explanation():
    rows = [{'sample': 1, 'passed': True, 'initial_observation': 'Workbook task', 'steps': [
        {'action': '```python\nwb.sheets()\n```', 'observation': 'AttributeError: sheets'},
        {'action': 'False explanation: use wb.sheets().\n```python\nwb.save(output_path)\n```',
         'observation': 'Saved workbook'}]}]
    yes, other, _ = isolated.operation_views(rows)
    assert yes[0]['steps'] == [{'action': 'wb.save(output_path)\n', 'observation': 'Saved workbook'}]
    assert 'wb.sheets' in json.dumps(other) and 'wb.sheets' not in json.dumps(yes)


def test_correct_final_answer_without_observed_operations_cannot_seed_workflow():
    rows = [{'sample': 1, 'passed': True, 'initial_observation': 'Public task', 'steps': [
        tool_step('grep', 'guessed.*', '[no matches]'),
        {'action': json.dumps({'content': '<answer>42</answer>'}), 'observation': ''}]}]
    yes, other, provenance = isolated.operation_views(rows)
    assert yes == [] and len(other[0]['steps']) == 2
    assert provenance[0]['included_operations'] == 0


def test_two_reflections_use_disjoint_contexts_and_no_model_written_citations(tmp_path, monkeypatch):
    model = SimpleNamespace(base_protocol='grep uses literal matching')
    for row in attempts():
        phase = tmp_path/'phase'
        write(phase/f'sample{row["sample"]:02d}.json', [row])
    calls = []
    async def context(model, rows, instruction, output):
        prompt = instruction+'\n'+json.dumps(rows)
        if instruction == isolated.SUCCESS:
            assert 'FAILED_REGEX' not in prompt and 'FAILED_TRAJECTORY' not in prompt
        return prompt
    async def ask(model, prompt, path, validate):
        calls.append(path.name)
        if path.name == 'success.json':
            assert 'FAILED_REGEX' not in prompt
            value = {'applicability': 'Extract a value', 'steps': ['Read the amount and unit'],
                     'completion': 'Final answer submitted'}
        else:
            assert path.name == 'other.json' and 'FAILED_REGEX' in prompt
            value = {'observed_problems': ['FAILED_OTHER_NOTE'], 'unverified_suggestions': []}
        validate(value); return value
    monkeypatch.setattr(isolated, 'context', context)
    monkeypatch.setattr(isolated, 'ask', ask)
    result = asyncio.run(isolated.reflect(model, phase, ['task:a'], tmp_path/'reflection'))[0]
    assert calls == ['success.json', 'other.json']
    assert 'evidence' not in result['successful_procedure']
    assert 'FAILED_OTHER_NOTE' in json.dumps(result['other_reflection'])
    assert 'FAILED_OTHER_NOTE' not in json.dumps(isolated.success_view(result))


def test_failure_notes_never_enter_organization_skill_generation_or_review(tmp_path, monkeypatch):
    row = {'task_id': 'task:a', 'reflection_format': isolated.VERSION,
        'applicability': 'Numerical document extraction',
        'successful_procedure': {'steps': ['Read the amount and unit'], 'completion': 'Answer submitted'},
        'other_reflection': {'observed_problems': ['FAILED_OTHER_SECRET'],
                             'unverified_suggestions': ['FAILED_SUGGESTION_SECRET']},
        'comparisons': [{'difference': 'Successful input context', 'lesson': 'Preserve operations'}]}
    model = SimpleNamespace(base_protocol='Read local documents', structured_skill_edits=True,
                            allow_no_op=False, max_evolution_attempts=5)
    monkeypatch.setattr(memory_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: range(len(text)//4)))
    calls = []
    async def ask(model, prompt, path, validate):
        assert 'FAILED_OTHER_SECRET' not in prompt and 'FAILED_SUGGESTION_SECRET' not in prompt
        calls.append(path.name)
        if path.name == 'memory_outline.json':
            value = {'sections': [{'name': 'Extraction', 'scope': 'Read values', 'record_ids': ['m0001'], 'gaps': ''}]}
        elif path.name == 'plan.json':
            value = {'actions': [{'action': 'add', 'rule_id': 'new1', 'reason': 'Use input record m0001'}],
                     'rationale': 'Preserve supported operation'}
        elif path.name == 'skill_new1.json':
            schema = model.response_format['json_schema']['schema']['properties']['edits']['items']
            assert 'evidence' not in schema['properties']
            value = {'edits': [{'rule_id': 'new1', 'skill': {'category': 'Document extraction',
                'title': 'Extract numerical values', 'applicability': 'Questions about document values',
                'steps': ['Read the relevant amount and verify its unit'], 'completion': 'Answer submitted',
                'recovery': 'No recovery established'}}]}
        else:
            assert path.name == 'review.json'
            assert 'comparison_index' not in prompt
            value = {'consistent': True, 'conflicts': []}
        validate(value); return value
    monkeypatch.setattr(memory_l1, 'ask', ask)
    current = {'skills': '', 'skill_entries': [], 'workflow': {}}
    result = asyncio.run(isolated.evolve('L1', model, [row], tmp_path/'update', current=current, experience_epoch=1))
    assert 'Extract numerical values' in result['skills']
    assert calls == ['memory_outline.json', 'plan.json', 'skill_new1.json', 'review.json']
    assert 'FAILED_OTHER_SECRET' in json.dumps(read(tmp_path/'update/experience_memory.json'))
    assert result['skill_entries'][0]['evidence'] == [{'task_id': 'm0001', 'comparison_index': 0}]


def test_isolated_materialization_rejects_model_forged_citation_fields():
    with pytest.raises(ValueError, match='do not write citations'):
        isolated.with_sources({'edits': [{'rule_id': 'new1', 'skill': {}, 'evidence': []}]}, [])


def test_all_failure_skips_success_call_and_keeps_both_missing_parts_explicit(tmp_path, monkeypatch):
    for row in attempts():
        row['passed'] = False
        write(tmp_path/f'phase/sample{row["sample"]:02d}.json', [row])
    async def context(model, rows, instruction, output):
        assert instruction == isolated.OTHER
        return 'Other operations'
    async def ask(model, prompt, path, validate):
        assert path.name == 'other.json'
        value = {'observed_problems': ['Only failure observed'], 'unverified_suggestions': []}
        validate(value); return value
    monkeypatch.setattr(isolated, 'context', context)
    monkeypatch.setattr(isolated, 'ask', ask)
    result = asyncio.run(isolated.reflect(SimpleNamespace(), tmp_path/'phase', ['task:a'], tmp_path/'out'))[0]
    assert result['successful_procedure'] is None
    assert result['other_reflection']['unverified_suggestions'] == []


def test_failure_aware_all_failure_reaches_organization_materialization_and_review(tmp_path, monkeypatch):
    row = {'task_id': 'task:a', 'reflection_format': isolated.VERSION,
        'applicability': 'No successful workflow observed', 'successful_procedure': None,
        'other_reflection': {'observed_problems': ['OBSERVED_UNKNOWN_TOOL: answer'],
                             'unverified_suggestions': ['HYPOTHESIS_ONLY']},
        'comparisons': [{'difference': 'Separated inputs', 'lesson': 'Observed failure'}]}
    model = SimpleNamespace(base_protocol='Only read/grep/glob tools; submit <answer> text',
        structured_skill_edits=True, allow_no_op=False, max_evolution_attempts=5,
        skill_uses_failure_lessons=True)
    monkeypatch.setattr(memory_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: range(len(text)//4)))
    stages = []
    async def ask(model, prompt, path, validate):
        stages.append(path.name)
        if path.name == 'memory_outline.json':
            assert 'OBSERVED_UNKNOWN_TOOL' in prompt
            value = {'sections': [{'name': 'Submission', 'scope': 'Tool protocol',
                'record_ids': ['m0001'], 'gaps': 'No successful workflow observed'}]}
        elif path.name == 'plan.json':
            assert 'including all-failure' in prompt
            value = {'actions': [{'action': 'add', 'rule_id': 'new1', 'reason': 'Correct observed error m0001'}],
                     'rationale': 'Avoid an unsupported tool'}
        elif path.name == 'skill_new1.json':
            assert 'OBSERVED_UNKNOWN_TOOL' in prompt and 'HYPOTHESIS_ONLY' in prompt
            assert 'unverified suggestion' in prompt and 'no successful procedure' in prompt
            value = {'edits': [{'rule_id': 'new1', 'skill': {'category': 'Submission protocol',
                'title': 'Submit the requested answer', 'applicability': 'Final answer submission',
                'steps': ['Submit final answer as text rather than calling an unknown answer tool'],
                'completion': 'Final answer text submitted', 'recovery': 'No verified repair observed'}}]}
        else:
            assert path.name == 'review.json' and 'OBSERVED_UNKNOWN_TOOL' in prompt
            assert 'Failure-supported precautions' in prompt
            value = {'consistent': True, 'conflicts': []}
        validate(value); return value
    monkeypatch.setattr(memory_l1, 'ask', ask)
    current = {'skills': '', 'skill_entries': [], 'workflow': {}}
    result = asyncio.run(isolated.evolve('L1', model, [row], tmp_path/'update', current=current, experience_epoch=1))
    assert stages == ['memory_outline.json', 'plan.json', 'skill_new1.json', 'review.json']
    assert 'unknown answer tool' in result['skills']
    assert read(tmp_path/'update/experience_memory.json')[0]['skill_uses_failure_lessons'] is True
    assert current['skills'] == '' and row['successful_procedure'] is None


def test_native_environment_commands_are_success_evidence_without_model_narration():
    def native(action, observation, **kwargs):
        return {'action': action, 'observation': observation, 'environment_action': True,
                'format_error': False, 'raw_model_output': 'UNSUPPORTED_MODEL_NARRATION', **kwargs}
    rows = [{'sample': 1, 'passed': True, 'initial_observation': 'Household task', 'steps': [
        native('go to desk 1', 'You arrive at desk 1.'),
        native('take book 1 from desk 1', 'You take book 1 from desk 1.'),
        native('put book 1', 'Nothing happens.'),
        native('inventory', 'You carry book 1.', format_error=True),
        native('look', '', environment_action=False),
    ]}]
    before = deepcopy(rows)
    positive, other, provenance = isolated.operation_views(rows)
    assert [s['action'] for s in positive[0]['steps']] == ['go to desk 1', 'take book 1 from desk 1']
    assert 'UNSUPPORTED_MODEL_NARRATION' not in json.dumps(positive)
    assert provenance[0]['included_original_steps'] == [1, 2]
    assert len(other[0]['steps']) == 3
    assert rows == before
    rows[0]['passed'] = False
    assert isolated.operation_views(rows)[0] == []


def test_plain_narration_is_not_promoted_to_a_native_action():
    rows = [{'sample': 1, 'passed': True, 'initial_observation': 'Household task',
             'steps': [{'action': 'I went to desk 1', 'observation': 'Claimed success'}]}]
    assert isolated.operation_views(rows)[0] == []
