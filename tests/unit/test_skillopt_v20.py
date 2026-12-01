import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from layerevo.evolution import success_evidence
from recipe.agent_benchmarks import reflection_evidence_v20 as evidence
from recipe.agent_benchmarks import skillopt_followups as queue
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
from recipe.agent_benchmarks.run_suite import read, write
from recipe.alfworld import memory_l1


def analysis(success=True):
    return {'task_id': 'task:a', 'applicability': 'retrieve numerical data',
        'successful_procedure': {'steps': ['Read the table and verify units', 'Calculate from observed values'],
            'completion': 'Correct final answer', 'evidence': {'sample': 1, 'steps': [1, 2]}} if success else None,
        'failure_lessons': [
            {'trigger': 'Search returned no matches', 'correction': 'Declare the data absent',
             'evidence': {'failure_sample': 2, 'failure_steps': [1], 'success_sample': None, 'success_steps': []}},
            *([{'trigger': 'Wrong unit', 'correction': 'Read the unit heading before calculating',
             'evidence': {'failure_sample': 3, 'failure_steps': [1], 'success_sample': 1, 'success_steps': [1]}}]
              if success else [])]}


def test_unverified_corrections_remain_in_memory_but_are_withheld_from_generator():
    source = analysis(); before = deepcopy(source)
    record = success_evidence.prepare(source)
    assert source == before
    assert record['withheld_failure_lessons'][0]['correction'] == 'Declare the data absent'
    view = success_evidence.view(record)
    assert 'Declare the data absent' not in json.dumps(view)
    assert view['successful_procedure'] == source['successful_procedure']
    assert len(view['failure_lessons']) == 1
    assert record['comparisons'][0]['failure_sample'] is None
    assert record['comparisons'][0]['success_sample'] == 1


def test_formal_skills_require_explicit_successful_procedure_citation():
    records = [success_evidence.prepare(analysis()), success_evidence.prepare(analysis(False))]
    records[0]['task_id'] = 'm0001'; records[1]['task_id'] = 'm0002'
    for refs, message in [([{'task_id': 'm0002', 'comparison_index': 0}], 'All-failure'),
                          ([{'task_id': 'm0001', 'comparison_index': 1}], 'successful procedure')]:
        with pytest.raises(ValueError, match=message):
            success_evidence.validate_references([{'evidence': refs}], records)
    success_evidence.validate_references([{'evidence': [{'task_id': 'm0001', 'comparison_index': 0}]}], records)


def test_all_failure_update_retains_memory_without_asking_for_skill(tmp_path, monkeypatch):
    async def forbidden(*args): raise AssertionError('All-failure task must not organize or generate formal skills')
    monkeypatch.setattr(memory_l1, 'organize_memory', forbidden)
    current = {'skills': 'previous skill', 'skill_entries': [], 'workflow': {}}
    row = success_evidence.prepare(analysis(False))
    model = SimpleNamespace(require_success_evidence=True)
    result = asyncio.run(memory_l1.evolve('L1', model, [row], tmp_path, current=current, experience_epoch=1))
    assert result['skills'] == 'previous skill'
    memory = read(tmp_path/'experience_memory.json')
    assert memory[0]['successful_procedure'] is None
    assert memory[0]['failure_lessons'] == row['failure_lessons']
    assert read(tmp_path/'skill_update.json')['reason'] == 'no_observed_success'


def test_success_update_excludes_failed_only_records_and_corrections_throughout_generation(tmp_path, monkeypatch):
    previous = success_evidence.prepare(analysis(False))
    previous.update(task_id='m0001', source_task_id='task:failed', epoch=1)
    bank = tmp_path/'previous.json'; write(bank, [previous])
    incoming = success_evidence.prepare(analysis()); incoming['task_id'] = 'task:success'
    model = SimpleNamespace(require_success_evidence=True, structured_skill_edits=True,
                            allow_no_op=False, max_evolution_attempts=5, base_protocol='Read local documents')
    monkeypatch.setattr(memory_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: range(len(text)//4)))
    calls = []
    async def ask(model, prompt, path, validate):
        assert 'Declare the data absent' not in prompt
        calls.append(path.name)
        if path.name == 'memory_outline.json':
            value = {'sections': [{'name': 'Document research', 'scope': 'Read then calculate',
                                  'record_ids': ['m0002'], 'gaps': ''}]}
        elif path.name == 'plan.json':
            value = {'actions': [{'action': 'add', 'rule_id': 'new1', 'reason': 'Preserve the successful procedure in m0002'}],
                     'rationale': 'Observed workflow'}
        elif path.name == 'skill_new1.json':
            assert 'comparison_index 0 ALWAYS refers to successful_procedure' in prompt
            value = {'edits': [{'rule_id': 'new1', 'skill': {'category': 'Document research',
                'title': 'Read then calculate', 'applicability': 'Numerical questions about local documents',
                'steps': ['Read the target table and verify units', 'Calculate using observed values'],
                'completion': 'Answer verified against the retrieved numbers',
                'recovery': 'Check the unit heading before calculation'},
                'evidence': [{'task_id': 'm0002', 'comparison_index': 0}]}]}
        else:
            assert path.name == 'review.json'
            value = {'consistent': True, 'conflicts': []}
        validate(value)
        return value
    monkeypatch.setattr(memory_l1, 'ask', ask)
    current = {'skills': '', 'skill_entries': [], 'workflow': {}, 'skill_memory_path': str(bank)}
    result = asyncio.run(memory_l1.evolve('L1', model, [incoming], tmp_path/'update', current=current, experience_epoch=1))
    assert result['skill_entries'][0]['evidence'] == [{'task_id': 'm0002', 'comparison_index': 0}]
    assert len(read(tmp_path/'update/experience_memory.json')) == 2
    assert calls == ['memory_outline.json', 'plan.json', 'skill_new1.json', 'review.json']


def test_oversized_plain_summary_recompresses_complete_response_and_resumes(tmp_path):
    oversized = 'opening '*45 + 'MIDDLE_FACT: 1988=47802; 1990=83318.' + ' ending'*45
    concise = 'Observed 1988=47802 and 1990=83318; the read succeeded.'
    prompts = []
    def call(prompt):
        prompts.append(prompt)
        return (oversized if len(prompts) == 1 else concise), SimpleNamespace(usage=None)
    model = SimpleNamespace(max_evolution_attempts=5, _ask_text_once=call)
    path = tmp_path/'summary.json'
    result = asyncio.run(evidence.compress(model, 'public', 'source', path, 120, lambda s: len(s)//4))
    assert result == concise
    assert oversized in prompts[1]
    assert 'MIDDLE_FACT' in prompts[1]
    assert 'omitted' not in result
    assert read(tmp_path/'summary_attempt_budget.json')['attempts'] == 2
    asyncio.run(evidence.compress(model, 'public', 'source', path, 120, lambda s: len(s)//4))
    assert len(prompts) == 2


def test_uncompressible_summary_never_falls_back_to_head_tail_excerpt(tmp_path):
    prompts = []
    def call(prompt):
        prompts.append(prompt)
        return 'Uncompressible content '*200, SimpleNamespace(usage=None)
    model = SimpleNamespace(max_evolution_attempts=5, _ask_text_once=call)
    with pytest.raises(ModelAttemptsExhausted):
        asyncio.run(evidence.compress(model, 'public', 'source', tmp_path/'summary.json', 120, lambda s: len(s)//4))
    assert len(prompts) == 5
    assert not (tmp_path/'summary.json').exists()


def test_24_step_summary_preserves_indices_errors_and_raw_data(tmp_path):
    def call(prompt):
        return 'Read table; observed years 1987–1990 and their numerical values.', SimpleNamespace(usage=None)
    model = SimpleNamespace(max_evolution_attempts=5, _ask_text_once=call)
    row = {'sample': 1, 'passed': True, 'steps': [
        {'action': 'read workbook', 'observation': 'data\n'*2000 + 'ValueError: invalid format'} for _ in range(24)]}
    before = deepcopy(row)
    result = asyncio.run(evidence.summarize_row(model, 'public task', row, tmp_path, lambda s: len(s)//4))
    assert row == before
    assert [s['step'] for s in result['steps']] == list(range(1, 25))
    assert all('ValueError' in s['observation'] for s in result['steps'])
    assert all('1987–1990' in s['action'] for s in result['steps'])
    assert len(evidence.base.dump({'steps': result['steps']})) <= 5000


def test_v20_priority_waits_after_all_l1_and_before_any_rl(tmp_path, monkeypatch):
    events = []
    write(tmp_path/'priority_after_l1.json', {'summary': str(tmp_path/'v20/summary.json')})
    async def l1(name): events.append('l1:'+name)
    async def wait(root, after):
        assert read(root/'l1_complete.json')['state'] == 'complete'
        assert len(events) == 2
        events.append('v2.0')
    async def rl(name):
        assert 'v2.0' in events
        events.append('rl:'+name)
    monkeypatch.setattr(queue, 'continue_l1', l1)
    monkeypatch.setattr(queue, 'wait_for', wait)
    monkeypatch.setattr(queue, 'rl', rl)
    asyncio.run(queue.run(tmp_path))
    assert events == ['l1:spreadsheetbench', 'l1:officeqa', 'v2.0', 'rl:spreadsheetbench', 'rl:officeqa']


def test_v20_cli_supports_explicit_priority_release_without_faking_l1_completion(tmp_path, monkeypatch):
    from recipe.agent_benchmarks import skillopt_v20 as runner
    calls = []
    async def run(root, sources=None, after=None):
        calls.append((root, after))
    monkeypatch.setattr(runner, 'run', run)
    marker = tmp_path/'user_priority.json'
    monkeypatch.setattr('sys.argv', ['v20', '--output', str(tmp_path/'run'), '--after', str(marker)])
    runner.main()
    assert calls == [((tmp_path/'run').resolve(), marker.resolve())]
    assert not (tmp_path/'l1_complete.json').exists()
