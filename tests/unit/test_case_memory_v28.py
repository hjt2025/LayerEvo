import asyncio
from copy import deepcopy

import pytest

from layerevo.evolution.case_memory import contrastive_search, render_compact_cases
from recipe.agent_benchmarks import case_retrieval as retrieval
from recipe.agent_benchmarks.run_suite import read, write


def test_contrastive_search_prefers_one_success_and_at_most_one_failure():
    cases = [
        {'case_id': 'f1-0', 'task_id': 'f1', 'passed': False, 'search_text': 'budget receipts exact', 'context': 'fail 1'},
        {'case_id': 'f2-0', 'task_id': 'f2', 'passed': False, 'search_text': 'budget receipts table', 'context': 'fail 2'},
        {'case_id': 'p1-1', 'task_id': 'p1', 'passed': True, 'search_text': 'budget fiscal summary', 'context': 'pass 1'},
        {'case_id': 'self-1', 'task_id': 'self', 'passed': True, 'search_text': 'budget receipts exact', 'context': 'self'},
    ]
    vectors = [[0.99, 0.1], [0.95, 0.3], [0.75, 0.66], [1.0, 0.0]]
    found = contrastive_search('budget receipts', [1.0, 0.0], cases, vectors, exclude_task='self', min_semantic=0.48)
    assert [row['task_id'] for row in found] == ['p1', 'f1']
    assert [row['passed'] for row in found] == [True, False]


def test_contrastive_search_caps_failures_and_respects_semantic_gate():
    cases = [
        {'case_id': 'f1-0', 'task_id': 'f1', 'passed': False, 'search_text': 'alpha', 'context': 'fail 1'},
        {'case_id': 'f2-0', 'task_id': 'f2', 'passed': False, 'search_text': 'alpha', 'context': 'fail 2'},
    ]
    vectors = [[0.9, 0.43], [0.8, 0.6]]
    found = contrastive_search('alpha', [1.0, 0.0], cases, vectors, min_semantic=0.48, max_failed=1)
    assert len(found) == 1
    assert found[0]['task_id'] == 'f1'

    # Below semantic gate -> empty injection (no noisy cases).
    low = contrastive_search('alpha', [0.0, 1.0], cases, [[1.0, 0.0], [1.0, 0.0]], min_semantic=0.48)
    assert low == []
    assert render_compact_cases(low) == ''


def test_contrastive_search_allows_two_successes_when_no_failure_matches():
    cases = [
        {'case_id': 'p1-1', 'task_id': 'p1', 'passed': True, 'search_text': 'sum column', 'context': 'p1'},
        {'case_id': 'p2-1', 'task_id': 'p2', 'passed': True, 'search_text': 'sum row', 'context': 'p2'},
        {'case_id': 'f1-0', 'task_id': 'f1', 'passed': False, 'search_text': 'unrelated', 'context': 'f1'},
    ]
    vectors = [[0.95, 0.31], [0.9, 0.43], [0.1, 0.99]]
    found = contrastive_search('sum column', [1.0, 0.0], cases, vectors, min_semantic=0.48)
    assert [row['task_id'] for row in found] == ['p1', 'p2']
    assert all(row['passed'] for row in found)


def test_build_compact_cases_distills_success_and_strips_raw_failed_actions(tmp_path):
    phase = tmp_path / 'train'
    rows = [
        {'task_id': 'a', 'sample': 1, 'passed': True, 'initial_observation': 'Compute total revenue',
         'steps': [{'action': 'step1_action', 'observation': 'step1_obs'},
                   {'action': 'save_workbook(out.xlsx)', 'observation': 'saved ok'}]},
        {'task_id': 'b', 'sample': 1, 'passed': False, 'initial_observation': 'Extract tax ratio',
         'steps': [{'action': 'BAD_BROKEN_COMMAND_DO_NOT_COPY', 'observation': 'SyntaxError'}]},
        {'task_id': 'c', 'sample': 1, 'passed': False, 'initial_observation': 'Empty lessons task',
         'steps': [{'action': 'noop', 'observation': 'err'}]},
    ]
    write(phase / 'sample01.json', rows)
    records = [
        {'source_task_id': 'a', 'source_phase': str(phase), 'applicability': 'revenue sum',
         'successful_procedure': {'steps': ['inspect sheet', 'write SUM formula'], 'completion': 'saved'},
         'other_reflection': {'observed_problems': []}},
        {'source_task_id': 'b', 'source_phase': str(phase), 'applicability': 'tax ratio',
         'successful_procedure': None,
         'other_reflection': {'observed_problems': ['Forgot to check unit scale (millions vs billions)']}},
        {'source_task_id': 'c', 'source_phase': str(phase), 'applicability': 'empty',
         'successful_procedure': None,
         'other_reflection': {'observed_problems': []}},
    ]
    original = deepcopy(records)
    cases = retrieval.build_compact_cases(records, ['a', 'b', 'c'])
    assert records == original
    by_id = {c['case_id']: c for c in cases}
    assert 'a-1' in by_id and 'b-0' in by_id and 'c-0' not in by_id
    assert '[Verified Success Card | a]' in by_id['a-1']['context']
    assert 'write SUM formula' in by_id['a-1']['context']
    assert 'save_workbook(out.xlsx)' in by_id['a-1']['context']
    assert '[Failure Pitfall Card | b | do not imitate]' in by_id['b-0']['context']
    assert 'unit scale' in by_id['b-0']['context']
    assert 'BAD_BROKEN_COMMAND_DO_NOT_COPY' not in by_id['b-0']['context']


def test_prepare_lookup_compact_contrastive_pins_and_resumes(tmp_path, monkeypatch):
    phase = tmp_path / 'train'
    rows = [
        {'task_id': t, 'sample': 1, 'passed': t != 'b', 'initial_observation': 'Task ' + t,
         'steps': [{'action': 'act ' + t, 'observation': 'obs ' + t}]}
        for t in ['a', 'b', 'c']
    ]
    write(phase / 'sample01.json', rows)
    records = [
        {'source_task_id': t, 'source_phase': str(phase), 'applicability': 'family',
         'successful_procedure': {'steps': ['do ' + t], 'completion': 'done'} if t != 'b' else None,
         'other_reflection': {'observed_problems': ['pitfall ' + t] if t == 'b' else []}}
        for t in ['a', 'b', 'c']
    ]
    seed = tmp_path / 'seed.json'
    write(seed, records)
    monkeypatch.setattr(retrieval, 'embed', lambda texts: [[1.0, 0.2] for _ in texts])

    async def run():
        return await retrieval.prepare_lookup(
            tmp_path / 'phase', ['a', 'test'], {}, seed, ['a', 'b', 'c'],
            lambda task: 'Task ' + task, tmp_path / 'cache', compact_contrastive=True, min_semantic=0.48)

    state = asyncio.run(run())
    payload = read(tmp_path / 'phase/case_memory_context.json')
    assert payload['selection_mode'] == 'contrastive-compact-v28'
    assert payload['max_failed'] == 1
    assert [r['passed'] for r in payload['audit']['test']] == [True, False]
    assert 'compact reference cards' in retrieval.for_task(state, 'test')
    # Resume does not re-embed.
    monkeypatch.setattr(retrieval, 'embed', lambda texts: (_ for _ in ()).throw(AssertionError('should not re-embed')))
    assert asyncio.run(run()) == state
