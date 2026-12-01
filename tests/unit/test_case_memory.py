import asyncio
from copy import deepcopy

import pytest

from layerevo.evolution.case_memory import bm25, hybrid_search, render_cases
from recipe.agent_benchmarks import case_retrieval as retrieval
from recipe.agent_benchmarks.run_suite import read, write


def test_hybrid_combines_semantic_and_keyword_evidence_and_excludes_self():
    cases = [{'case_id': t, 'task_id': t, 'search_text': text, 'context': text}
             for t, text in [('a', 'financial document'), ('b', 'budget receipts'),
                             ('c', 'unrelated cooking'), ('self', 'budget receipts')]]
    vectors = [[1, 0], [0.8, 0.6], [0.2, 0.98], [1, 0]]
    result = hybrid_search('budget receipts', [1, 0], cases, vectors, exclude_task='self')
    assert [row['task_id'] for row in result] == ['b', 'a']
    assert result[0]['bm25_score'] > 0
    assert result[1]['semantic_score'] == 1
    assert bm25('receipts', ['receipts', 'other'])[0] > 0
    assert 'failed case is not a verified solution' in render_cases(result)


def test_duplicate_attempts_cannot_fill_both_slots_and_invalid_vectors_fail():
    cases = [{'case_id': t, 'task_id': task, 'search_text': 'task', 'context': 'case'}
             for t, task in [('a1', 'a'), ('a2', 'a'), ('b', 'b')]]
    assert [r['task_id'] for r in hybrid_search('task', [1], cases, [[1], [1], [1]])] == ['a', 'b']
    with pytest.raises(ValueError, match='dimensions'):
        hybrid_search('task', [1], cases, [[1, 2], [1], [1]])


def test_retrieved_examples_do_not_become_current_task_reflection_evidence():
    from recipe.agent_benchmarks.isolated_l1 import operation_views
    rows = [{'sample': 1, 'passed': True,
        'initial_observation': 'Actual task\n\n## Retrieved training cases\nUnrelated case answer is 999',
        'steps': [{'action': '```python\nprint(42)\n```', 'observation': '42'}]}]
    before = deepcopy(rows)
    success, other, sources = operation_views(rows)
    assert success[0]['initial_observation'] == 'Actual task'
    assert success[0]['steps'][0]['observation'] == '42'
    assert rows == before


def fixture_bank(tmp_path):
    phase = tmp_path/'train'
    rows = [{'task_id': t, 'sample': 1, 'passed': i != 1,
        'initial_observation': 'Original task '+t,
        'steps': [{'action': 'actual operation '+t, 'observation': 'actual feedback '+t}]
        } for i, t in enumerate(['a', 'b', 'c'])]
    write(phase/'sample01.json', rows)
    records = [{'source_task_id': row['task_id'], 'source_phase': str(phase),
                'applicability': 'task family', 'successful_procedure': None,
                'other_reflection': {'observed_problems': ['failure lesson']}} for row in rows]
    return rows, records


def test_cases_use_raw_environment_outcomes_and_enforce_train_only(tmp_path):
    rows, records = fixture_bank(tmp_path)
    original = deepcopy(records)
    cases = retrieval.build_cases(records, ['a', 'b', 'c'])
    assert len(cases) == 3
    assert 'actual operation a' in cases[0]['context']
    assert 'actual feedback a' in cases[0]['context']
    assert cases[0]['passed'] is True and cases[1]['passed'] is False
    assert 'failed attempt; not a verified repair' in cases[1]['context']
    assert records == original
    with pytest.raises(ValueError, match='training identities only'):
        retrieval.build_cases(records, ['a', 'b'])
    records[0]['source_phase'] = str(tmp_path/'test')
    with pytest.raises(ValueError, match='training phase'):
        retrieval.build_cases(records, ['a', 'b', 'c'])


def test_lookup_precomputation_pins_two_distinct_cases_and_actor_context(tmp_path, monkeypatch):
    rows, records = fixture_bank(tmp_path)
    seed = tmp_path/'seed.json'; write(seed, records)
    calls = []
    def embed(texts):
        calls.extend(texts)
        return [[1.0, 0.5] for text in texts]
    monkeypatch.setattr(retrieval, 'embed', embed)
    async def run():
        return await retrieval.prepare_lookup(tmp_path/'phase', ['a', 'test'], {}, seed,
            ['a', 'b', 'c'], lambda task: 'public task '+task, tmp_path/'cache')
    state = asyncio.run(run())
    payload = read(tmp_path/'phase/case_memory_context.json')
    assert len(payload['audit']['a']) == 2
    assert all(r['task_id'] != 'a' for r in payload['audit']['a'])
    assert all(r['task_id'] != 'test' for r in payload['audit']['test'])
    assert '## Retrieved training cases' in retrieval.for_task(state, 'test')
    assert any(text.startswith('Instruct: ') for text in calls)
    def forbidden_embed(texts):
        raise AssertionError('Resume must reuse pinned contexts without recomputing floating-point ranks')
    monkeypatch.setattr(retrieval, 'embed', forbidden_embed)
    assert asyncio.run(run()) == state
    with pytest.raises(ValueError, match='queries during phase resume'):
        asyncio.run(retrieval.prepare_lookup(tmp_path/'phase', ['a', 'test'], {}, seed,
            ['a', 'b', 'c'], lambda task: 'changed query', tmp_path/'cache'))


def test_rejected_candidate_rolls_back_actor_case_bank_but_keeps_learning_memory(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from recipe.spreadsheet_evolution import v17 as runner
    baseline = tmp_path/'baseline.json'; root = tmp_path/'run'
    write(baseline, {'state': 'complete', 'errors': 0, 'total': 1, 'passed': 1})
    write(root/'splits.json', {'train': ['train'], 'val': [], 'test': ['heldout']})
    async def ensure(*args): pass
    monkeypatch.setattr(runner.DualBackend, 'ensure', ensure)
    monkeypatch.setattr(runner.compact_l1, 'reflector', lambda **kw: SimpleNamespace())
    async def phase(folder, ids, state, samples, label):
        if samples == 8:
            assert state.get('case_memory_bank_path') is None
            state.setdefault('case_memory_bank_path', None)
        else:
            state['case_memory_bank_path'] = state['skill_memory_path']
        return {'state': 'complete', 'errors': 0, 'total': len(ids)*samples, 'passed': 0}
    async def reflect(*args): return [{'task_id': 'train'}]
    async def evolve(layer, model, insights, folder, current, experience_epoch):
        return {**current, 'skills': 'new skill', 'skill_memory_path': 'new learning bank'}
    asyncio.run(runner.run(root, baseline, phase_runner=phase, reflection_runner=reflect,
        split_validator=lambda splits: None, baseline_reference=baseline, evolution_runner=evolve,
        retained_policy_keys=('case_memory_bank_path',)))
    summary = read(root/'summary.json')
    assert all(not row['accepted'] for row in summary['epochs'])
    assert summary['selected_state']['case_memory_bank_path'] is None
    assert summary['selected_state']['skill_memory_path'] == 'new learning bank'
