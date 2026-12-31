"""Unit tests for L2 weighted dual-channel fusion case memory."""

from __future__ import annotations

from layerevo.l2.case_memory import (
    inject_current_cases,
    render_compact_cases,
    turn_query,
    weighted_hybrid_search,
)


def _sample_cases():
    cases = [
        {'case_id': 't1-1', 'task_id': 't1', 'passed': True, 'context': 'S1', 'search_text': 'heat apple microwave'},
        {'case_id': 't2-0', 'task_id': 't2', 'passed': False, 'context': 'F2', 'search_text': 'heat apple microwave'},
        {'case_id': 't3-0', 'task_id': 't3', 'passed': False, 'context': 'F3', 'search_text': 'heat apple microwave'},
        {'case_id': 't4-1', 'task_id': 't4', 'passed': True, 'context': 'S4', 'search_text': 'cool mug fridge'},
    ]
    embeddings = [
        [0.9, 0.1],
        [0.95, 0.05],
        [0.94, 0.06],
        [0.1, 0.9],
    ]
    return cases, embeddings


def test_weighted_hybrid_search_excludes_self_and_caps_failures():
    cases, embeddings = _sample_cases()
    found = weighted_hybrid_search(
        'heat apple in microwave',
        [1.0, 0.0],
        cases,
        embeddings,
        exclude_task='t1',
        top_k=2,
        alpha=0.6,
        min_fused=0.0,
        max_failed=1,
    )
    assert len(found) == 2
    assert all(row['task_id'] != 't1' for row in found)
    assert sum(not row['passed'] for row in found) <= 1


def test_weighted_hybrid_search_threshold_gating():
    cases, embeddings = _sample_cases()
    found = weighted_hybrid_search(
        'unrelated query xyz',
        [0.0, 1.0],
        cases,
        embeddings,
        exclude_task='t4',
        top_k=2,
        alpha=0.6,
        min_fused=0.40,
        max_failed=1,
    )
    assert found == []
    assert render_compact_cases(found) == ''


def test_turn_query_and_inject_current_cases():
    msgs = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': 'initial'},
        {'role': 'assistant', 'content': 'go to fridge 1'},
        {'role': 'user', 'content': 'You see a closed fridge.'},
    ]
    q = turn_query('heat apple', msgs)
    assert 'heat apple' in q
    assert 'go to fridge 1' in q
    assert 'closed fridge' in q

    injected = inject_current_cases(msgs, '\n[Case]')
    assert injected[-1]['content'].endswith('\n[Case]')
    assert not msgs[-1]['content'].endswith('\n[Case]')
