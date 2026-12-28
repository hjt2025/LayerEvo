"""Unit tests for LayerEvo v6.1 parallel per-section L1 skill evolution."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

from recipe.agent_benchmarks import v5, v5_backend, v5_l2_ablation, v6_1_l1


def _skill(title, steps=None):
    return {
        'category': 'capability family',
        'title': title,
        'applicability': 'when needed',
        'steps': steps or ['step one', 'step two'],
        'completion': 'goal observed',
        'recovery': 'no recovery established',
    }


def test_v6_1_merge_preserves_existing_and_enforces_budget():
    existing = [{'id': 'r001', 'skill': _skill('Heat object in microwave'), 'evidence': [{'task_id': 'm0001', 'comparison_index': 0}]}]
    new_entries = [
        {'id': 'sec01', 'skill': _skill('heat object in microwave', ['a', 'b', 'c']), 'evidence': [{'task_id': 'm0002', 'comparison_index': 0}]},
        {'id': 'sec02', 'skill': _skill('Clean object in sink'), 'evidence': [{'task_id': 'm0003', 'comparison_index': 0}]},
    ]
    merged = v6_1_l1._merge_section_entries(existing, new_entries, max_characters=8000)
    assert [e['id'] for e in merged] == ['r001', 'r002']
    assert len(merged[0]['skill']['steps']) == 3
    assert merged[1]['skill']['title'] == 'Clean object in sink'


def test_v6_1_merge_drops_lowest_evidence_new_entry_when_over_budget():
    existing = [{'id': 'r001', 'skill': _skill('Core skill'), 'evidence': [{'task_id': 'm0001', 'comparison_index': 0}]}]
    new_entries = [
        {'id': 'sec01', 'skill': _skill('High evidence', ['x' * 120]), 'evidence': [{'task_id': 'm0002', 'comparison_index': 0}, {'task_id': 'm0003', 'comparison_index': 0}]},
        {'id': 'sec02', 'skill': _skill('Low evidence', ['y' * 120]), 'evidence': [{'task_id': 'm0004', 'comparison_index': 0}]},
    ]
    cap = len(v6_1_l1._render_library([existing[0], new_entries[0]])) + 10
    merged = v6_1_l1._merge_section_entries(existing, new_entries, max_characters=cap)
    titles = [e['skill']['title'] for e in merged]
    assert 'Core skill' in titles
    assert 'High evidence' in titles
    assert 'Low evidence' not in titles


def test_v6_1_spec_and_ablation_wiring(monkeypatch):
    monkeypatch.setenv('LAYEREVO_L1_IMPLEMENTATION', 'v6.1')
    spec = v5.specification('alfworld')
    assert spec['l1']['implementation'] == 'v6.1'
    assert spec['l1']['max_skill_characters'] == 8000
    assert v5_backend.l1_implementation(spec) is v6_1_l1
    assert v5_l2_ablation.ablation_test_samples(spec) == 8


def test_v6_1_update_l1_materializes_sections_in_parallel(tmp_path):
    model = v6_1_l1.reflector('alfworld', 'http://127.0.0.1:9/v1', reflection_concurrency=4)
    insights = [
        {
            'task_id': 't1',
            'reflection_format': 'isolated-success-v1',
            'evidence_policy': 'isolated-success-v1',
            'applicability': 'heat an object',
            'successful_procedure': {'steps': ['go to microwave', 'open microwave'], 'completion': 'heated'},
            'other_reflection': {'observed_problems': [], 'unverified_suggestions': []},
            'comparisons': [{'difference': 'd', 'lesson': 'l'}],
        },
        {
            'task_id': 't2',
            'reflection_format': 'isolated-success-v1',
            'evidence_policy': 'isolated-success-v1',
            'applicability': 'clean an object',
            'successful_procedure': {'steps': ['go to sinkbasin', 'clean object'], 'completion': 'cleaned'},
            'other_reflection': {'observed_problems': [], 'unverified_suggestions': []},
            'comparisons': [{'difference': 'd', 'lesson': 'l'}],
        },
    ]
    fake_outline = {
        'sections': [
            {'name': 'heating', 'scope': 'microwave', 'record_ids': ['m0001'], 'gaps': ''},
            {'name': 'cleaning', 'scope': 'sink', 'record_ids': ['m0002'], 'gaps': ''},
        ]
    }

    async def fake_materialize(idx, section, by_id, model, folder, sem):
        return {
            'status': 'ok',
            'section': section['name'],
            'entry': {
                'id': f'sec{idx:02d}',
                'skill': _skill(f'Skill for {section["name"]}'),
                'evidence': [{'task_id': section['record_ids'][0], 'comparison_index': 0}],
            },
        }

    events = []
    with patch('recipe.alfworld.memory_l1.organize_memory', new=AsyncMock(return_value=fake_outline)), \
         patch.object(v6_1_l1, '_materialize_section', side_effect=fake_materialize):
        result = asyncio.run(v6_1_l1.update_l1(
            tmp_path, 1, ['t1', 't2'], {'skills': '', 'skill_entries': []}, model,
            lambda **kw: events.append(kw), precomputed_insights=insights,
        ))

    assert len(result['skill_entries']) == 2
    assert [e['id'] for e in result['skill_entries']] == ['r001', 'r002']
    assert Path(result['skill_memory_path']).is_file()
    assert (tmp_path / 'epoch01/parallel_update/parallel_summary.json').is_file()
    assert (tmp_path / 'epoch01/task002/experience_memory.json').is_file()
    assert any(ev['stage'] == 'parallel_skill_materialize' for ev in events)
