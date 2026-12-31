"""Unit tests for L1 contract validation, anti-deletion guards, and parallel skill merge."""

from __future__ import annotations

import pytest

from layerevo.l1.contract import (
    check_delete_guard,
    contract_for,
    validate_contract_strict,
    validate_skill_entry,
)
from layerevo.l1.skill_evolution import merge_section_entries


def test_contract_rejects_hallucinated_functions_on_non_tool_benchmark():
    contract = contract_for('alfworld')
    bad_skill = {
        'category': 'exploration',
        'title': 'Check objects',
        'applicability': 'When searching rooms',
        'steps': ['Call verify_temperature(object) before taking it'],
        'completion': 'Goal satisfied',
        'recovery': 'Inspect another receptacle',
    }
    with pytest.raises(ValueError, match='Hallucinated non-contract function calls'):
        validate_skill_entry(bad_skill, contract, benchmark='alfworld')


def test_contract_rejects_leaked_task_identifiers():
    contract = contract_for('officeqa')
    bad_skill = {
        'category': 'lookup',
        'title': 'Read bulletin',
        'applicability': 'Financial tables',
        'steps': ['Inspect treasury_bulletin_1945_02.txt for UID0123'],
        'completion': 'Return value in <answer>...</answer>',
        'recovery': 'Grep for alternate heading',
    }
    with pytest.raises(ValueError, match='Task-specific identifier leaked'):
        validate_contract_strict(bad_skill, contract, is_success=True, benchmark='officeqa')


def test_contract_accepts_valid_skill():
    contract = contract_for('alfworld')
    good_skill = {
        'category': 'exploration',
        'title': 'Systematic receptacle search',
        'applicability': 'When locating a target object',
        'steps': ['Visit unchecked receptacles one by one', 'Open closed receptacles before inspecting'],
        'completion': 'Target object is held in inventory',
        'recovery': 'Move to the next unvisited receptacle if empty',
    }
    validate_skill_entry(good_skill, contract, benchmark='alfworld')


def test_anti_deletion_guard_requires_surviving_replacement():
    original = [{'id': 'r001'}, {'id': 'r002'}]
    bad_plan = {'actions': [{'action': 'delete', 'rule_id': 'r001', 'reason': 'Failed review'}]}
    with pytest.raises(ValueError, match='surviving replacement'):
        check_delete_guard(original, bad_plan)

    good_plan = {'actions': [{'action': 'delete', 'rule_id': 'r001', 'reason': 'Fully covered by r002'}]}
    check_delete_guard(original, good_plan)


def test_merge_section_entries_preserves_existing_and_enforces_budget():
    existing = [
        {
            'id': 'r001',
            'skill': {
                'category': 'search',
                'title': 'Check receptacles',
                'applicability': 'Searching',
                'steps': ['Open drawers'],
                'completion': 'Found target',
                'recovery': 'Check next',
            },
            'evidence': [{'task_id': 'm0001', 'comparison_index': 0}],
        }
    ]
    new_entries = [
        {
            'id': 'sec01',
            'skill': {
                'category': 'search',
                'title': 'Check receptacles',
                'applicability': 'Searching rooms',
                'steps': ['Open closed drawers', 'Inspect surfaces'],
                'completion': 'Found target object',
                'recovery': 'Try next receptacle',
            },
            'evidence': [{'task_id': 'm0002', 'comparison_index': 0}],
        },
        {
            'id': 'sec02',
            'skill': {
                'category': 'heat',
                'title': 'Heat object',
                'applicability': 'Warming tasks',
                'steps': ['Go to microwave', 'Heat item with microwave'],
                'completion': 'Item is hot',
                'recovery': 'Ensure item is held first',
            },
            'evidence': [{'task_id': 'm0003', 'comparison_index': 0}],
        },
    ]
    merged = merge_section_entries(existing, new_entries, max_characters=8000)
    assert [e['id'] for e in merged] == ['r001', 'r002']
    assert merged[0]['skill']['applicability'] == 'Searching rooms'
