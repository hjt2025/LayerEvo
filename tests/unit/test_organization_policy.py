import pytest

from layerevo.evolution.organization import (
    OrganizationState, apply_organization, validate_organization, MAX_MANAGEMENT_CALLS,
)


def plan(*pairs):
    return {'roadmap': [{'direction': direction, 'goal': 'Improve state management',
                        'evidence': 'Training episodes lose observed facts'} for _, direction in pairs],
            'actions': [{'action': kind, 'direction': direction, 'reason': 'Train evidence'}
                        for kind, direction in pairs], 'rationale': 'Independent executable changes'}


def test_multiple_directions_compose_without_overwriting_unedited_state():
    original = {'context': {'history_turns': 8}, 'planning': {'replan_every': 10}}
    updated = apply_organization(original, plan(('add', 'memory'), ('modify', 'context')),
        {'edits': {'memory': {'update_every': 8, 'max_chars': 1024}, 'context': {'history_turns': 16}}})
    assert original['context']['history_turns'] == 8
    assert updated['planning'] == original['planning']
    assert updated['memory']['update_every'] == 8
    removed = apply_organization(updated, plan(('delete', 'planning')), {'edits': {}})
    assert 'planning' not in removed and 'memory' in removed
    assert apply_organization(removed, plan(('no_op', 'memory')), {'edits': {}}) == removed


@pytest.mark.parametrize('policy', [
    {'hidden_state': {}}, {'memory': {'update_every': True, 'max_chars': 1024}},
    {'planning': {'replan_every': 10, 'instruction': 'memorized solution'}},
    {'context': {'history_turns': 2}},
])
def test_policy_rejects_unexecutable_or_semantic_strategy_edits(policy):
    with pytest.raises(ValueError): validate_organization(policy)


def test_calls_are_scheduled_from_real_feedback_and_share_a_hard_budget():
    state = OrganizationState({'planning': {'replan_every': 5},
        'memory': {'update_every': 4, 'max_chars': 512},
        'review': {'repeat_threshold': 3, 'no_effect_threshold': 2}})
    assert state.requests(0) == ['planning']
    state.record('planning', 'Observed plan', 0)
    state.feedback('look', 'Nothing happens.')
    state.feedback('look', 'Nothing happens.')
    assert state.requests(2) == ['review']
    state.record('review', 'Use different evidence', 2)
    assert state.requests(2) == []
    assert state.requests(4) == ['memory']
    state.record('memory', 'x' * 1000, 4)
    assert len(state.notes['memory']) == 512
    while state.calls < MAX_MANAGEMENT_CALLS:
        state.record('planning', 'Refreshed plan', 5)
    assert state.requests(20) == []
