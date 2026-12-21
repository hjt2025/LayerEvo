"""Unit tests for LayerEvo v6 minimal L1 prompt and guard fixes."""

import pytest

from recipe.agent_benchmarks import isolated_l1, v5_l1, v6_l1


def test_v6_library_budget_and_policy():
    model = v6_l1.reflector('alfworld', 'http://127.0.0.1:9/v1')
    assert model.max_skill_characters == 8000
    assert model.max_single_skill_characters == 1200
    assert model.max_skill_steps == 10
    assert not hasattr(model, 'max_skill_actions')
    assert model.skill_uses_failure_lessons is False
    assert model.repair_outline_coverage is True
    assert model.l1_environment_contract['budget']['context_tokens'] == 49152
    assert 'Prefer modifying an' not in model.l1_method_instructions
    assert 'Learn a small, conditional procedure' not in model.l1_method_instructions
    assert 'Propose exactly one add, modify or delete' not in model.l1_method_instructions
    assert 'Multiple skills can be added' in model.l1_method_instructions
    assert 'Add a new skill when a recurring capability family' in model.l1_method_instructions
    assert 'Never delete an existing rule solely because it failed review' in model.l1_method_instructions
    assert 'Do not recommend deleting an existing skill solely to clear a review conflict' in model.skill_review_instructions
    assert 'A longer rule is not evidence of improvement' not in model.skill_review_instructions


def test_v6_reflection_prompts_are_domain_neutral():
    for text in (v6_l1.V6_SUCCESS, v6_l1.V6_SUCCESS_MERGE):
        low = text.lower()
        assert 'filenames' not in low
        assert 'sheet names' not in low
        assert 'years' not in low
    # Original isolated_l1 constants remain untouched when outside v6 scope.
    assert 'filenames' in isolated_l1.SUCCESS
    with v6_l1._scoped_v6_prompts():
        assert isolated_l1.SUCCESS == v6_l1.V6_SUCCESS
        assert isolated_l1.SUCCESS_MERGE == v6_l1.V6_SUCCESS_MERGE
    assert 'filenames' in isolated_l1.SUCCESS


def test_v6_delete_guard_requires_surviving_replacement():
    original = [{'id': 'r001'}, {'id': 'r002'}]
    with pytest.raises(ValueError, match='Cannot delete r002'):
        v6_l1.check_delete_guard(original, {'actions': [{'action': 'delete', 'rule_id': 'r002', 'reason': 'failed review check 4'}]})
    # Citing the rule being deleted itself does not count.
    with pytest.raises(ValueError, match='Cannot delete r002'):
        v6_l1.check_delete_guard(original, {'actions': [{'action': 'delete', 'rule_id': 'r002', 'reason': 'r002 is invalid'}]})
    # Citing surviving r001 passes.
    v6_l1.check_delete_guard(original, {'actions': [{'action': 'delete', 'rule_id': 'r002', 'reason': 'subsumed by r001'}]})
    # Single-entry library defers to v5's keep-last-skill guard.
    v6_l1.check_delete_guard([{'id': 'r001'}], {'actions': [{'action': 'delete', 'rule_id': 'r001', 'reason': 'n/a'}]})


def test_v5_remains_unchanged():
    model = v5_l1.reflector('alfworld', 'http://127.0.0.1:9/v1')
    assert model.max_skill_characters == 6000
    assert 'Prefer modifying an' in model.l1_method_instructions
    assert model.l1_environment_contract['budget']['context_tokens'] == 32768
