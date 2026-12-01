import pytest

from recipe.alfworld.structured_l1 import validate_contrasts, apply_entries, render


def comparison():
    return {'success_sample': 1, 'failure_sample': 2, 'success_step': 1, 'failure_step': 1,
            'difference': 'Successful sample holds the object before cleaning; failed sample does not.',
            'lesson': 'Confirm inventory before performing a required transformation.'}


def test_same_task_pairing_rejects_wrong_outcomes_and_invented_steps():
    records = [{'sample': 1, 'passed': True, 'steps': [{}]}, {'sample': 2, 'passed': False, 'steps': [{}]}]
    value = {'diagnosis': 'Missing precondition', 'reusable_rules': ['Check inventory'], 'comparisons': [comparison()]}
    validate_contrasts(value, records)
    value['comparisons'][0]['success_sample'] = 2
    with pytest.raises(ValueError): validate_contrasts(value, records)
    value['comparisons'][0] = {**comparison(), 'failure_step': 99}
    with pytest.raises(ValueError): validate_contrasts(value, records)
    value['comparisons'][0] = {**comparison(), 'success_sample': None, 'success_step': None}
    with pytest.raises(ValueError): validate_contrasts(value, records)
    validate_contrasts(value, [records[1]])


def test_structured_skills_preserve_untouched_entries_and_keep_evidence_out_of_prompt():
    skill = {'category': 'transform', 'title': 'Verify transformation preconditions',
             'applicability': 'Tasks requiring a cleaned, heated or cooled object.',
             'steps': ['Confirm the required object is held.', 'Go to the observed appliance and transform the object.'],
             'completion': 'Check the native transformation feedback.',
             'recovery': 'On no effect, recheck inventory and location.'}
    insights = [{'task_id': 'alfworld:train:test', 'comparisons': [comparison()]}]
    plan = {'actions': [{'action': 'add', 'rule_id': 'new1', 'reason': 'Observed precondition difference'}], 'rationale': 'Learn successful procedure'}
    payload = {'edits': [{'rule_id': 'new1', 'skill': skill,
                          'evidence': [{'task_id': 'alfworld:train:test', 'comparison_index': 0}]}]}
    original = apply_entries([], plan, payload, insights)
    assert 'alfworld:train:test' not in render(original)
    keep = {'actions': [{'action': 'no_op', 'rule_id': '*', 'reason': 'Preserve useful skill'}], 'rationale': 'No supported edit'}
    assert apply_entries(original, keep, {'edits': []}, insights) == original
    payload['edits'][0]['skill'] = {**skill, 'completion': ''}
    with pytest.raises(ValueError): apply_entries([], plan, payload, insights)
    payload['edits'][0]['skill'] = {**skill, 'steps': ['Go to cabinet 1 and take the exact mug.']}
    with pytest.raises(ValueError): apply_entries([], plan, payload, insights)


def test_delete_then_add_checks_capacity_after_the_complete_plan():
    from copy import deepcopy
    base = {'category': 'search', 'title': 't' * 200, 'applicability': 'a' * 700,
            'steps': ['b' * 200], 'completion': 'c' * 300, 'recovery': 'd' * 300}
    evidence = [{'task_id': 'train:a', 'comparison_index': 0}]
    original = [{'id': f'r{i:03d}', 'skill': {**deepcopy(base), 'title': chr(64 + i) + base['title']},
                 'evidence': evidence} for i in range(1, 7)]
    insights = [{'task_id': 'train:a', 'comparisons': [comparison()]}]
    add = {'action': 'add', 'rule_id': 'new1', 'reason': 'Learn supported retrieval'}
    delete = {'action': 'delete', 'rule_id': 'r001', 'reason': 'Replace an outdated procedure'}
    leaf = {'actions': [add], 'rationale': 'Materialize a replacement'}
    atomic = {'actions': [delete, add], 'rationale': 'Replace an outdated procedure'}
    payload = {'edits': [{'rule_id': 'new1', 'skill': {**base, 'title': 'Replacement ' + base['title']},
                          'evidence': evidence}]}
    assert len(render(original)) < 12000
    with pytest.raises(ValueError, match='12000-character limit'):
        apply_entries(original, leaf, payload, insights, generic=True)
    expanded = apply_entries(original, leaf, payload, insights, generic=True, max_characters=24000)
    assert 12000 < len(render(expanded)) < 24000
    # The experiment-specific override does not alter the default limit.
    with pytest.raises(ValueError, match='12000-character limit'):
        apply_entries(original, leaf, payload, insights, generic=True)
    huge = [{**deepcopy(row), 'id': f'r{i:03d}', 'skill': {**row['skill'], 'title': f'{i} unique title'}}
        for i, row in enumerate(original * 3, 1)]
    keep = {'actions': [{'action': 'no_op', 'rule_id': '*', 'reason': 'Keep'}], 'rationale': 'Preserve'}
    with pytest.raises(ValueError, match='24000-character limit'):
        apply_entries(huge, keep, {'edits': []}, insights, generic=True, max_characters=24000)
    assert len(apply_entries(original, leaf, payload, insights, generic=True, check_library=False)) == 7
    result = apply_entries(original, atomic, payload, insights, generic=True)
    assert len(result) == 6 and len(render(result)) <= 12000
    assert all(row['id'] != 'r001' for row in result)


def test_skill_review_can_report_missing_library_coverage_with_empty_entries():
    from recipe.alfworld.structured_l1 import validate_skill_review
    value = {'consistent': False, 'conflicts': [{'rule_ids': ['*'],
             'reason': 'Empty library omits a supported successful procedure'}]}
    validate_skill_review(value, [])
    value['conflicts'][0]['rule_ids'] = ['r999']
    with pytest.raises(ValueError):
        validate_skill_review(value, [])


@pytest.mark.asyncio
async def test_design_standard_guides_planning_materialization_and_missing_coverage_repair(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from recipe.alfworld import structured_l1 as optimizer
    from layerevo.evolution.skill_design import SKILL_DESIGN
    monkeypatch.setattr(optimizer.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    insights = [{'task_id': 'train:example', 'diagnosis': 'Observed prerequisites differed',
                 'reusable_rules': ['Observe access, acquire input, verify possession.'],
                 'comparisons': [comparison()]}]
    events = []
    async def ask(model, prompt, path, validate):
        assert 'Shared design principles' in prompt and 'Library-level design' in prompt
        assert 'Observe access, acquire input, verify possession.' in prompt
        events.append((path.parent.name, path.name))
        if path.name == 'plan.json':
            if path.parent.name == 'edit_attempt01':
                actions = [{'action': 'no_op', 'rule_id': '*', 'reason': 'Existing capabilities suffice'}]
            else:
                assert 'Empty library omits' in prompt
                actions = [{'action': 'add', 'rule_id': 'new1', 'reason': 'Capture the supported procedure'}]
            value = {'actions': actions, 'rationale': 'Choose a supported library update'}
        elif path.name == 'edits.json':
            value = {'edits': [{'rule_id': 'new1', 'skill': {'category': 'search',
                'title': 'Acquire a verified input', 'applicability': 'Tasks requiring an available input',
                'steps': ['Inspect the available input and verify access.', 'Acquire the input and check possession feedback.'],
                'completion': 'Native feedback confirms the required input is held.',
                'recovery': 'Inspect the failed access prerequisite and choose an available alternative.'},
                'evidence': [{'task_id': 'train:example', 'comparison_index': 0}]}]}
        elif path.parent.name == 'edit_attempt01':
            value = {'consistent': False, 'conflicts': [{'rule_ids': ['*'],
                     'reason': 'Empty library omits a supported successful procedure'}]}
        else:
            value = {'consistent': True, 'conflicts': []}
        validate(value)
        return value
    monkeypatch.setattr(optimizer, 'ask', ask)
    initial = {**optimizer.arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    state = await optimizer.evolve('L1', None, insights, tmp_path, initial)
    assert len(state['skill_entries']) == 1
    assert events == [('edit_attempt01', 'plan.json'), ('edit_attempt01', 'review.json'),
                      ('edit_attempt02', 'plan.json'), ('edit_attempt02', 'edits.json'),
                      ('edit_attempt02', 'review.json')]
    assert 'batch-processing' in SKILL_DESIGN
