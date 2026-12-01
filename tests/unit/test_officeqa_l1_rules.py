from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import officeqa_l1_rules as rules
from recipe.agent_benchmarks import officeqa_l1_fixed_l2 as experiment
from recipe.agent_benchmarks.run_suite import read, write


ORIGINAL = [
    {'id': 'r001', 'text': 'Use Calculate to compute numerical results with explicit observed data and verify the units.'},
    {'id': 'r002', 'text': 'End with <FINAL_ANSWER>value</FINAL_ANSWER> and keep explanations outside those tags.'},
    {'id': 'r003', 'text': 'Repeat identical searches until the required data appears.'},
]


def test_explicit_operations_apply_only_to_target_rules_and_preserve_identity():
    plan = {'actions': [
        {'action': 'modify', 'rule_id': 'r001', 'reason': 'incorrect calculation requirement'},
        {'action': 'delete', 'rule_id': 'r003', 'reason': 'repeated searches'},
        {'action': 'add', 'rule_id': 'new1', 'reason': 'missing unit checks'},
    ], 'rationale': 'train failures'}
    edits = {'edits': [
        {'rule_id': 'r001', 'text': 'Use Calculate with explicit numerical lists for statistics.linear_regression.'},
        {'rule_id': 'new1', 'text': 'Preserve the requested units and all source period boundaries.'},
    ]}
    result = rules.apply_edits(ORIGINAL, plan, edits)
    assert [row['id'] for row in result] == ['r001', 'r002', 'r004']
    assert result[1] == ORIGINAL[1]
    assert ORIGINAL[0]['text'].startswith('Use Calculate to compute')


@pytest.mark.parametrize('actions', [
    [{'action': 'modify', 'rule_id': 'r999', 'reason': 'missing'}],
    [{'action': 'add', 'rule_id': 'r001', 'reason': 'collision'}],
    [{'action': 'delete', 'rule_id': 'r001', 'reason': 'a'}, {'action': 'modify', 'rule_id': 'r001', 'reason': 'b'}],
    [{'action': 'rewrite', 'rule_id': 'r001', 'reason': 'unsupported'}],
    [{'action': 'modify', 'rule_id': 'r001', 'reason': 'a', 'text': 'Premature materialization'}],
])
def test_planning_rejects_ambiguous_or_unapproved_actions(actions):
    with pytest.raises(ValueError): rules.validate_plan({'actions': actions, 'rationale': 'r'}, ORIGINAL)


def test_materialization_rejects_untargeted_edits_and_unsupported_functions():
    plan = {'actions': [{'action': 'modify', 'rule_id': 'r001', 'reason': 'contract'}], 'rationale': 'r'}
    with pytest.raises(ValueError, match='match'):
        rules.apply_edits(ORIGINAL, plan, {'edits': [{'rule_id': 'r002', 'text': 'Do not alter an untargeted existing rule.'}]})
    with pytest.raises(ValueError, match='Unknown statistics'):
        rules.apply_edits(ORIGINAL, plan, {'edits': [{'rule_id': 'r001', 'text': 'Use Calculate with statistics.linearmodel to compute a numerical projection.'}]})


def test_no_op_preserves_rules_and_cannot_carry_replacement_text():
    plan = {'actions': [{'action': 'no_op', 'rule_id': '*', 'reason': 'No supported changes'}], 'rationale': 'Keep rules'}
    assert rules.apply_edits(ORIGINAL, plan, {'edits': []}) == ORIGINAL
    with pytest.raises(ValueError, match='match'):
        rules.apply_edits(ORIGINAL, plan, {'edits': [{'rule_id': 'r001', 'text': 'A replacement is not allowed for no_op.'}]})
    assert rules.apply_edits([], plan, {'edits': []}) == []
    plan['actions'].append({'action': 'delete', 'rule_id': 'r003', 'reason': 'Conflicting action'})
    with pytest.raises(ValueError, match='only action'): rules.validate_plan(plan, ORIGINAL)


def test_per_rule_no_op_can_coexist_with_other_rule_changes():
    plan = {'actions': [
        {'action': 'no_op', 'rule_id': 'r001', 'reason': 'Keep calculator guidance'},
        {'action': 'delete', 'rule_id': 'r003', 'reason': 'Remove repetitive searches'},
    ], 'rationale': 'Selective update'}
    assert rules.apply_edits(ORIGINAL, plan, {'edits': []}) == ORIGINAL[:2]
    plan['actions'][0]['rule_id'] = 'r999'
    with pytest.raises(ValueError): rules.validate_plan(plan, ORIGINAL)


@pytest.mark.asyncio
async def test_whole_update_no_op_keeps_exact_skill_and_still_requires_review(tmp_path, monkeypatch):
    skill = '  Original Calculate instructions with <FINAL_ANSWER> formatting.\nKeep the original layout.  '
    requests = []
    async def ask(reflector, prompt, path, validate):
        requests.append(path.name)
        if path.name == 'plan.json':
            assert 'add|modify|delete|no_op' in prompt
            value = {'actions': [{'action': 'no_op', 'rule_id': '*', 'reason': 'No evidence for changes'}], 'rationale': 'Keep'}
        else:
            assert path.name == 'review.json'
            value = {'consistent': True, 'conflicts': []}
        validate(value)
        return value
    monkeypatch.setattr(rules, 'ask', ask)
    monkeypatch.setattr(rules, 'tokenizer', lambda: SimpleNamespace(encode=lambda _: [1]))
    result = await rules.update_rules(None, skill, {}, [], tmp_path, rules=ORIGINAL[:2])
    assert requests == ['plan.json', 'review.json']
    assert result['skills'] == skill and result['edits'] == []
    assert result['consistency_review']['consistent']


@pytest.mark.asyncio
async def test_no_op_does_not_bypass_rejected_consistency_review(tmp_path, monkeypatch):
    requests = []
    async def ask(reflector, prompt, path, validate):
        requests.append(path.name)
        first = path.parent.name == 'attempt01'
        if path.name == 'plan.json':
            action = {'action': 'no_op', 'rule_id': '*', 'reason': 'No new evidence'} if first else {
                'action': 'delete', 'rule_id': 'r003', 'reason': 'Resolve repeated-search contradiction'}
            value = {'actions': [action], 'rationale': 'Train evidence'}
        elif path.name == 'edits.json': value = {'edits': []}
        elif first:
            value = {'consistent': False, 'conflicts': [{'rule_ids': ['r003'], 'reason': 'Unresolved loop contradiction'}]}
        else: value = {'consistent': True, 'conflicts': []}
        validate(value)
        return value
    monkeypatch.setattr(rules, 'ask', ask)
    monkeypatch.setattr(rules, 'tokenizer', lambda: SimpleNamespace(encode=lambda _: [1]))
    result = await rules.update_rules(None, rules.render_rules(ORIGINAL), {}, [], tmp_path, rules=ORIGINAL)
    assert requests == ['plan.json', 'review.json', 'plan.json', 'edits.json', 'review.json']
    assert result['accepted_attempt'] == 2 and result['operations'][0]['action'] == 'delete'


@pytest.mark.asyncio
async def test_rejected_contradiction_is_replanned_before_any_update_applies(tmp_path, monkeypatch):
    requests = []
    async def ask(reflector, prompt, path, validate):
        requests.append(path.name)
        if path.name == 'plan.json':
            value = {'actions': [{'action': 'delete', 'rule_id': 'r003', 'reason': 'loop conflict'}], 'rationale': 'train only'}
        elif path.name == 'edits.json':
            value = {'edits': []}
        elif path.parent.name == 'attempt01':
            value = {'consistent': False, 'conflicts': [{'rule_ids': ['r001'], 'reason': 'test audit rejection'}]}
        else:
            assert 'test audit rejection' not in prompt  # reviewer sees candidate, not prior verdict
            value = {'consistent': True, 'conflicts': []}
        validate(value)
        return value
    monkeypatch.setattr(rules, 'ask', ask)
    monkeypatch.setattr(rules, 'tokenizer', lambda: SimpleNamespace(encode=lambda _: [1]))
    result = await rules.update_rules(None, rules.render_rules(ORIGINAL), {'history_turns': 16}, [], tmp_path, rules=ORIGINAL)
    assert requests == ['plan.json', 'edits.json', 'review.json'] * 2
    assert result['accepted_attempt'] == 2 and len(result['rules']) == 2
    assert read(tmp_path / 'accepted.json')['consistency_review']['consistent']


def test_review_cannot_claim_consistency_with_unresolved_conflicts():
    with pytest.raises(ValueError):
        rules.validate_review({'consistent': True, 'conflicts': [{'rule_ids': ['r001'], 'reason': 'conflict'}]}, ORIGINAL)


@pytest.mark.asyncio
async def test_fixed_l2_epoch_rerolls_combination_and_freezes_update_before_test(tmp_path, monkeypatch):
    source, predecessor, root = tmp_path / 'source', tmp_path / 'previous', tmp_path / 'experiment'
    skill = rules.render_rules(ORIGINAL[:2])
    fixed = {'history_turns': 16, 'loop_threshold': 5}
    write(source / 'l1/epoch0005/complete.json', {'output_state': {'skills': skill, 'workflow': {}, 'adapter': None}})
    write(source / 'l2/epoch0006/complete.json', {'output_state': {'skills': '', 'workflow': fixed, 'adapter': None}})
    write(predecessor / 'manifest.json', {})
    write(predecessor / 'adaptive_scheduling.json', {'enabled': True})
    write(predecessor / 'combination/repeat1/test/results.json', [])
    events = []
    async def wait(*args): events.append('wait_for_l3')
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): assert adapter is None
    async def phase(root, name, split, state, output, **kwargs):
        events.append(split)
        assert state['workflow'] == fixed and state['adapter'] is None
        if split == 'train': assert state['skills'] == skill
        else: assert (root / 'epoch0001/update.json').exists()
        write(output / 'run_config.json', {'split': split, 'ids': ['a'], 'policy': state})
        write(output / 'results.json', [{'uid': 'a', 'split': split, 'passed': True, 'exit_reason': 'done'}])
        write(output / 'summary.json', {'complete': True, 'passed': 1, 'total': 1, 'errors': 0})
    async def analyze(*args): return [{'task_id': 'a', 'outcome': 'passed'}]
    async def update(reflector, current, workflow, insights, directory):
        assert current == skill and workflow == fixed and insights[0]['task_id'] == 'a'
        return {'skills': skill + '\nAdditional validated rule.', 'rules': ORIGINAL[:2], 'operations': [],
                'edits': [], 'consistency_review': {'consistent': True, 'conflicts': []}}
    monkeypatch.setattr(experiment, 'wait_for_l3', wait)
    monkeypatch.setattr(experiment, 'DualBackend', Backend)
    monkeypatch.setattr(experiment, 'phase', phase)
    monkeypatch.setattr(experiment, 'analyze', analyze)
    monkeypatch.setattr(experiment, 'update_rules', update)
    monkeypatch.setattr(experiment, 'ModelSelfReflector', lambda **kwargs: None)
    monkeypatch.setattr(experiment, 'load_tasks', lambda *args: [SimpleNamespace(uid='a')])
    monkeypatch.setattr(experiment, 'paired_test', lambda *args: {'candidate_passed': 1})
    await experiment.run(root, source, predecessor)
    assert events == ['wait_for_l3', 'train', 'test']
    result = read(root / 'epoch0001/complete.json')
    assert not result['baseline_roll_reused'] and result['fixed_l2']
    assert result['output_state']['workflow'] == fixed


@pytest.mark.asyncio
async def test_reordered_l1_starts_at_rl_boundary_without_waiting_for_sft(tmp_path, monkeypatch):
    root, predecessor = tmp_path / 'l1', tmp_path / 'queue'
    write(predecessor / 'post_l3_queue.json', {'before_sft': True})
    write(predecessor / 'pure_l3_rl/test/summary.json', {'complete': True, 'errors': 0})
    write(predecessor / 'status.json', {'state': 'waiting_for_l1'})
    def unexpected(*args, **kwargs): raise AssertionError('Must not wait for the active SFT queue to exit')
    monkeypatch.setattr(experiment.subprocess, 'run', unexpected)
    await experiment.wait_for_l3(root, predecessor)
    assert not (predecessor / 'pure_l3_sft/test/summary.json').exists()
