import pytest

from recipe.agent_benchmarks.optimize_officeqa_l1 import (
    RETRIEVAL, CALCULATION, validate_skill, train_evidence, paired_test,
    validate_workflow, candidate_state,
)
from recipe.agent_benchmarks.run_suite import write


def test_seed_skill_is_general_and_respects_real_calculator_contract():
    validate_skill({'layer': 'L1', 'skills': RETRIEVAL + CALCULATION})
    for text in ['UID0001', 'treasury_bulletin_1940', '1940']:
        with pytest.raises(ValueError):
            validate_skill({'layer': 'L1', 'skills': RETRIEVAL + CALCULATION + text})


def test_l2_candidates_are_executable_and_cannot_change_other_layers():
    payload = {'layer': 'L2', 'workflow': {'history_turns': 16, 'loop_threshold': 5}, 'rationale': 'x'}
    assert candidate_state(payload) == {'skills': '', 'workflow': payload['workflow'], 'adapter': None}
    with pytest.raises(ValueError, match='already'):
        validate_workflow(payload, used=[payload['workflow']])
    with pytest.raises(ValueError, match='skills or weights'):
        validate_workflow({**payload, 'skills': 'secret skill'})
    with pytest.raises(ValueError):
        validate_workflow({**payload, 'workflow': {'history_turns': 17, 'loop_threshold': 5}})
    with pytest.raises(ValueError):
        validate_workflow({**payload, 'workflow': {'history_turns': 16, 'loop_threshold': 5, 'token_budget': 99}})


def test_l1_candidates_keep_workflow_and_weights_unchanged():
    assert candidate_state({'layer': 'L1', 'skills': RETRIEVAL + CALCULATION}) == {
        'skills': RETRIEVAL + CALCULATION, 'workflow': {}, 'adapter': None}


def test_skill_selection_rejects_test_data_and_incomplete_evolution_evidence(tmp_path):
    write(tmp_path / 'run_config.json', {'split': 'test', 'ids': ['a']})
    with pytest.raises(ValueError, match='evolution partition'):
        train_evidence(tmp_path, ['a'])
    write(tmp_path / 'run_config.json', {'split': 'train', 'ids': ['a', 'b']})
    write(tmp_path / 'results.json', [{'uid': 'a', 'split': 'train'}])
    with pytest.raises(ValueError, match='Missing'):
        train_evidence(tmp_path, ['a', 'b'])
    write(tmp_path / 'results.json', [{'uid': key, 'split': 'train', 'exit_reason': 'done'}
                                    for key in ['a', 'b']])
    assert len(train_evidence(tmp_path, ['a', 'b'])) == 2


def test_paired_comparison_requires_full_test_and_counts_regressions():
    baseline = [{'uid': str(i), 'passed': i < 20} for i in range(172)]
    candidate = [{'uid': str(i), 'passed': 2 <= i < 30} for i in range(172)]
    result = paired_test(baseline, candidate)
    assert result['baseline_passed'] == 20 and result['candidate_passed'] == 28
    assert result['gained'] == 10 and result['lost'] == 2 and result['net_gain'] == 8
    assert 0 < result['mcnemar_exact_p'] < .05
    with pytest.raises(ValueError, match='172'):
        paired_test(baseline, candidate[:-1])
