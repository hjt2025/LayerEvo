from copy import deepcopy
import pytest
from recipe.alfworld.retry_infrastructure import merge


def rows():
    return [{'task_id': 'good', 'passed': True, 'error': None},
            {'task_id': 'bad', 'passed': False, 'error': 'connection', 'exit_reason': 'infrastructure_error',
             'sampling_seed': 6000, 'sample_index': 1, 'game_file': '/game'}]


def test_only_infrastructure_errors_are_replaced_and_valid_failures_are_final():
    original = rows(); before = deepcopy(original)
    replacement = {**original[1], 'passed': False, 'error': None, 'exit_reason': 'environment_limit'}
    result = merge(original, [replacement])
    assert result[0] == original[0] and result[1] == replacement
    assert original == before


@pytest.mark.parametrize('change', [{'sampling_seed': 6001}, {'error': 'connection'}, {'task_id': 'good'}])
def test_changed_seed_unfinished_or_unrelated_task_rejected(change):
    original = rows()
    replacement = {**original[1], 'error': None, 'exit_reason': 'environment_success', **change}
    with pytest.raises(ValueError):
        merge(original, [replacement])
