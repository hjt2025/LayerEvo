from benchmarks.spreadsheetbench.repair_teacher_backtrack import action_is_supervisable


def test_environment_failure_is_context_not_training_target():
    report = {'actions': [{'ok': True}, {'ok': True}],
              'conversation': ['task', 'wrong program', 'saved file\nEnvironment validation failed.',
                               'corrected program', 'passed']}
    assert not action_is_supervisable(report, 0)
    assert action_is_supervisable(report, 1)


def test_explicit_verification_overrides_execution_success():
    report = {'actions': [{'ok': True, 'environment_verified': False}],
              'conversation': ['task', 'wrong program', 'no Python exception']}
    assert not action_is_supervisable(report, 0)


def test_exception_is_never_a_supervision_target():
    report = {'actions': [{'ok': False}], 'conversation': ['task', 'bad code', 'Traceback']}
    assert not action_is_supervisable(report, 0)
