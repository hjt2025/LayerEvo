from benchmarks.spreadsheetbench.supervision import filter_complete_trajectories


def sample(final=False, length=100, identity='a'):
    return {'task_id': 'task', 'trajectory_id': identity,
            'source': 'environment_pass' if final else 'environment_pass_intermediate',
            'prompt_messages': [{'role': 'user', 'content': 'task'}],
            'completion': '```python\nprint(1)\n```',
            'verification': {'hard_restriction': 1, 'test_case_results': [1]},
            'training_case_verification': {'passed': True, 'cases': [{'passed': True}]},
            'tokens': {'total': length}}


def test_without_final_program_no_intermediate_supervision():
    kept, _ = filter_complete_trajectories([sample()], 8192)
    assert kept == []


def test_overlength_final_removes_whole_trajectory():
    kept, audit = filter_complete_trajectories([sample(), sample(final=True, length=8193)], 8192)
    assert kept == []
    assert audit[0]['removed_samples'] == 2


def test_judge_only_feedback_rejects_whole_trajectory():
    failed = sample()
    failed['action_verification'] = {'execution_ok': True, 'environment_passed': False}
    final = sample(final=True)
    final['prompt_messages'] += [{'role': 'assistant', 'content': failed['completion']},
                                 {'role': 'user', 'content': 'Environment validation failed.'}]
    kept, _ = filter_complete_trajectories([failed, final], 8192)
    assert kept == []


def test_runtime_error_context_can_be_preserved_without_supervising_failure():
    failed = sample()
    failed['action_verification'] = {'execution_ok': False}
    final = sample(final=True)
    final['prompt_messages'] += [{'role': 'assistant', 'content': '1/0'},
                                 {'role': 'user', 'content': 'ZeroDivisionError: division by zero'}]
    kept, _ = filter_complete_trajectories([failed, final], 8192)
    assert kept == [final]


def test_separate_trajectory_final_cannot_validate_orphan_actions():
    good = sample(final=True, identity='good')
    orphan = sample(identity='other')
    kept, _ = filter_complete_trajectories([good, orphan], 8192)
    assert kept == [good]


def test_exact_length_limit_and_five_rounds_are_allowed():
    final = sample(final=True, length=8192)
    final['prompt_messages'] = final['prompt_messages'] * 9
    kept, _ = filter_complete_trajectories([final], 8192)
    assert kept == [final]
    final['prompt_messages'] += final['prompt_messages'][:2]
    kept, _ = filter_complete_trajectories([final], 8192)
    assert not kept
