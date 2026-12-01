import json

from benchmarks.spreadsheetbench.build_sft import repair_trajectory


def failed_row():
    return {'id': 'a', 'conversation': ['task', 'inspect', 'cells', 'wrong', 'error',
                                       'bad3', 'bad', 'bad4', 'bad', 'bad5', 'bad'],
            'repair_evaluation_feedback': 'failed'}


def test_repair_rewinds_and_uses_latest_failed_program(tmp_path):
    contexts = []

    def generate(row, feedback):
        contexts.append((row['conversation'], feedback))
        return 'print(1)' if len(contexts) == 1 else 'print(2)'

    result = repair_trajectory(
        failed_row(), diagnose=lambda *_: {'error_turn': 2, 'reason': 'wrong range', 'evidence': 'error'},
        generate=generate,
        verify=lambda _, code: {'passed': code == 'print(2)', 'feedback': 'checked'},
        artifact_dir=tmp_path, model='teacher', provider='openai')
    assert contexts[0][0] == ['task', 'inspect', 'cells']
    assert 'print(1)' in contexts[1][0][-2]
    assert 'checked' in contexts[1][1]
    assert result['repair_trajectory_rounds'] == 3
    assert len(result['repaired_conversation']) == 7
    assert len(result['prompt_messages']) == 5
    assert not any('bad5' in message['content'] for message in result['prompt_messages'])


def test_retained_prefix_and_repair_share_five_round_budget(tmp_path):
    calls = []
    result = repair_trajectory(
        failed_row(), diagnose=lambda *_: {'error_turn': 5, 'reason': 'late error', 'evidence': 'bad'},
        generate=lambda *_: calls.append(1) or 'print(0)',
        verify=lambda *_: {'passed': False, 'feedback': 'wrong'},
        artifact_dir=tmp_path, model='teacher', provider='openai')
    assert result is None
    assert len(calls) == 1
    trajectory = json.loads((tmp_path / 'trajectory.json').read_text())
    assert trajectory['total_rounds'] == 5
    assert trajectory['retained_original_rounds'] == 4


def test_successful_cached_repair_resumes_without_model_calls(tmp_path):
    kwargs = dict(artifact_dir=tmp_path, model='teacher', provider='openai')
    result = repair_trajectory(
        failed_row(), diagnose=lambda *_: {'error_turn': 1, 'reason': 'restart', 'evidence': 'bad'},
        generate=lambda *_: 'print(1)', verify=lambda *_: {'passed': True, 'feedback': 'ok'}, **kwargs)

    def unexpected(*_):
        raise AssertionError('completed repair should use cached artifacts')

    resumed = repair_trajectory(failed_row(), diagnose=unexpected, generate=unexpected,
                                verify=unexpected, **kwargs)
    assert resumed == result


def test_output_file_ends_repair_even_when_judge_rejects_it(tmp_path):
    calls = []
    result = repair_trajectory(
        failed_row(), diagnose=lambda *_: {'error_turn': 1},
        generate=lambda *_: calls.append(1) or 'print(0)',
        verify=lambda *_: {'passed': False, 'feedback': 'wrong workbook',
                           'execution_feedback': 'saved', 'output_exists': True},
        artifact_dir=tmp_path, model='teacher', provider='openai')
    assert result is None
    assert len(calls) == 1
    trajectory = json.loads((tmp_path / 'trajectory.json').read_text())
    assert trajectory['conversation'][-1] == 'saved'
    assert 'wrong workbook' not in str(trajectory['conversation'])
