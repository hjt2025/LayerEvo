from pathlib import Path

from benchmarks.spreadsheetbench import repair_teacher_backtrack as repair


def test_wrong_output_stops_trajectory_without_sending_judge_feedback(tmp_path, monkeypatch):
    source = tmp_path / 'bench/data/spreadsheetbench_verified_400/spreadsheet/t'
    source.mkdir(parents=True)
    (source / 'initial.xlsx').touch()
    monkeypatch.setattr(repair, 'BENCH', tmp_path / 'bench')
    monkeypatch.setattr(repair, 'ROOT', tmp_path / 'reports')
    monkeypatch.setattr(repair, 'Anthropic', lambda **_: object())
    monkeypatch.setattr(repair, 'locate', lambda *_: {'error_round': 1})
    monkeypatch.setattr(repair, 'available_case_indexes', lambda *_: [1, 2])
    calls, verifies = [], []
    monkeypatch.setattr(repair, 'complete', lambda *args: calls.append(args[2]) or 'print(1)')

    class Session:
        def __init__(self, root):
            self.root = root

        def execute(self, code):
            (self.root / 'outputs/t.xlsx').touch()
            return {'ok': True, 'feedback': 'saved'}

        def close(self):
            pass

    def verify(*args, **kwargs):
        verifies.append(kwargs)
        return {'passed': False, 'reason': 'incorrect workbook'}

    monkeypatch.setattr(repair, 'Session', Session)
    monkeypatch.setattr(repair, 'verify_case', verify)
    prompt = '### spreadsheet_path\n/mnt/data/spreadsheet/t/initial.xlsx\n### output_path\n/mnt/data/outputs/t.xlsx'
    result = repair.repair({'task_id': 't', 'conversation': [prompt, 'print(0)', 'wrong']},
                          {'ANTHROPIC_BASE_URL': 'unused', 'ANTHROPIC_AUTH_TOKEN': 'unused'},
                          {'t': {}}, 'soffice', attempts=2)
    assert not result['passed']
    assert result['terminal_policy'] == repair.TERMINAL_POLICY
    assert len(calls) == 2  # Independent restarts, never a continuation after output.
    assert all(len(context) == 1 for context in calls)
    assert all(kwargs.get('standalone') and kwargs.get('benchmark_layout')
               for kwargs in verifies if not kwargs.get('original_input'))
