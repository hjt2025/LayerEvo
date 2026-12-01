from benchmarks.spreadsheetbench.diagnose_failures import classify


def test_final_error_has_priority_over_earlier_errors():
    row = {'conversation': ['task', 'x', 'SyntaxError: bad', 'x', 'ModuleNotFoundError: x']}
    result = classify(row, False, max_rounds=2)
    assert result['category'] == 'dependency_missing'
    assert result['exhausted']
    assert set(result['error_tags']) == {'dependency_missing', 'syntax_error'}


def test_inspection_without_save_is_reported_without_claiming_path_error():
    row = {'conversation': ['task', 'print(1)', '1']}
    assert classify(row, False)['category'] == 'no_detectable_write_attempt'


def test_save_attempt_without_expected_file_needs_further_replay():
    row = {'conversation': ['task', 'wb.save("wrong.xlsx")', '']}
    assert classify(row, False)['category'] == 'write_attempt_without_expected_output'


def test_existing_file_is_terminal_even_with_runtime_error():
    row = {'conversation': ['task', 'wb.save("out.xlsx");1/0', 'ZeroDivisionError: x']}
    assert classify(row, True)['category'] == 'output_exists'
