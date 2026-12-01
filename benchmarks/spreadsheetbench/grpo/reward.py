"""Environment-verified rewards; merely creating a workbook has bounded value."""


def workbook_reward(cases, valid_output, mode='progress'):
    if mode not in ('hard', 'soft', 'progress'):
        raise ValueError('Unknown workbook reward mode')
    if not valid_output:
        return {'reward': 0.0, 'soft': 0.0, 'hard': 0.0, 'valid_output': False}
    if not cases:
        raise ValueError('Valid workbooks require scored test cases')
    soft = sum(case['passed'] is True for case in cases) / len(cases)
    hard = float(all(case['passed'] is True for case in cases))
    reward = hard if mode == 'hard' else soft if mode == 'soft' else 0.80 * soft + 0.18 * hard + 0.02
    return {'reward': reward, 'soft': soft, 'hard': hard, 'valid_output': True}
