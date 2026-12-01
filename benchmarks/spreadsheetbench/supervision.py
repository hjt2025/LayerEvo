from collections import defaultdict


FINAL_SOURCES = {'environment_pass', 'environment_pass_standalone', 'reflected_environment_pass'}
JUDGE_FEEDBACK_MARKERS = ('Environment validation failed.', 'official workbook comparison failed')


def trajectory_key(row):
    identity = row.get('trajectory_id') or row.get('lineage', {}).get('conversation_sha256') or str(row['task_id'])
    return str(row['task_id']), row.get('trajectory_group', ''), identity


def is_final_target(row):
    return row.get('trajectory_action_kind') == 'verified_final' or row.get('source') in FINAL_SOURCES


def valid_target(row):
    check = row.get('verification', {})
    cases = check.get('test_case_results', [])
    if check.get('hard_restriction') != 1 or not cases or not all(value == 1 for value in cases):
        return False
    training_check = row.get('training_case_verification')
    if training_check is not None and (training_check.get('passed') is not True or any(
            case.get('passed') is not True for case in training_check.get('cases', []))):
        return False
    action = row.get('action_verification', {})
    if action.get('execution_ok') is False or action.get('environment_passed') is False:
        return False
    feedback = row.get('action_feedback', '')
    if any(marker in feedback for marker in ['Traceback', 'Environment validation failed.', 'Error occur when running code']):
        return False
    code = row.get('completion', '')
    start = code.find('```python')
    if start >= 0:
        start += len('```python')
        end = code.find('```', start)
        if end < 0:
            return False
        code = code[start:end]
    if not code.strip():
        return False
    try:
        compile(code.strip(), '<supervision-target>', 'exec')
    except (SyntaxError, ValueError):
        return False
    return True


def filter_complete_trajectories(rows, max_length, max_rounds=5):
    groups = defaultdict(list)
    for row in rows:
        groups[trajectory_key(row)].append(row)
    kept, rejected = [], []
    for key, group in groups.items():
        eligible = [row for row in group if valid_target(row)]
        finals = [row for row in eligible if is_final_target(row)]
        reason = None
        if any(any(marker in message.get('content', '') for marker in JUDGE_FEEDBACK_MARKERS)
               for row in group for message in row.get('prompt_messages', []) if message.get('role') == 'user'):
            reason = 'trajectory contains judge feedback unavailable during evaluation'
        elif len(finals) != 1:
            reason = 'trajectory must have exactly one verified final program'
        elif (len(finals[0]['prompt_messages']) + 1) // 2 > max_rounds:
            reason = 'successful trajectory exceeds action budget'
        elif any(row['tokens']['total'] > max_length for row in eligible):
            reason = 'complete trajectory exceeds training window'
        if reason:
            rejected.append({'trajectory': list(key), 'reason': reason, 'removed_samples': len(group)})
            continue
        kept.extend(eligible)
        if len(eligible) != len(group):
            rejected.append({'trajectory': list(key), 'reason': 'failed or invalid action targets',
                             'removed_samples': len(group) - len(eligible)})
    assert all(any(is_final_target(other) for other in kept if trajectory_key(other) == trajectory_key(row))
               for row in kept)
    return kept, rejected
