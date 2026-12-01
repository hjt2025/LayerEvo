import json

import pytest

from benchmarks.spreadsheetbench.grpo.rollout import environment_reward
from benchmarks.spreadsheetbench.grpo.train import load_rows


def test_heldout_task_cannot_enter_grpo_data(tmp_path):
    splits = tmp_path / 'splits.json'
    splits.write_text(json.dumps({'evolve': ['train'], 'test': ['heldout']}))
    data = tmp_path / 'train.jsonl'
    data.write_text(json.dumps({'task_id': 'heldout', 'prompt': []}) + '\n')
    with pytest.raises(ValueError, match='evolution tasks only'):
        load_rows(data, splits)


def test_grpo_prompt_task_must_match_actual_workbook(tmp_path):
    splits = tmp_path / 'splits.json'
    splits.write_text(json.dumps({'evolve': ['a'], 'test': ['b']}))
    data = tmp_path / 'train.jsonl'
    data.write_text(json.dumps({'task_id': 'a', 'prompt': [{'role': 'user', 'content':
        '### spreadsheet_path\n/mnt/data/spreadsheet/b/initial.xlsx'}]}) + '\n')
    with pytest.raises(ValueError, match='Prompt/task ID mismatch'):
        load_rows(data, splits)


def test_reward_function_rejects_missing_or_misaligned_rewards():
    assert environment_reward(['a', 'b'], [0.0, 1.0]) == [0.0, 1.0]
    with pytest.raises(ValueError):
        environment_reward(['a'], [0.0, 1.0])
    with pytest.raises(ValueError):
        environment_reward(['a'], [None])


def test_progress_reward_keeps_output_only_bonus_small():
    from benchmarks.spreadsheetbench.grpo.reward import workbook_reward
    assert workbook_reward([], False)['reward'] == 0
    assert workbook_reward([{'passed': False}] * 4, True)['reward'] == 0.02
    assert workbook_reward([{'passed': True}] * 4, True)['reward'] == pytest.approx(1.0)
    partial = workbook_reward([{'passed': True}, {'passed': False}, {'passed': False}, {'passed': False}], True)
    assert partial['reward'] == pytest.approx(0.22)
