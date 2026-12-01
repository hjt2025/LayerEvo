"""SpreadsheetBench data, environment and reward adapter for the common trainer."""

import json
from pathlib import Path

from benchmarks.spreadsheetbench.grpo.environment import SpreadsheetEnvironment


def load_rows(path, split_path):
    split = json.loads(Path(split_path).read_text())
    allowed, heldout = set(map(str, split['evolve'])), set(map(str, split['test']))
    if not allowed or allowed & heldout:
        raise ValueError('Invalid training split')
    with Path(path).open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    ids = [str(row['task_id']) for row in rows]
    if not rows or len(ids) != len(set(ids)) or not set(ids) <= allowed or set(ids) & heldout:
        raise ValueError('GRPO data must contain unique evolution tasks only')
    if any(set(row) != {'task_id', 'prompt'} for row in rows):
        raise ValueError('GRPO prompt data must not contain labels, answers or teacher trajectories')
    from benchmarks.spreadsheetbench.build_sft import _field, _mount_relative
    for row in rows:
        prompt = row['prompt']
        if len(prompt) != 1 or prompt[0]['role'] != 'user':
            raise ValueError('Expected one original task prompt')
        relative = _mount_relative(_field(prompt[0]['content'], 'spreadsheet_path'), prefix='spreadsheet')
        if relative.parent.name != str(row['task_id']):
            raise ValueError('Prompt/task ID mismatch')
    return rows



def create_environment(messages, config):
    if not 1 <= config['max_rounds'] <= 5:
        raise ValueError('SpreadsheetBench permits at most five actions')
    if len(messages) != 1 or messages[0]['role'] != 'user':
        raise ValueError('SpreadsheetBench expects one original task prompt')
    return SpreadsheetEnvironment(messages[0]['content'], max_rounds=config['max_rounds'],
                                  reward_mode=config.get('reward_mode', 'hard'))


def load_training_rows(config):
    if not 1 <= config['max_rounds'] <= 5:
        raise ValueError('SpreadsheetBench permits at most five actions')
    return load_rows(config['train'], config['splits'])


def training_metadata(config):
    return {'heldout_used': False, 'terminal_policy': 'first_output_file_v1',
            'reward_mode': config.get('reward_mode', 'hard'),
            'progress_reward_weights': {'soft': 0.80, 'hard': 0.18, 'valid_workbook': 0.02},
            'reward_scope': 'original_input_and_all_available_full_cases'}
