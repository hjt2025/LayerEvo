"""Unit tests for v5 l2_timing='off' pure-RL support, sheet-name parsing, and protocol parity."""

import json
from pathlib import Path
import pytest

from recipe.spreadsheet_evolution.local_backend import _parse_sheet_name
from recipe.verl.v5_adapter import dynamic_cases_enabled

REPO = Path(__file__).resolve().parents[2]


def test_dynamic_cases_enabled_supports_off_without_case_state():
    assert dynamic_cases_enabled({'l2_timing': 'off'}) is False
    assert dynamic_cases_enabled({'l2_timing': 'off', 'dynamic_case_state': {}}) is False


def test_dynamic_cases_enabled_still_enforces_static_and_dynamic():
    with pytest.raises(ValueError, match='pinned L2 timing'):
        dynamic_cases_enabled({'l2_timing': 'dynamic', 'dynamic_case_state': {}})
    with pytest.raises(ValueError, match='pinned L2 timing'):
        dynamic_cases_enabled({'l2_timing': 'static', 'dynamic_case_state': {'_case_memory_dynamic': True, '_case_memory_file': '/tmp/x'}})
    assert dynamic_cases_enabled({'l2_timing': 'static', 'dynamic_case_state': {'_case_memory_dynamic': False, '_case_memory_file': '/tmp/x'}}) is False
    assert dynamic_cases_enabled({'l2_timing': 'dynamic', 'dynamic_case_state': {'_case_memory_dynamic': True, '_case_memory_file': '/tmp/x'}}) is True


def test_parse_sheet_name_preserves_trailing_spaces_and_escaped_quotes():
    assert _parse_sheet_name('Sheet1 ', ['Sheet1 ']) == 'Sheet1 '
    assert _parse_sheet_name("'Sheet1 '", ['Sheet1 ']) == 'Sheet1 '
    assert _parse_sheet_name("'Bob''s Sheet '", ["Bob's Sheet "]) == "Bob's Sheet "
    assert _parse_sheet_name(' Sheet1 ', ['Sheet1']) == 'Sheet1'
    assert _parse_sheet_name('Missing ', ['Other']) == 'Missing '


def test_noskill_rl_protocol_matches_v5_protocol():
    v5 = json.loads((REPO / 'configs/v5/protocol_v5.json').read_text())
    ns = json.loads((REPO / 'configs/v5/protocol_noskill_rl.json').read_text())
    for key in ('splits_source', 'max_context_tokens', 'sampling', 'spreadsheetbench_prompt'):
        assert ns[key] == v5[key]
    assert ns['validation']['samples_per_task'] == v5['validation']['samples_per_task'] == 8
    assert ns['validation']['aggregation'] == v5['validation']['aggregation'] == 'avg@8'
    assert ns['validation']['test_samples_per_task'] == v5['validation']['test_samples_per_task'] == 1
    assert ns['validation']['test_evaluate_after_each_epoch'] is True
    assert ns['validation']['final_test_samples_per_task'] == 8
    assert ns['selection']['final_test_avg8']['samples_per_task'] == 8
    assert ns['selection']['final_test_avg8']['used_for_selection'] is False
    assert ns['selection']['test_used_for_selection'] is False
    assert ns['l1'] == {'enabled': False, 'fixed_skills': ''}
    assert ns['l2'] == {'enabled': False, 'timing': 'off'}
    for key in v5['rl']:
        if key == 'freeze_l1_l2':
            assert ns['rl'][key] is False
        else:
            assert ns['rl'][key] == v5['rl'][key]
    assert set(ns['benchmarks']) == set(v5['benchmarks'])
    for name, cfg in v5['benchmarks'].items():
        ncfg = ns['benchmarks'][name]
        assert ncfg['l2_timing'] == 'off'
        for key in ('split_file', 'split_sha256', 'train_count', 'val_count', 'val_trajectories_per_eval',
                    'test_count', 'max_rounds', 'validation_metric', 'rl_updates_if_batch_1'):
            assert ncfg[key] == cfg[key]
