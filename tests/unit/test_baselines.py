"""Unit tests for isolated same-protocol external skill baselines."""

from __future__ import annotations

import ast
from pathlib import Path
import pytest

from baselines import common, runner, skillopt, trace2skill, wikiskill
from layerevo.protocol import BENCHMARK_COUNTS, load_splits


def _dummy_inference() -> common.BaselineInference:
    inf = common.BaselineInference(client=None, concurrency=4, base_url='http://127.0.0.1:28102/v1')
    inf.preflight_info = {
        'base_url': 'http://127.0.0.1:28102/v1',
        'model': 'qwen3.5-4b',
        'model_root': '.models/Qwen3.5-4B',
        'max_model_len': common.CONTEXT_TOKENS,
    }
    return inf


def test_baselines_are_isolated_from_main_method_layers():
    baselines_dir = Path(common.__file__).parent
    forbidden_prefixes = ('layerevo.l1', 'layerevo.l2', 'layerevo.l3', 'layerevo.pipeline', 'layerevo.backend')
    for py_file in baselines_dir.glob('*.py'):
        tree = ast.parse(py_file.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), f'{py_file.name} imports {alias.name}'
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), f'{py_file.name} imports {node.module}'


def test_six_benchmark_splits_and_manifests():
    inf = _dummy_inference()
    for bmk in common.BENCHMARKS:
        b = common.BaselineBenchmark(bmk, inf)
        counts = [len(b.splits[k]) for k in ('train', 'val', 'test')]
        assert counts == BENCHMARK_COUNTS[bmk]
        splits, meta = load_splits(bmk)
        assert b.splits == splits
        assert b.manifest['split_sha256'] == meta['split_sha256']
        assert b.val_samples == b.test_samples == 8
        assert b.manifest['context_tokens'] == 49152
        assert b.manifest['sampling_clean'] is True
        assert b.manifest['omit_initial_skill'] is True
        assert b.manifest['l2_enabled'] is False
        assert b.manifest['l3_rl_enabled'] is False
        assert b.manifest['test_used_for_selection'] is False
        assert bmk in skillopt.BATCH_SIZE
    assert skillopt.BATCH_SIZE['livemathematicianbench'] == 18


def test_state_isolation_prevents_initial_skill_and_l2():
    empty = common.make_state('')
    assert empty == {
        'skills': '',
        'skill_entries': [],
        'omit_initial_skill': True,
        'workflow': {},
        'adapter': None,
    }


def test_clean_decoding_sanitization():
    cleaned = common.sanitize_optimizer_request({
        'temperature': 0.2,
        'top_p': 0.8,
        'presence_penalty': 2.0,
        'extra_body': {'top_k': 40, 'chat_template_kwargs': {'enable_thinking': True}},
    })
    assert cleaned['temperature'] == 1.0
    assert cleaned['top_p'] == 1.0
    assert cleaned['presence_penalty'] == 0.0
    assert 'top_k' not in cleaned['extra_body']
    assert cleaned['extra_body']['chat_template_kwargs']['enable_thinking'] is False


def test_wikiskill_merge_diagnostics():
    prev = {'card_a': 'Pattern A', 'card_b': 'Pattern B'}
    with pytest.raises(ValueError, match='must NOT list itself'):
        wikiskill.diagnose_wiki_update(prev, {'upsert': [{'id': 'card_a', 'text': 'New', 'merge': ['card_a']}]})
    updated = wikiskill.diagnose_wiki_update(
        prev,
        {'upsert': [{'id': 'card_ab', 'text': 'Combined AB', 'merge': ['card_a', 'card_b']}]},
    )
    assert updated == {'card_ab': 'Combined AB'}


def test_skillopt_block_edits():
    skill = 'Block 1\n\nBlock 2'
    edited = skillopt.apply_edits(skill, [
        {'block': 1, 'text': 'Revised 1'},
        {'block': 0, 'text': 'Appended 3'},
    ])
    assert edited == 'Revised 1\n\nBlock 2\n\nAppended 3'
    deleted = skillopt.apply_edits(skill, [{'block': 2, 'text': ''}])
    assert deleted == 'Block 1'


def test_runner_exposes_all_three_methods():
    assert set(runner.METHODS) == {'wikiskill', 'skillopt', 'trace2skill'}
    assert trace2skill.FAN_IN == 4
    assert trace2skill.ROUNDS == 3
