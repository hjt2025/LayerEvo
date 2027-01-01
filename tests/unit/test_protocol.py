"""Invariants for shared decoding, benchmark identities and evaluation."""

from __future__ import annotations

import pytest

from layerevo import pipeline, protocol
from layerevo.io import REPO_ROOT, file_sha256, read_json, write_json
from layerevo.l1.reflector import StructuredReflector


def test_evaluation_settings_match_public_config():
    config = read_json(REPO_ROOT / 'configs/protocol.json')
    assert protocol.MAX_CONTEXT_TOKENS == config['serving']['max_model_len'] == 49152
    assert protocol.sampling_spec() == config['actor_generation_config'] == config['optimizer_generation_config']
    assert config['evaluation']['val_samples'] == config['evaluation']['test_samples'] == protocol.EVAL_SAMPLES == 8
    assert config['harness']['initial_skill'] == protocol.make_empty_state()['skills'] == ''


def test_shared_decoding_preserves_seed_and_budget():
    payload = {
        'seed': 42, 'temperature': 0.7, 'top_k': 40, 'max_completion_tokens': 4096,
        'extra_body': {'top_k': 40, 'presence_penalty': 1.5, 'chat_template_kwargs': {'enable_thinking': True}},
    }
    sanitized = protocol.sanitize_payload(payload)
    assert sanitized == {
        'seed': 42, 'max_completion_tokens': 4096, 'temperature': 1.0, 'top_p': 1.0,
        'presence_penalty': 0.0, 'extra_body': {'chat_template_kwargs': {'enable_thinking': False}},
    }
    assert payload['extra_body']['chat_template_kwargs']['enable_thinking'] is True
    model = StructuredReflector(base_url='http://localhost')
    assert model._completion_kwargs([]) == protocol.sanitize_payload({
        'model': model.model, 'messages': [], 'max_tokens': 4096,
    })


def test_all_six_splits_disjoint_and_exact():
    for benchmark, expected_counts in protocol.BENCHMARK_COUNTS.items():
        splits, meta = protocol.load_splits(benchmark)
        assert meta['split_sha256'] == file_sha256(REPO_ROOT / meta['split_file'])
        assert [len(splits[k]) for k in ('train', 'val', 'test')] == expected_counts
        all_ids = splits['train'] + splits['val'] + splits['test']
        assert len(all_ids) == len(set(all_ids))


def test_clean_livemath_protocol_and_fresh_run(tmp_path, monkeypatch):
    benchmark = 'livemathematicianbench'
    for key in ('TRAIN_BATCH_SIZE', 'PPO_MINI_BATCH_SIZE', 'L2_TIMING'):
        monkeypatch.delenv('LAYEREVO_' + key, raising=False)
    spec = pipeline.specification(benchmark)
    splits = spec['splits']
    assert [len(splits[k]) for k in ('train', 'val', 'test')] == [18, 9, 65]
    assert spec['rl']['train_batch_size'] == spec['rl']['ppo_mini_batch_size'] == 3
    assert spec['l2']['timing'] == 'static'
    assert len(splits['val']) * spec['val_samples'] == 72
    assert len(splits['test']) * spec['test_samples'] == 520
    splits['train'][0], splits['test'][0] = splits['test'][0], splits['train'][0]
    write_json(tmp_path / 'specification.json', spec)
    monkeypatch.setenv(pipeline.L2_TIMING_ENV, 'static')
    with pytest.raises(ValueError, match='fresh output root'):
        pipeline.execution_specification(benchmark, tmp_path)
