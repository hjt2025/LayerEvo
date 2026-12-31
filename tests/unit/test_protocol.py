"""Unit tests for the unified protocol and optional decoding profiles."""

from __future__ import annotations

import pytest

from layerevo import protocol


def test_default_clean_protocol(monkeypatch):
    monkeypatch.delenv(protocol.PROTOCOL_ENV, raising=False)
    assert protocol.active_protocol_name() is None
    assert protocol.active_profile() is None
    assert protocol.effective_max_context_tokens() == 49152
    assert protocol.actor_sampling_spec('alfworld') == {
        'temperature': 1.0,
        'top_p': 1.0,
        'presence_penalty': 0.0,
        'top_k': None,
        'enable_thinking': False,
    }
    sanitized = protocol.sanitize_actor_payload(
        {'temperature': 0.7, 'presence_penalty': 2.0, 'max_completion_tokens': 4096, 'extra_body': {'top_k': 40}},
        benchmark='alfworld',
    )
    assert sanitized['temperature'] == 1.0
    assert sanitized['top_p'] == 1.0
    assert sanitized['presence_penalty'] == 0.0
    assert 'top_k' not in sanitized['extra_body']
    assert sanitized['extra_body']['chat_template_kwargs']['enable_thinking'] is False
    assert sanitized['max_completion_tokens'] == 4096
    assert 'stop' not in sanitized


def test_trace2skill_aligned_profile(monkeypatch):
    monkeypatch.setenv(protocol.PROTOCOL_ENV, protocol.TRACE2SKILL_ALIGNED)
    actor = protocol.actor_sampling_spec('alfworld')
    assert actor['protocol_name'] == 'trace2skill_aligned'
    assert actor['send_seed'] is False
    assert actor['presence_penalty'] == 2.0
    assert actor['top_k'] == 40
    assert actor['stop_sequences'] == ['Observation:']

    opt = protocol.optimizer_sampling_spec()
    assert opt is not None
    assert opt['top_p'] == 0.95
    assert opt['top_k'] == 20
    assert opt['enable_thinking'] is True

    sanitized = protocol.sanitize_actor_payload(
        {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 4096, 'seed': 42},
        benchmark='alfworld',
    )
    assert 'seed' not in sanitized
    assert 'max_tokens' not in sanitized
    assert sanitized['stop'] == ['Observation:']
    assert sanitized['extra_body']['top_k'] == 40


def test_observation_truncation_only_when_profile_active(monkeypatch):
    long_text = 'A' * 4000 + 'B' * 4000
    monkeypatch.delenv(protocol.PROTOCOL_ENV, raising=False)
    assert protocol.truncate_observation_text(long_text) == long_text

    monkeypatch.setenv(protocol.PROTOCOL_ENV, protocol.TRACE2SKILL_ALIGNED)
    truncated = protocol.truncate_observation_text(long_text)
    assert len(truncated) < len(long_text)
    assert '[truncated ' in truncated


def test_all_six_splits_disjoint_and_exact():
    for benchmark, expected_counts in protocol.BENCHMARK_COUNTS.items():
        splits, meta = protocol.load_splits(benchmark)
        assert meta == {}
        assert [len(splits[k]) for k in ('train', 'val', 'test')] == expected_counts
        all_ids = splits['train'] + splits['val'] + splits['test']
        assert len(all_ids) == len(set(all_ids))


def test_unknown_profile_raises(monkeypatch):
    monkeypatch.setenv(protocol.PROTOCOL_ENV, 'nonexistent_profile')
    with pytest.raises(ValueError):
        protocol.active_protocol_name()
