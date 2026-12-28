"""Opt-in protocol profiles for LayerEvo v6 experiments.

When LAYEREVO_PROTOCOL_VERSION is unset (default), every v5/v6 module behaves
identically to the locked v5/v6 baseline so active jobs and existing unit tests
are unaffected. Setting LAYEREVO_PROTOCOL_VERSION=trace2skill_aligned_t1_noseed
activates the Trace2Skill-aligned T=1 no-seed serving/actor/optimizer/harness
parameters across Phase A (baselines, L1/L2 evolution, ablation) and Phase B
(VERL GRPO rollouts).
"""

from __future__ import annotations

from copy import deepcopy
import os
from typing import Any

PROTOCOL_ENV = 'LAYEREVO_PROTOCOL_VERSION'
TRACE2SKILL_ALIGNED_T1_NOSEED = 'trace2skill_aligned_t1_noseed'

TEXT_REACT_BENCHMARKS = frozenset({'alfworld'})

PROFILES: dict[str, dict[str, Any]] = {
    TRACE2SKILL_ALIGNED_T1_NOSEED: {
        'protocol_version': TRACE2SKILL_ALIGNED_T1_NOSEED,
        'send_seed': False,
        'serving': {
            'engine': 'vllm',
            'max_model_len': 49152,
            'dtype': 'bfloat16',
        },
        'actor_generation_config': {
            'temperature': 1.0,
            'top_p': 1.0,
            'presence_penalty': 2.0,
            'max_tokens': None,
            'timeout': 600,
            'extra_body': {
                'top_k': 40,
                'min_p': 0.0,
                'repetition_penalty': 1.0,
                'chat_template_kwargs': {
                    'enable_thinking': False,
                },
            },
        },
        'optimizer_generation_config': {
            'temperature': 1.0,
            'top_p': 0.95,
            'presence_penalty': 1.5,
            'max_tokens': None,
            'timeout': 1800,
            'extra_body': {
                'top_k': 20,
                'min_p': 0.0,
                'repetition_penalty': 1.0,
                'chat_template_kwargs': {
                    'enable_thinking': True,
                },
            },
        },
        'harness': {
            'initial_skill': '',
            'max_observation_chars': 6000,
            'observation_head_chars': 3000,
            'observation_tail_chars': 3000,
            'max_turns': {
                'spreadsheetbench': 100,
                'docvqa': 20,
                'error_analyst': 100,
            },
            'stop_sequences': ['Observation:'],
        },
        'evolution': {
            'stage1_rollouts_per_task': 1,
            'analyst_workers': 128,
            'merge_batch_size': 32,
            'patch_pipeline': 'json',
        },
    },
}


def active_protocol_version() -> str | None:
    value = os.environ.get(PROTOCOL_ENV, '').strip()
    if not value:
        return None
    if value not in PROFILES:
        raise ValueError(
            f'Unsupported {PROTOCOL_ENV}={value!r}; expected one of {sorted(PROFILES)}'
        )
    return value


def active_profile() -> dict[str, Any] | None:
    name = active_protocol_version()
    if name is None:
        return None
    profile = deepcopy(PROFILES[name])
    max_len_override = os.environ.get('LAYEREVO_MAX_MODEL_LEN', '').strip()
    if max_len_override.isdigit() and int(max_len_override) > 0:
        profile['serving']['max_model_len'] = int(max_len_override)
    return profile


def actor_sampling_spec(benchmark: str | None = None, profile: dict[str, Any] | None = None) -> dict[str, Any]:
    prof = profile if profile is not None else active_profile()
    if prof is None:
        return {
            'temperature': 1.0,
            'top_p': 1.0,
            'presence_penalty': 0.0,
            'top_k': None,
            'enable_thinking': False,
        }
    actor = prof['actor_generation_config']
    extra = actor['extra_body']
    stops = (
        list(prof['harness'].get('stop_sequences') or [])
        if benchmark in TEXT_REACT_BENCHMARKS
        else []
    )
    return {
        'protocol_version': prof['protocol_version'],
        'send_seed': bool(prof.get('send_seed', True)),
        'temperature': float(actor['temperature']),
        'top_p': float(actor['top_p']),
        'presence_penalty': float(actor['presence_penalty']),
        'max_tokens': actor['max_tokens'],
        'timeout': int(actor['timeout']),
        'top_k': int(extra['top_k']),
        'min_p': float(extra['min_p']),
        'repetition_penalty': float(extra['repetition_penalty']),
        'enable_thinking': bool(extra['chat_template_kwargs']['enable_thinking']),
        'stop_sequences': stops,
    }


def optimizer_sampling_spec(profile: dict[str, Any] | None = None) -> dict[str, Any] | None:
    prof = profile if profile is not None else active_profile()
    if prof is None:
        return None
    opt = prof['optimizer_generation_config']
    extra = opt['extra_body']
    return {
        'protocol_version': prof['protocol_version'],
        'send_seed': bool(prof.get('send_seed', True)),
        'temperature': float(opt['temperature']),
        'top_p': float(opt['top_p']),
        'presence_penalty': float(opt['presence_penalty']),
        'max_tokens': opt['max_tokens'],
        'timeout': int(opt['timeout']),
        'top_k': int(extra['top_k']),
        'min_p': float(extra['min_p']),
        'repetition_penalty': float(extra['repetition_penalty']),
        'enable_thinking': bool(extra['chat_template_kwargs']['enable_thinking']),
    }


def truncate_observation_text(text: str, profile: dict[str, Any] | None = None) -> str:
    prof = profile if profile is not None else active_profile()
    if prof is None:
        return text
    harness = prof.get('harness') or {}
    limit = int(harness.get('max_observation_chars') or 0)
    if limit <= 0 or len(text) <= limit:
        return text
    head = int(harness.get('observation_head_chars') or (limit // 2))
    tail = int(harness.get('observation_tail_chars') or (limit - head))
    omitted = len(text) - head - tail
    if omitted <= 0:
        return text
    return f'{text[:head]}\n...[truncated {omitted} chars]...\n{text[-tail:]}'
