"""Unified evaluation, decoding, and split protocol shared by LayerEvo and baselines.

Default protocol (clean 48K):
- Context window: 49,152 tokens (48K), reserve 512 tokens.
- Clean stochastic decoding: temperature=1.0, top_p=1.0, presence_penalty=0.0,
  no top_k, enable_thinking=False.
- Empty initial skill (S_0 = "") with omit_initial_skill=True.
- Pinned disjoint train/val/test splits across all 6 benchmarks (configs/splits/*.json).
- Strict validation-only selection using unrounded Val Avg@8 (test_used_for_selection=False).
- Final test reporting uses full Test Avg@8 only (no single-sample test shortcuts).

An optional protocol profile can be activated via LAYEREVO_PROTOCOL_PROFILE
(e.g. ``trace2skill_aligned``) to adjust serving/actor/optimizer/harness decoding
parameters identically across both LayerEvo and external baselines.
"""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from typing import Any

from layerevo.io import REPO_ROOT, file_sha256, read_json

PROTOCOL_ENV = 'LAYEREVO_PROTOCOL_PROFILE'
DEFAULT_PROTOCOL_NAME = 'clean_48k'
TRACE2SKILL_ALIGNED = 'trace2skill_aligned'

MAX_CONTEXT_TOKENS = 49152
CONTEXT_RESERVE_TOKENS = 512

ALL_BENCHMARKS = (
    'livemathematicianbench',
    'alfworld',
    'searchqa',
    'docvqa',
    'spreadsheetbench',
    'officeqa',
)

BENCHMARK_COUNTS: dict[str, list[int]] = {
    'alfworld': [39, 18, 134],
    'spreadsheetbench': [80, 40, 280],
    'officeqa': [50, 24, 172],
    'docvqa': [107, 53, 374],
    'livemathematicianbench': [35, 17, 125],
    'searchqa': [400, 200, 1400],
}

PRIMARY_METRIC: dict[str, str] = {
    'alfworld': 'accuracy',
    'spreadsheetbench': 'accuracy',
    'officeqa': 'accuracy',
    'docvqa': 'mean_anls',
    'livemathematicianbench': 'accuracy',
    'searchqa': 'accuracy',
}

SINGLE_TURN_BENCHMARKS = frozenset({'docvqa', 'livemathematicianbench', 'searchqa'})
TEXT_REACT_BENCHMARKS = frozenset({'alfworld'})

INITIAL_STATE: dict[str, Any] = {
    'skills': '',
    'skill_entries': [],
    'omit_initial_skill': True,
    'workflow': {},
    'adapter': None,
}

PROFILES: dict[str, dict[str, Any]] = {
    TRACE2SKILL_ALIGNED: {
        'protocol_name': TRACE2SKILL_ALIGNED,
        'send_seed': False,
        'serving': {
            'engine': 'vllm',
            'max_model_len': MAX_CONTEXT_TOKENS,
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


def active_protocol_name() -> str | None:
    value = os.environ.get(PROTOCOL_ENV, '').strip()
    if not value:
        return None
    if value not in PROFILES:
        raise ValueError(
            f'Unsupported {PROTOCOL_ENV}={value!r}; expected one of {sorted(PROFILES)}'
        )
    return value


def active_profile() -> dict[str, Any] | None:
    name = active_protocol_name()
    if name is None:
        return None
    profile = deepcopy(PROFILES[name])
    max_len_override = os.environ.get('LAYEREVO_MAX_MODEL_LEN', '').strip()
    if max_len_override.isdigit() and int(max_len_override) > 0:
        profile['serving']['max_model_len'] = int(max_len_override)
    return profile


def effective_max_context_tokens(profile: dict[str, Any] | None = None) -> int:
    prof = profile if profile is not None else active_profile()
    if prof is not None:
        return int(prof['serving']['max_model_len'])
    override = os.environ.get('LAYEREVO_MAX_MODEL_LEN', '').strip()
    if override.isdigit() and int(override) > 0:
        return int(override)
    return MAX_CONTEXT_TOKENS


def actor_sampling_spec(
    benchmark: str | None = None,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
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
        'protocol_name': prof['protocol_name'],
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
        'protocol_name': prof['protocol_name'],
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


def sanitize_actor_payload(
    payload: dict[str, Any],
    *,
    benchmark: str | None = None,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply unified decoding policy to an actor chat-completion request."""
    prof = profile if profile is not None else active_profile()
    request = deepcopy(payload)
    if prof is None:
        request['temperature'] = 1.0
        request['top_p'] = 1.0
        request['presence_penalty'] = 0.0
        extra = dict(request.get('extra_body') or {})
        extra.pop('top_k', None)
        chat_kwargs = dict(extra.get('chat_template_kwargs') or {})
        chat_kwargs['enable_thinking'] = False
        extra['chat_template_kwargs'] = chat_kwargs
        request['extra_body'] = extra
        return request

    actor = actor_sampling_spec(benchmark, prof)
    request['temperature'] = actor['temperature']
    request['top_p'] = actor['top_p']
    request['presence_penalty'] = actor['presence_penalty']
    if actor['max_tokens'] is None:
        request.pop('max_tokens', None)
        request.pop('max_completion_tokens', None)
    else:
        request['max_completion_tokens'] = int(actor['max_tokens'])
        request.pop('max_tokens', None)
    if not actor['send_seed']:
        request.pop('seed', None)
    if actor['stop_sequences']:
        request['stop'] = list(actor['stop_sequences'])
    else:
        request.pop('stop', None)
    extra = dict(request.get('extra_body') or {})
    extra['top_k'] = actor['top_k']
    extra['min_p'] = actor['min_p']
    extra['repetition_penalty'] = actor['repetition_penalty']
    chat_kwargs = dict(extra.get('chat_template_kwargs') or {})
    chat_kwargs['enable_thinking'] = actor['enable_thinking']
    extra['chat_template_kwargs'] = chat_kwargs
    request['extra_body'] = extra
    return request


def sanitize_optimizer_payload(
    payload: dict[str, Any],
    *,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply unified decoding policy to an optimizer chat-completion request."""
    prof = profile if profile is not None else active_profile()
    cleaned = deepcopy(payload)
    if prof is not None:
        opt = optimizer_sampling_spec(prof)
        assert opt is not None
        cleaned['temperature'] = float(opt['temperature'])
        cleaned['top_p'] = float(opt['top_p'])
        cleaned['presence_penalty'] = float(opt['presence_penalty'])
        if opt.get('max_tokens') is None:
            cleaned.pop('max_tokens', None)
            cleaned.pop('max_completion_tokens', None)
        else:
            cleaned['max_completion_tokens'] = int(opt['max_tokens'])
        if not opt.get('send_seed', True):
            cleaned.pop('seed', None)
        extra = dict(cleaned.get('extra_body') or {})
        extra['top_k'] = int(opt['top_k'])
        extra['min_p'] = float(opt['min_p'])
        extra['repetition_penalty'] = float(opt['repetition_penalty'])
        chat_kwargs = dict(extra.get('chat_template_kwargs') or {})
        chat_kwargs['enable_thinking'] = bool(opt['enable_thinking'])
        extra['chat_template_kwargs'] = chat_kwargs
        cleaned['extra_body'] = extra
        return cleaned

    cleaned['temperature'] = 1.0
    cleaned['top_p'] = 1.0
    cleaned['presence_penalty'] = 0.0
    extra = dict(cleaned.get('extra_body') or {})
    extra.pop('top_k', None)
    chat_kwargs = dict(extra.get('chat_template_kwargs') or {})
    chat_kwargs['enable_thinking'] = False
    extra['chat_template_kwargs'] = chat_kwargs
    cleaned['extra_body'] = extra
    return cleaned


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


def split_file_path(benchmark: str) -> Path:
    if benchmark not in BENCHMARK_COUNTS:
        raise ValueError(f'Unknown benchmark: {benchmark}')
    override = (
        os.environ.get(f'LAYEREVO_SPLIT_FILE_{benchmark.upper()}', '').strip()
        or os.environ.get('LAYEREVO_SPLIT_FILE', '').strip()
    )
    if override:
        path = Path(override)
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()
    return REPO_ROOT / 'configs' / 'splits' / f'{benchmark}.json'


def load_splits(benchmark: str) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Load and validate disjoint train/val/test splits for a benchmark."""
    if benchmark not in BENCHMARK_COUNTS:
        raise ValueError(f'Unknown benchmark: {benchmark}')
    override = (
        os.environ.get(f'LAYEREVO_SPLIT_FILE_{benchmark.upper()}', '').strip()
        or os.environ.get('LAYEREVO_SPLIT_FILE', '').strip()
    )
    split_path = split_file_path(benchmark)
    raw = read_json(split_path)
    split_obj = raw['splits'] if isinstance(raw, dict) and isinstance(raw.get('splits'), dict) else raw
    splits = {k: [str(x) for x in split_obj[k]] for k in ('train', 'val', 'test')}
    groups = [splits[k] for k in ('train', 'val', 'test')]

    if override:
        if any(len(g) == 0 for g in groups):
            raise ValueError(f'Override split file {split_path} has an empty split')
    else:
        if [len(x) for x in groups] != BENCHMARK_COUNTS[benchmark]:
            raise ValueError(
                f'Unexpected split sizes for {benchmark}: {[len(x) for x in groups]} != {BENCHMARK_COUNTS[benchmark]}'
            )

    ids = [x for group in groups for x in group]
    if len(ids) != len(set(ids)):
        raise ValueError(f'Splits for {benchmark} overlap or contain duplicate IDs')

    if not override:
        return splits, {}

    try:
        rel_path = str(split_path.relative_to(REPO_ROOT))
    except ValueError:
        rel_path = str(split_path)
    return splits, {
        'split_file': rel_path,
        'split_sha256': file_sha256(split_path),
    }


def make_empty_state(skill_text: str = '') -> dict[str, Any]:
    """Construct a clean L1-only state with empty initial skill and L2 disabled."""
    return {
        **deepcopy(INITIAL_STATE),
        'skills': str(skill_text or ''),
        'skill_entries': [],
        'omit_initial_skill': True,
        'workflow': {},
        'adapter': None,
    }
