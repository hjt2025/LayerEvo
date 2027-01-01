"""Unified evaluation, decoding, and split protocol shared by LayerEvo and baselines.

Evaluation protocol:
- Context window: 49,152 tokens (48K), reserve 512 tokens.
- Clean stochastic decoding: temperature=1.0, top_p=1.0, presence_penalty=0.0,
  no top_k, enable_thinking=False.
- Empty initial skill (S_0 = "") with omit_initial_skill=True.
- Pinned disjoint train/val/test splits across all 6 benchmarks (configs/splits/*.json).
- Strict validation-only selection using unrounded Val Avg@8 (test_used_for_selection=False).
- Final test reporting uses full Test Avg@8 only (no single-sample test shortcuts).
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from layerevo.io import REPO_ROOT, file_sha256, read_json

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
    'livemathematicianbench': [18, 9, 65],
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

INITIAL_STATE: dict[str, Any] = {
    'skills': '',
    'skill_entries': [],
    'omit_initial_skill': True,
    'workflow': {},
    'adapter': None,
}

EVAL_SAMPLES = 8


def evaluation_samples(split: str, samples: int | None = None) -> int:
    if split not in ('val', 'test'):
        raise ValueError(f'Expected a validation or test split, got {split!r}')
    if samples is not None and samples != EVAL_SAMPLES:
        raise ValueError(f'Protocol forbids non-Avg@{EVAL_SAMPLES} {split} evaluation (got samples={samples})')
    return EVAL_SAMPLES


def sampling_spec() -> dict[str, Any]:
    """Shared by the actor, the skill optimizer and the training rollout."""
    return {
        'temperature': 1.0,
        'top_p': 1.0,
        'presence_penalty': 0.0,
        'top_k': None,
        'enable_thinking': False,
    }


def verl_sampling() -> dict[str, Any]:
    """vLLM uses -1 for unrestricted top-k. Thinking is set on the chat template."""
    params = sampling_spec()
    params.pop('enable_thinking')
    params['top_k'] = -1
    return params


def sanitize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Apply the same decoding policy to all OpenAI-compatible requests."""
    request = deepcopy(payload)
    params = sampling_spec()
    extra = dict(request.get('extra_body') or {})
    chat = dict(extra.get('chat_template_kwargs') or {})
    chat['enable_thinking'] = params.pop('enable_thinking')
    params.pop('top_k')
    for key in (*params, 'top_k', 'min_p', 'repetition_penalty', 'enable_thinking'):
        request.pop(key, None)
        extra.pop(key, None)
    extra['chat_template_kwargs'] = chat
    return {**request, **params, 'extra_body': extra}


def split_file_path(benchmark: str) -> Path:
    if benchmark not in BENCHMARK_COUNTS:
        raise ValueError(f'Unknown benchmark: {benchmark}')
    return REPO_ROOT / 'configs' / 'splits' / f'{benchmark}.json'


def load_splits(benchmark: str) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Load the pinned, disjoint train/val/test IDs and their provenance."""
    path = split_file_path(benchmark)
    raw = read_json(path)
    splits = {k: [str(x) for x in raw[k]] for k in ('train', 'val', 'test')}
    counts = [len(group) for group in splits.values()]
    if counts != BENCHMARK_COUNTS[benchmark]:
        raise ValueError(f'Unexpected split sizes for {benchmark}: {counts} != {BENCHMARK_COUNTS[benchmark]}')
    ids = [item for group in splits.values() for item in group]
    if len(set(ids)) != len(ids):
        raise ValueError(f'Splits for {benchmark} overlap or contain duplicate IDs')
    return splits, {
        'split_file': str(path.relative_to(REPO_ROOT)),
        'split_sha256': file_sha256(path),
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
