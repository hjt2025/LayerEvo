"""LayerEvo unified 5-stage hierarchical self-evolution controller.

Architecture:
- L1 (Static Semantic Skills): Domain-neutral reflection + epoch-level global outline +
  parallel per-section skill materialization (or optional serial mode) under strict
  environment-contract validation and anti-deletion guards.
- L2 (Episodic Case Memory): Weighted dual-channel hybrid fusion
  (0.6 * cosine + 0.4 * bm25_norm), ranked top-2 distinct training tasks with
  max_failed=1, and 3-tier retrieval gating (off / top2 [min_fused=0.0] / gated [min_fused=0.40]).
- L3 (Parametric Consolidation): Fixed-context multi-turn VERL V1 + FSDP2 + vLLM +
  FlashAttention 2 LoRA GRPO with episode-equal loss and zero-advantage group filtering.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
import hashlib
import importlib
import math
import os
from pathlib import Path
import time

from layerevo.io import read_json, write_json
from layerevo.l2.retrieval import SELECTION_MODE as L2_SELECTION_MODE
from layerevo.protocol import (
    BENCHMARK_COUNTS as COUNTS,
    INITIAL_STATE,
    PRIMARY_METRIC,
    SINGLE_TURN_BENCHMARKS as SINGLE_TURN,
    active_profile,
    actor_sampling_spec,
    effective_max_context_tokens,
    load_splits,
    optimizer_sampling_spec,
)

L2_TIMING_ENV = 'LAYEREVO_L2_TIMING'
L1_MODE_ENV = 'LAYEREVO_L1_MODE'

L2_ALPHA = 0.6
L2_GATED_MIN_FUSED = 0.40
L2_TOP2_MIN_FUSED = 0.0
L2_ALLOWED_MIN_FUSED = (L2_TOP2_MIN_FUSED, L2_GATED_MIN_FUSED)
L2_TOP_K = 2
L2_MAX_FAILED = 1

TIER_RANK = {'RL': 4, 'L1+L2': 3, 'L1': 2, 'L2': 1, 'RAW': 0}
ARM_TIE_PRIORITY = {
    'l1_l2_dynamic': 6,
    'l1_l2_dynamic_top2': 5,
    'l1_l2_static': 4,
    'l1_l2_static_top2': 3,
    'l1_only': 2,
    'l2_only': 1,
    'raw': 0,
}

LOCKED_RL_HYPERPARAMS = {
    'livemathematicianbench': {
        'train_batch_size': 5,
        'ppo_mini_batch_size': 5,
        'learning_rate': 1.5e-5,
        'beta': 0.02,
        'epochs': 3,
        'default_mbs': 1,
        'default_logp_mbs': 1,
    },
    'alfworld': {
        'train_batch_size': 13,
        'ppo_mini_batch_size': 13,
        'learning_rate': 2.0e-5,
        'beta': 0.02,
        'epochs': 3,
        'default_mbs': 1,
        'default_logp_mbs': 1,
    },
    'searchqa': {
        'train_batch_size': 20,
        'ppo_mini_batch_size': 10,
        'learning_rate': 1.5e-5,
        'beta': 0.02,
        'epochs': 3,
        'default_mbs': 2,
        'default_logp_mbs': 4,
    },
    'docvqa': {
        'train_batch_size': 1,
        'ppo_mini_batch_size': 1,
        'learning_rate': 5.0e-6,
        'beta': 0.02,
        'epochs': 3,
        'default_mbs': 2,
        'default_logp_mbs': 2,
    },
    'spreadsheetbench': {
        'train_batch_size': 16,
        'ppo_mini_batch_size': 8,
        'learning_rate': 1.5e-5,
        'beta': 0.02,
        'epochs': 3,
        'default_mbs': 1,
        'default_logp_mbs': 2,
    },
    'officeqa': {
        'train_batch_size': 5,
        'ppo_mini_batch_size': 5,
        'learning_rate': 1.5e-5,
        'beta': 0.02,
        'epochs': 3,
        'default_mbs': 1,
        'default_logp_mbs': 2,
    },
}

_RUNTIME_L2_KEYS = (
    '_case_memory_file',
    '_case_memory_sha256',
    '_case_memory_dynamic',
    '_case_memory_index',
    '_case_memory_index_sha256',
    '_frozen_index',
    '_actor_model',
)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, '').strip()
    return float(raw) if raw else float(default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, '').strip()
    return int(raw) if raw else int(default)


def specification(benchmark: str) -> dict:
    if benchmark not in COUNTS:
        raise ValueError(f'Unknown benchmark: {benchmark}')
    splits, split_meta = load_splits(benchmark)

    default_timing = 'static' if benchmark in SINGLE_TURN else 'dynamic'
    l2_timing = os.environ.get(L2_TIMING_ENV, default_timing)
    if l2_timing not in {'static', 'dynamic'} or (benchmark in SINGLE_TURN and l2_timing == 'dynamic'):
        raise ValueError(f'Unsupported L2 timing for {benchmark}: {l2_timing}')

    profile = active_profile()
    max_context_tokens = effective_max_context_tokens(profile)

    l1_mode = os.environ.get(L1_MODE_ENV, 'parallel').strip() or 'parallel'
    if l1_mode not in {'parallel', 'serial'}:
        raise ValueError(f'Unsupported L1 mode: {l1_mode!r} (expected parallel or serial)')

    profile_fields = (
        {
            'protocol_name': profile['protocol_name'],
            'serving': deepcopy(profile['serving']),
            'optimizer_sampling': optimizer_sampling_spec(profile),
            'harness': deepcopy(profile['harness']),
        }
        if profile is not None
        else {}
    )

    hp = LOCKED_RL_HYPERPARAMS[benchmark]
    tbs = _env_int('LAYEREVO_TRAIN_BATCH_SIZE', hp['train_batch_size'])
    ppo_mini = _env_int('LAYEREVO_PPO_MINI_BATCH_SIZE', hp['ppo_mini_batch_size'])
    lr = _env_float('LAYEREVO_LEARNING_RATE', hp['learning_rate'])
    beta = _env_float('LAYEREVO_BETA', hp['beta'])
    epochs = _env_int('LAYEREVO_RL_EPOCHS', hp['epochs'])

    return {
        **profile_fields,
        'benchmark': benchmark,
        **split_meta,
        'splits': splits,
        'cold_start_rounds': 1,
        'joint_depth': 3,
        'rl_epochs': epochs,
        'rollouts_per_train_task': 8,
        'val_samples': 8,
        'test_samples': 8,
        'allow_single_sample_test': False,
        'seed': _env_int('LAYEREVO_SEED', 42),
        'max_context_tokens': max_context_tokens,
        'sampling': actor_sampling_spec(benchmark, profile),
        'l1': {
            'mode': l1_mode,
            'method': (
                'epoch-level global outline with parallel per-section skill materialization'
                if l1_mode == 'parallel'
                else 'serial domain-neutral reflection and capability-scoped skill edits'
            ),
            'repair_outline_coverage': True,
            'contract_validation': True,
            'generalization_policy': True,
            'max_skill_characters': 8000,
            'max_single_skill_characters': 1200,
            'max_skill_steps': 8,
            'max_skill_actions': 1,
            'success_only': True,
        },
        'l2': {
            'timing': l2_timing,
            'injection': 'initial' if l2_timing == 'static' else 'append_to_feedback',
            'selection': L2_SELECTION_MODE,
            'policy_name': 'gated_weighted_fusion',
            'alpha': L2_ALPHA,
            'min_fused': L2_GATED_MIN_FUSED,
            'top_k': L2_TOP_K,
            'max_failed': L2_MAX_FAILED,
            'same_task_excluded': True,
            'static_fallback_allowed': False,
            'embedding_model': 'Qwen/Qwen3-Embedding-0.6B',
        },
        'rl': {
            'executor': 'verl_vllm_fa2',
            'rollout_format': 'whole_trajectory',
            'attention_backend': 'flash_attention_2',
            'loss_aggregation': 'episode_equal',
            'filter_zero_advantage_groups': True,
            'freeze_l1_l2': True,
            'rollback': False,
            'epochs': epochs,
            'train_batch_size': tbs,
            'ppo_mini_batch_size': ppo_mini,
            'default_mbs': hp['default_mbs'],
            'default_logp_mbs': hp['default_logp_mbs'],
            'learning_rate': lr,
            'beta': beta,
            'lora_rank': 16,
            'lora_alpha': 32,
            'lora_target_modules': 'all-linear',
            'lora_exclude_modules': os.environ.get('LAYEREVO_LORA_EXCLUDE_MODULES', '.*visual.*'),
        },
        'stage5': {
            'include_internalization': True,
            'include_l1_l3_ablation': True,
            'test_samples': 8,
        },
        'spreadsheet_prompt': {
            'official_template': 'PROMPT_NO_DF_RCT_FORMAT',
            'include_instruction_type': True,
            'max_context_tokens': max_context_tokens,
            'max_completion_tokens': 4096,
        },
        'validation_metric': PRIMARY_METRIC[benchmark],
        'validation_aggregation': 'avg@8',
        'selection': (
            'strict unrounded val avg@8 selection across pre-RL and RL pools '
            '(test_used_for_selection=False, no single-sample test); ties prefer RL > L1+L2 > L1 > L2 > RAW, '
            'then earlier round, then stable arm/node ID'
        ),
    }


def score(summary: dict, spec: dict, split: str, samples: int | None = None) -> float:
    expected_samples = spec['val_samples'] if split == 'val' else spec['test_samples']
    if samples is not None:
        if split == 'test' and int(samples) != spec['test_samples']:
            raise ValueError(
                f'Protocol forbids non-Avg@{spec["test_samples"]} test evaluation (got samples={samples})'
            )
        expected_samples = int(samples)
    expected_total = len(spec['splits'][split]) * expected_samples
    if (
        summary.get('state') != 'complete'
        or summary.get('errors') != 0
        or summary.get('total') != expected_total
    ):
        raise ValueError(
            f'Evaluation incomplete or contains infrastructure errors '
            f'(split={split}, expected_total={expected_total}, got={summary.get("total")}, '
            f'errors={summary.get("errors")})'
        )
    value = summary[spec['validation_metric']]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError('Metric must be finite and on the 0..1 scale')
    return float(value)


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def validate_state(
    state: dict,
    spec: dict,
    *,
    rl: bool = False,
    require_l1: bool = True,
    require_l2: bool = True,
    expected_l2_timing: str | None = None,
) -> None:
    train = set(spec['splits']['train'])
    skills = state.get('skills', '')
    if require_l1:
        if not skills.strip():
            raise ValueError('Nonempty L1 skill is required for this state')
        max_chars = spec['l1']['max_skill_characters']
        if len(skills) > max_chars:
            raise ValueError(f'L1 skill exceeds budget ({len(skills)} > {max_chars})')
        if not _is_sha256(state.get('skill_sha256', '')):
            raise ValueError('Missing frozen asset digest: skill_sha256')
        if not rl:
            l1_ids = state.get('l1_training_task_ids')
            if not l1_ids or not set(l1_ids) <= train:
                raise ValueError('Missing provenance or held-out task in l1_training_task_ids')
    if require_l2:
        if not state.get('skill_memory_path'):
            raise ValueError('Training case bank path is mandatory when L2 is enabled')
        bank_ids = state.get('bank_task_ids')
        if not bank_ids or not set(bank_ids) <= train:
            raise ValueError('Missing provenance or held-out task in bank_task_ids')
        target_timing = expected_l2_timing or spec['l2']['timing']
        if state.get('l2_timing') != target_timing:
            raise ValueError(f'L2 timing mismatch: expected {target_timing!r}, got {state.get("l2_timing")!r}')
        if state.get('embedding_model') != spec['l2']['embedding_model']:
            raise ValueError('Qwen3-Embedding-0.6B is mandatory')
        if state.get('l2_selection_mode') != spec['l2']['selection']:
            raise ValueError(
                f'L2 selection mode must be {spec["l2"]["selection"]!r}; got {state.get("l2_selection_mode")!r}'
            )
        if not math.isclose(float(state.get('l2_alpha', -1.0)), float(spec['l2']['alpha']), abs_tol=1e-9):
            raise ValueError(f'L2 alpha must be {spec["l2"]["alpha"]}')
        if not any(
            math.isclose(float(state.get('l2_min_fused', -1.0)), v, abs_tol=1e-9)
            for v in L2_ALLOWED_MIN_FUSED
        ):
            raise ValueError(
                f'L2 min_fused must be in {L2_ALLOWED_MIN_FUSED}; got {state.get("l2_min_fused")!r}'
            )
        if int(state.get('l2_max_failed', -1)) != int(spec['l2']['max_failed']):
            raise ValueError(f'L2 max_failed must be {spec["l2"]["max_failed"]}')
        for key in ('bank_sha256', 'index_sha256'):
            if not _is_sha256(state.get(key, '')):
                raise ValueError('Missing frozen asset digest: ' + key)
    if rl:
        rl_ids = state.get('rl_training_task_ids')
        if not rl_ids or not set(rl_ids) <= train:
            raise ValueError('Missing provenance or held-out task in rl_training_task_ids')
        no_update = (
            state.get('rl_no_effective_update') is True
            and state.get('verl_boundary_step') is not None
            and state.get('verl_export_receipt', {}).get('step') == state['verl_boundary_step']
        )
        if not state.get('adapter') and not no_update:
            raise ValueError('RL checkpoint must identify its adapter')
        if state.get('rl_executor') != spec['rl']['executor']:
            raise ValueError(f'RL must use {spec["rl"]["executor"]}; got {state.get("rl_executor")!r}')


def l1_only_state(state: dict, *, keep_adapter: bool = True) -> dict:
    cleaned = deepcopy(state)
    if not keep_adapter:
        cleaned['adapter'] = None
    cleaned['use_l1'] = True
    cleaned['use_l2'] = False
    cleaned['l2_timing'] = 'off'
    for key in _RUNTIME_L2_KEYS:
        cleaned.pop(key, None)
    return cleaned


def raw_state(*, adapter: str | None = None) -> dict:
    state = deepcopy(INITIAL_STATE)
    state['skills'] = ''
    state['skill_entries'] = []
    state['skill_sha256'] = hashlib.sha256(b'').hexdigest()
    state['omit_initial_skill'] = True
    state['workflow'] = {}
    state['use_l1'] = False
    state['use_l2'] = False
    state['l2_timing'] = 'off'
    for key in _RUNTIME_L2_KEYS:
        state.pop(key, None)
    if adapter:
        state['adapter'] = adapter
    else:
        state.pop('adapter', None)
    return state


def arm_state_from_base(base_state: dict, arm_cfg: dict, *, adapter: str | None = None) -> dict:
    if not arm_cfg['use_l1'] and not arm_cfg['use_l2']:
        return raw_state(adapter=adapter)
    if arm_cfg['use_l1'] and not arm_cfg['use_l2']:
        state = l1_only_state(base_state, keep_adapter=False)
        if adapter:
            state['adapter'] = adapter
        else:
            state.pop('adapter', None)
        return state

    state = deepcopy(base_state)
    state['use_l1'] = bool(arm_cfg['use_l1'])
    state['use_l2'] = True
    state['l2_timing'] = arm_cfg['l2_timing']
    state['l2_min_fused'] = float(
        arm_cfg.get('l2_min_fused', base_state.get('l2_min_fused', L2_GATED_MIN_FUSED))
    )
    if not arm_cfg['use_l1']:
        state['skills'] = ''
        state['skill_entries'] = []
        state['skill_sha256'] = hashlib.sha256(b'').hexdigest()
    for key in (
        '_case_memory_file',
        '_case_memory_sha256',
        '_case_memory_dynamic',
        '_case_memory_index',
        '_case_memory_index_sha256',
        '_actor_model',
    ):
        state.pop(key, None)
    if adapter:
        state['adapter'] = adapter
    else:
        state.pop('adapter', None)
    return state


def build_internalization_state(best_rl_state: dict) -> dict:
    adapter = best_rl_state.get('adapter')
    if not adapter:
        raise ValueError('Internalization requires a non-empty RL LoRA adapter path')
    return raw_state(adapter=adapter)


def choose_l1_l2(nodes: list[dict]) -> dict:
    if not nodes:
        raise ValueError('No L1+L2 candidates to select from')
    for node in nodes:
        if node.get('tier', 'L1+L2') != 'L1+L2':
            raise ValueError('Intermediate L1+L2 selection accepts L1+L2 nodes only')
    return min(nodes, key=lambda n: (-float(n['val_score']), int(n['round']), str(n['id'])))


def select_best_by_val(candidates: list[dict]) -> dict:
    if not candidates:
        raise ValueError('Empty candidate pool')
    for c in candidates:
        if 'val_score' not in c or c['val_score'] is None:
            raise ValueError(f'Candidate missing val_score: {c.get("id")}')
    return max(
        candidates,
        key=lambda c: (
            float(c['val_score']),
            TIER_RANK.get(c.get('tier', 'RAW'), 0),
            -int(c.get('round', 0)),
            ARM_TIE_PRIORITY.get(c.get('arm', ''), -1),
            str(c.get('id', '')),
        ),
    )


def successors(parent: dict, child: dict, depth: int) -> list[dict]:
    if depth == 3:
        return []
    continued = {'id': child['id'] + '-keep', 'source': child}
    if child['val_score'] < parent['val_score']:
        return [{'id': child['id'] + '-retry', 'source': parent}, continued]
    return [continued]


def _frozen_guard_keys(arm_cfg: dict) -> tuple[str, ...]:
    keys = ['skills', 'skill_sha256', 'l2_timing']
    if arm_cfg['use_l2']:
        keys.extend(['bank_sha256', 'index_sha256', 'l2_selection_mode', 'l2_alpha', 'l2_min_fused', 'l2_max_failed'])
    return tuple(keys)


def run_l1_l3_ablation(root: Path, spec: dict, backend, *, main_summary: dict | None = None) -> dict:
    """Stage 5 L1+L3 ablation: freeze selected L1 skills, disable L2 completely, Val@8 select + Test@8."""
    root = Path(root)
    sel12 = read_json(root / 'selected_l1_l2.json')
    base_state = sel12['state']
    val_pre_rl = read_json(root / 'val_pre_rl/selection.json')
    l1_val_score = float(val_pre_rl['pre_rl_val_scores']['l1_only'])
    l1_test_path = root / 'test_avg8/l1_only/response.json'
    if not l1_test_path.is_file():
        raise ValueError(f'Missing Stage 5 l1_only Test@8 receipt at {l1_test_path}')
    l1_test_sum = read_json(l1_test_path)
    l1_test_score = score(l1_test_sum, spec, 'test', samples=8)

    ablation_dir = root / 'l1_only_rl'
    ablation_dir.mkdir(parents=True, exist_ok=True)

    if val_pre_rl.get('selected_pre_rl_arm') == 'l1_only' and main_summary is not None:
        reused = {
            'state': 'complete',
            'ablation': 'l1_only_rl',
            'benchmark': spec['benchmark'],
            'metric': spec['validation_metric'],
            'reused_from_main_rl': True,
            'l2_timing': 'off',
            'use_l2': False,
            'test_used_for_selection': False,
            'skill_sha256': base_state['skill_sha256'],
            'val_avg8': {'l1_only': l1_val_score, **main_summary['rl_val_avg8']},
            'best_rl': deepcopy(main_summary['best_rl']),
            'selected_final': (
                deepcopy(main_summary['selected_final'])
                if main_summary['selected_final']['tier'] in {'RL', 'L1'}
                else {'id': 'l1_only', 'arm': 'l1_only', 'tier': 'L1', 'round': 0, 'val_score': l1_val_score}
            ),
            'test_avg8': {
                'l1_only': l1_test_score,
                'best_rl': main_summary['test_avg8']['best_rl_with_context'],
                'final': (
                    main_summary['test_avg8']['best_rl_with_context']
                    if main_summary['best_rl']['val_score'] >= l1_val_score
                    else l1_test_score
                ),
            },
            'errors': {
                'l1_only': l1_test_sum.get('errors', -1),
                'best_rl': main_summary['errors']['best_rl_with_context'],
                'final': (
                    main_summary['errors']['best_rl_with_context']
                    if main_summary['best_rl']['val_score'] >= l1_val_score
                    else l1_test_sum.get('errors', -1)
                ),
            },
            'time': time.time(),
        }
        write_json(ablation_dir / 'summary.json', reused)
        return reused

    def call_ablation(operation: str, name: str, **payload):
        folder = root / name
        request = {
            'operation': operation,
            'benchmark': spec['benchmark'],
            'workdir': str(folder.resolve()),
            'protocol': deepcopy(spec),
            **deepcopy(payload),
        }
        folder.mkdir(parents=True, exist_ok=True)
        req_path, result_path = folder / 'request.json', folder / 'response.json'
        if req_path.exists() and read_json(req_path) != request:
            raise ValueError('Cached L1+L3 backend request differs: ' + name)
        write_json(req_path, request)
        if result_path.exists():
            return read_json(result_path)
        response = backend.execute(deepcopy(request))
        if operation == 'rl_epoch':
            validate_state(response, spec, rl=True, require_l1=True, require_l2=False, expected_l2_timing='off')
            for key in ('skills', 'skill_sha256', 'l2_timing'):
                if response.get(key) != payload['frozen_l1_l2'].get(key):
                    raise ValueError('L1+L3 RL changed frozen L1 state: ' + key)
        elif operation == 'evaluate':
            score(response, spec, payload['split'], samples=payload['samples'])
        write_json(result_path, response)
        return response

    frozen_l1 = l1_only_state(base_state, keep_adapter=False)
    l1_cfg = {'tier': 'L1', 'use_l1': True, 'use_l2': False, 'l2_timing': 'off'}
    candidates = [{
        'id': 'l1_only', 'arm': 'l1_only', 'tier': 'L1', 'round': 0,
        'val_score': l1_val_score, 'adapter': None, 'state': frozen_l1,
    }]
    rl_candidates = []
    current = deepcopy(frozen_l1)
    for ep in range(1, spec['rl_epochs'] + 1):
        current = call_ablation(
            'rl_epoch', f'l1_only_rl/rl/epoch{ep:02d}',
            parent_state=current, frozen_l1_l2=frozen_l1, arm_cfg=l1_cfg, rl_subdir='l1_only_rl/rl',
            train_ids=spec['splits']['train'], epoch=ep, seed=spec['seed'] + ep,
            samples=spec['rollouts_per_train_task'], continue_optimizer=True, update_l1=False, update_l2=False,
        )
        vsum = call_ablation(
            'evaluate', f'l1_only_rl/rl/epoch{ep:02d}/val',
            state=deepcopy(current), ids=spec['splits']['val'], train_ids=spec['splits']['train'],
            split='val', samples=spec['val_samples'], use_l1=True, use_l2=False, l2_timing='off',
            learn=False, write_memory=False,
        )
        vscore = score(vsum, spec, 'val', samples=spec['val_samples'])
        row = {
            'id': f'rl{ep}', 'arm': f'l1_only+rl{ep}', 'tier': 'RL', 'round': ep,
            'val_score': vscore, 'adapter': current.get('adapter'), 'state': current,
        }
        rl_candidates.append(row)
        candidates.append(row)

    best_rl = select_best_by_val(rl_candidates)
    selected_final = select_best_by_val(candidates)
    write_json(ablation_dir / 'selected_final.json', {
        'id': selected_final['id'], 'arm': selected_final['arm'], 'tier': selected_final['tier'],
        'round': selected_final['round'], 'val_score': selected_final['val_score'],
        'best_rl_id': best_rl['id'], 'best_rl_val_score': best_rl['val_score'], 'test_used_for_selection': False,
    })

    best_rl_test_sum = call_ablation(
        'evaluate', 'l1_only_rl/test_avg8/best_rl',
        state=deepcopy(best_rl['state']), ids=spec['splits']['test'], train_ids=spec['splits']['train'],
        split='test', samples=spec['test_samples'], use_l1=True, use_l2=False, l2_timing='off',
        learn=False, write_memory=False,
    )
    best_rl_test_score = score(best_rl_test_sum, spec, 'test', samples=spec['test_samples'])

    if selected_final['id'] == best_rl['id']:
        final_test_sum, final_test_score = best_rl_test_sum, best_rl_test_score
        final_test_source = str((root / 'l1_only_rl/test_avg8/best_rl/response.json').resolve())
    else:
        final_test_sum, final_test_score = l1_test_sum, l1_test_score
        final_test_source = str(l1_test_path.resolve())

    result = {
        'state': 'complete', 'ablation': 'l1_only_rl', 'benchmark': spec['benchmark'],
        'metric': spec['validation_metric'], 'reused_from_main_rl': False, 'l2_timing': 'off', 'use_l2': False,
        'test_used_for_selection': False, 'skill_sha256': base_state['skill_sha256'],
        'val_avg8': {c['id']: c['val_score'] for c in candidates},
        'best_rl': {k: best_rl.get(k) for k in ('id', 'arm', 'round', 'val_score', 'adapter')},
        'selected_final': {k: selected_final.get(k) for k in ('id', 'arm', 'tier', 'round', 'val_score')},
        'test_avg8': {'l1_only': l1_test_score, 'best_rl': best_rl_test_score, 'final': final_test_score},
        'sources': {
            'l1_only': str(l1_test_path.resolve()),
            'best_rl': str((root / 'l1_only_rl/test_avg8/best_rl/response.json').resolve()),
            'final': final_test_source,
        },
        'errors': {
            'l1_only': l1_test_sum.get('errors', -1),
            'best_rl': best_rl_test_sum.get('errors', -1),
            'final': final_test_sum.get('errors', -1),
        },
        'time': time.time(),
    }
    write_json(ablation_dir / 'summary.json', result)
    return result


def run_l2_l3_ablation(root: Path, spec: dict, backend, *, main_summary: dict | None = None) -> dict:
    """Stage 5 L2+L3 ablation: strip L1 skills, freeze Stage-1 L2 case bank/policy, Val@8 select + Test@8."""
    root = Path(root)
    sel12 = read_json(root / 'selected_l1_l2.json')
    base_state = sel12['state']
    val_pre_rl = read_json(root / 'val_pre_rl/selection.json')
    l2_only_timing = str(val_pre_rl.get('l2_only_timing') or spec['l2']['timing'])
    l2_only_min_fused = float(val_pre_rl.get('l2_only_min_fused', spec['l2']['min_fused']))
    l2_val_score = float(val_pre_rl['pre_rl_val_scores']['l2_only'])

    l2_test_rel = (
        'test_avg8/l2_only_top2/response.json'
        if math.isclose(l2_only_min_fused, L2_TOP2_MIN_FUSED, abs_tol=1e-9)
        else 'test_avg8/l2_only/response.json'
    )
    l2_test_path = root / l2_test_rel
    if not l2_test_path.is_file() and main_summary is not None:
        src = (main_summary.get('sources') or {}).get('l2_only')
        if src and Path(src).is_file():
            l2_test_path = Path(src)
    if not l2_test_path.is_file():
        fallback = root / 'test_avg8/l2_only/response.json'
        if fallback.is_file():
            l2_test_path = fallback
    if not l2_test_path.is_file():
        raise ValueError(f'Missing Stage 5 l2_only Test@8 receipt at {root / l2_test_rel}')
    l2_test_sum = read_json(l2_test_path)
    l2_test_score = score(l2_test_sum, spec, 'test', samples=8)

    ablation_dir = root / 'l2_only_rl'
    ablation_dir.mkdir(parents=True, exist_ok=True)

    if val_pre_rl.get('selected_pre_rl_arm') == 'l2_only' and main_summary is not None:
        reused = {
            'state': 'complete', 'ablation': 'l2_only_rl', 'benchmark': spec['benchmark'],
            'metric': spec['validation_metric'], 'reused_from_main_rl': True,
            'use_l1': False, 'use_l2': True, 'l2_timing': l2_only_timing, 'l2_min_fused': l2_only_min_fused,
            'test_used_for_selection': False, 'bank_sha256': base_state['bank_sha256'],
            'index_sha256': base_state['index_sha256'],
            'val_avg8': {'l2_only': l2_val_score, **main_summary['rl_val_avg8']},
            'best_rl': deepcopy(main_summary['best_rl']),
            'selected_final': (
                deepcopy(main_summary['selected_final'])
                if main_summary['selected_final']['tier'] in {'RL', 'L2'}
                else {'id': 'l2_only', 'arm': 'l2_only', 'tier': 'L2', 'round': 0, 'val_score': l2_val_score}
            ),
            'test_avg8': {
                'l2_only': l2_test_score,
                'best_rl': main_summary['test_avg8']['best_rl_with_context'],
                'final': (
                    main_summary['test_avg8']['best_rl_with_context']
                    if main_summary['best_rl']['val_score'] >= l2_val_score
                    else l2_test_score
                ),
            },
            'sources': {
                'l2_only': str(l2_test_path.resolve()),
                'best_rl': (main_summary.get('sources') or {}).get('best_rl_with_context', ''),
                'final': (
                    (main_summary.get('sources') or {}).get('best_rl_with_context', '')
                    if main_summary['best_rl']['val_score'] >= l2_val_score
                    else str(l2_test_path.resolve())
                ),
            },
            'errors': {
                'l2_only': l2_test_sum.get('errors', -1),
                'best_rl': main_summary['errors']['best_rl_with_context'],
                'final': (
                    main_summary['errors']['best_rl_with_context']
                    if main_summary['best_rl']['val_score'] >= l2_val_score
                    else l2_test_sum.get('errors', -1)
                ),
            },
            'time': time.time(),
        }
        write_json(ablation_dir / 'summary.json', reused)
        return reused

    def call_ablation(operation: str, name: str, **payload):
        folder = root / name
        request = {
            'operation': operation,
            'benchmark': spec['benchmark'],
            'workdir': str(folder.resolve()),
            'protocol': deepcopy(spec),
            **deepcopy(payload),
        }
        folder.mkdir(parents=True, exist_ok=True)
        req_path, result_path = folder / 'request.json', folder / 'response.json'
        if req_path.exists() and read_json(req_path) != request:
            raise ValueError('Cached L2+L3 backend request differs: ' + name)
        write_json(req_path, request)
        if result_path.exists():
            return read_json(result_path)
        response = backend.execute(deepcopy(request))
        if operation == 'rl_epoch':
            validate_state(
                response, spec, rl=True, require_l1=False, require_l2=True, expected_l2_timing=l2_only_timing
            )
            if response.get('skills', '') != '':
                raise ValueError('L2+L3 RL must keep skills empty')
            for key in ('bank_sha256', 'index_sha256', 'l2_timing'):
                if response.get(key) != payload['frozen_l1_l2'].get(key):
                    raise ValueError('L2+L3 RL changed frozen L2 state: ' + key)
            if not math.isclose(
                float(response.get('l2_min_fused', -1.0)),
                float(payload['frozen_l1_l2'].get('l2_min_fused', -2.0)),
                abs_tol=1e-9,
            ):
                raise ValueError('L2+L3 RL changed frozen L2 state: l2_min_fused')
        elif operation == 'evaluate':
            score(response, spec, payload['split'], samples=payload['samples'])
        write_json(result_path, response)
        return response

    l2_cfg = {
        'tier': 'L2', 'use_l1': False, 'use_l2': True,
        'l2_timing': l2_only_timing, 'l2_min_fused': l2_only_min_fused,
    }
    frozen_l2 = arm_state_from_base(base_state, l2_cfg)
    candidates = [{
        'id': 'l2_only', 'arm': 'l2_only', 'tier': 'L2', 'round': 0,
        'val_score': l2_val_score, 'adapter': None, 'state': frozen_l2,
    }]
    rl_candidates = []
    current = deepcopy(frozen_l2)
    for ep in range(1, spec['rl_epochs'] + 1):
        current = call_ablation(
            'rl_epoch', f'l2_only_rl/rl/epoch{ep:02d}',
            parent_state=current, frozen_l1_l2=frozen_l2, arm_cfg=l2_cfg, rl_subdir='l2_only_rl/rl',
            train_ids=spec['splits']['train'], epoch=ep, seed=spec['seed'] + ep,
            samples=spec['rollouts_per_train_task'], continue_optimizer=True, update_l1=False, update_l2=False,
        )
        vsum = call_ablation(
            'evaluate', f'l2_only_rl/rl/epoch{ep:02d}/val',
            state=deepcopy(current), ids=spec['splits']['val'], train_ids=spec['splits']['train'],
            split='val', samples=spec['val_samples'], use_l1=False, use_l2=True,
            l2_timing=l2_only_timing, l2_min_fused=l2_only_min_fused, learn=False, write_memory=False,
        )
        vscore = score(vsum, spec, 'val', samples=spec['val_samples'])
        row = {
            'id': f'rl{ep}', 'arm': f'l2_only+rl{ep}', 'tier': 'RL', 'round': ep,
            'val_score': vscore, 'adapter': current.get('adapter'), 'state': current,
        }
        rl_candidates.append(row)
        candidates.append(row)

    best_rl = select_best_by_val(rl_candidates)
    selected_final = select_best_by_val(candidates)
    write_json(ablation_dir / 'selected_final.json', {
        'id': selected_final['id'], 'arm': selected_final['arm'], 'tier': selected_final['tier'],
        'round': selected_final['round'], 'val_score': selected_final['val_score'],
        'best_rl_id': best_rl['id'], 'best_rl_val_score': best_rl['val_score'], 'test_used_for_selection': False,
    })

    best_rl_test_sum = call_ablation(
        'evaluate', 'l2_only_rl/test_avg8/best_rl',
        state=deepcopy(best_rl['state']), ids=spec['splits']['test'], train_ids=spec['splits']['train'],
        split='test', samples=spec['test_samples'], use_l1=False, use_l2=True,
        l2_timing=l2_only_timing, l2_min_fused=l2_only_min_fused, learn=False, write_memory=False,
    )
    best_rl_test_score = score(best_rl_test_sum, spec, 'test', samples=spec['test_samples'])

    if selected_final['id'] == best_rl['id']:
        final_test_sum, final_test_score = best_rl_test_sum, best_rl_test_score
        final_test_source = str((root / 'l2_only_rl/test_avg8/best_rl/response.json').resolve())
    else:
        final_test_sum, final_test_score = l2_test_sum, l2_test_score
        final_test_source = str(l2_test_path.resolve())

    result = {
        'state': 'complete', 'ablation': 'l2_only_rl', 'benchmark': spec['benchmark'],
        'metric': spec['validation_metric'], 'reused_from_main_rl': False,
        'use_l1': False, 'use_l2': True, 'l2_timing': l2_only_timing, 'l2_min_fused': l2_only_min_fused,
        'test_used_for_selection': False, 'bank_sha256': base_state['bank_sha256'],
        'index_sha256': base_state['index_sha256'],
        'val_avg8': {c['id']: c['val_score'] for c in candidates},
        'best_rl': {k: best_rl.get(k) for k in ('id', 'arm', 'round', 'val_score', 'adapter')},
        'selected_final': {k: selected_final.get(k) for k in ('id', 'arm', 'tier', 'round', 'val_score')},
        'test_avg8': {'l2_only': l2_test_score, 'best_rl': best_rl_test_score, 'final': final_test_score},
        'sources': {
            'l2_only': str(l2_test_path.resolve()),
            'best_rl': str((root / 'l2_only_rl/test_avg8/best_rl/response.json').resolve()),
            'final': final_test_source,
        },
        'errors': {
            'l2_only': l2_test_sum.get('errors', -1),
            'best_rl': best_rl_test_sum.get('errors', -1),
            'final': final_test_sum.get('errors', -1),
        },
        'time': time.time(),
    }
    write_json(ablation_dir / 'summary.json', result)
    return result


def _resolve_posthoc_context_cfg(val_pre_rl: dict, spec: dict) -> tuple[str, dict]:
    sel_arm = str(val_pre_rl.get('selected_pre_rl_arm') or '')
    if sel_arm == 'l1_only':
        return 'l1_only', {'tier': 'L1', 'use_l1': True, 'use_l2': False, 'l2_timing': 'off'}
    if sel_arm.startswith('l1_l2_'):
        timing = 'dynamic' if 'dynamic' in sel_arm else 'static'
        min_fused = float(
            val_pre_rl.get(
                'selected_pre_rl_min_fused',
                L2_TOP2_MIN_FUSED if sel_arm.endswith('_top2') else spec['l2']['min_fused'],
            )
        )
        return sel_arm, {
            'tier': 'L1+L2', 'use_l1': True, 'use_l2': True,
            'l2_timing': timing, 'l2_min_fused': min_fused,
        }
    timing = str(val_pre_rl.get('l2_only_timing') or spec['l2']['timing'])
    min_fused = float(val_pre_rl.get('l2_only_min_fused', spec['l2']['min_fused']))
    arm_name = f'l1_l2_{timing}' + ('_top2' if math.isclose(min_fused, L2_TOP2_MIN_FUSED, abs_tol=1e-9) else '')
    return arm_name, {
        'tier': 'L1+L2', 'use_l1': True, 'use_l2': True,
        'l2_timing': timing, 'l2_min_fused': min_fused,
    }


def run_posthoc_l3_ablation(root: Path, spec: dict, backend, *, main_summary: dict | None = None) -> dict:
    """Post-hoc stacking control: Pure RL (L3) -> +(frozen L1+L2) at test time (Test Avg@8)."""
    root = Path(root)
    sel12 = read_json(root / 'selected_l1_l2.json')
    base_state = sel12['state']
    val_pre_rl = read_json(root / 'val_pre_rl/selection.json')
    if main_summary is None and (root / 'summary.json').is_file():
        main_summary = read_json(root / 'summary.json')

    posthoc_arm, posthoc_cfg = _resolve_posthoc_context_cfg(val_pre_rl, spec)
    ablation_dir = root / 'posthoc_l3_ablation'
    ablation_dir.mkdir(parents=True, exist_ok=True)

    def call_ablation(operation: str, name: str, **payload):
        folder = root / name
        request = {
            'operation': operation, 'benchmark': spec['benchmark'],
            'workdir': str(folder.resolve()), 'protocol': deepcopy(spec), **deepcopy(payload),
        }
        folder.mkdir(parents=True, exist_ok=True)
        req_path, result_path = folder / 'request.json', folder / 'response.json'
        if req_path.exists() and read_json(req_path) != request:
            raise ValueError('Cached Post-hoc L3 backend request differs: ' + name)
        write_json(req_path, request)
        if result_path.exists():
            return read_json(result_path)
        response = backend.execute(deepcopy(request))
        if operation == 'rl_epoch':
            validate_state(response, spec, rl=True, require_l1=False, require_l2=False, expected_l2_timing='off')
            if response.get('skills', '') != '':
                raise ValueError('Post-hoc Pure RL must keep skills empty')
            if response.get('l2_timing') != 'off':
                raise ValueError(f'Post-hoc Pure RL must keep l2_timing=off, got {response.get("l2_timing")!r}')
        elif operation == 'evaluate':
            score(response, spec, payload['split'], samples=payload['samples'])
        write_json(result_path, response)
        return response

    selected_pre_rl_arm = str(val_pre_rl.get('selected_pre_rl_arm') or '')
    reused_from_main_rl = selected_pre_rl_arm == 'raw' and main_summary is not None

    if reused_from_main_rl:
        best_rl_meta = deepcopy(main_summary['best_rl'])
        best_adapter = best_rl_meta.get('adapter')
        if not best_adapter:
            raise ValueError('Cannot reuse main RL for post-hoc stacking: missing best_rl adapter')
        rl_val_scores = dict(main_summary.get('rl_val_avg8') or {})
        best_pure_rl = {
            'id': best_rl_meta['id'], 'arm': best_rl_meta['arm'],
            'round': int(best_rl_meta['round']), 'val_score': float(best_rl_meta['val_score']),
            'adapter': best_adapter,
        }
        stripped_receipt = root / 'test_avg8/best_rl_no_l1_l2/response.json'
        if stripped_receipt.is_file():
            stripped_sum = read_json(stripped_receipt)
            stripped_score = score(stripped_sum, spec, 'test', samples=spec['test_samples'])
            stripped_source = str(stripped_receipt.resolve())
        else:
            stripped_sum = call_ablation(
                'evaluate', 'posthoc_l3_ablation/test_avg8/pure_rl_stripped',
                state=raw_state(adapter=best_adapter), ids=spec['splits']['test'], train_ids=spec['splits']['train'],
                split='test', samples=spec['test_samples'], use_l1=False, use_l2=False, l2_timing='off',
                learn=False, write_memory=False,
            )
            stripped_score = score(stripped_sum, spec, 'test', samples=spec['test_samples'])
            stripped_source = str((root / 'posthoc_l3_ablation/test_avg8/pure_rl_stripped/response.json').resolve())
    else:
        frozen_raw = raw_state(adapter=None)
        raw_cfg = {'tier': 'RAW', 'use_l1': False, 'use_l2': False, 'l2_timing': 'off'}
        rl_candidates = []
        current = deepcopy(frozen_raw)
        for ep in range(1, spec['rl_epochs'] + 1):
            current = call_ablation(
                'rl_epoch', f'posthoc_l3_ablation/rl/epoch{ep:02d}',
                parent_state=current, frozen_l1_l2=frozen_raw, arm_cfg=raw_cfg, rl_subdir='posthoc_l3_ablation/rl',
                train_ids=spec['splits']['train'], epoch=ep, seed=spec['seed'] + ep,
                samples=spec['rollouts_per_train_task'], continue_optimizer=True, update_l1=False, update_l2=False,
            )
            vsum = call_ablation(
                'evaluate', f'posthoc_l3_ablation/rl/epoch{ep:02d}/val',
                state=deepcopy(current), ids=spec['splits']['val'], train_ids=spec['splits']['train'],
                split='val', samples=spec['val_samples'], use_l1=False, use_l2=False, l2_timing='off',
                learn=False, write_memory=False,
            )
            vscore = score(vsum, spec, 'val', samples=spec['val_samples'])
            rl_candidates.append({
                'id': f'rl{ep}', 'arm': f'raw+rl{ep}', 'tier': 'RL', 'round': ep,
                'val_score': vscore, 'adapter': current.get('adapter'), 'state': current,
            })

        best_row = select_best_by_val(rl_candidates)
        best_adapter = best_row.get('adapter')
        if not best_adapter:
            raise ValueError('Best Pure RL epoch produced no adapter for post-hoc stacking')
        rl_val_scores = {c['id']: c['val_score'] for c in rl_candidates}
        best_pure_rl = {
            'id': best_row['id'], 'arm': best_row['arm'], 'round': int(best_row['round']),
            'val_score': float(best_row['val_score']), 'adapter': best_adapter,
        }
        write_json(ablation_dir / 'selected_pure_rl.json', {**best_pure_rl, 'test_used_for_selection': False})

        stripped_sum = call_ablation(
            'evaluate', 'posthoc_l3_ablation/test_avg8/pure_rl_stripped',
            state=raw_state(adapter=best_adapter), ids=spec['splits']['test'], train_ids=spec['splits']['train'],
            split='test', samples=spec['test_samples'], use_l1=False, use_l2=False, l2_timing='off',
            learn=False, write_memory=False,
        )
        stripped_score = score(stripped_sum, spec, 'test', samples=spec['test_samples'])
        stripped_source = str((root / 'posthoc_l3_ablation/test_avg8/pure_rl_stripped/response.json').resolve())

    stacked_state = arm_state_from_base(base_state, posthoc_cfg, adapter=best_adapter)
    eval_kwargs = {
        'state': stacked_state, 'ids': spec['splits']['test'], 'train_ids': spec['splits']['train'],
        'split': 'test', 'samples': spec['test_samples'], 'use_l1': bool(posthoc_cfg['use_l1']),
        'use_l2': bool(posthoc_cfg['use_l2']), 'l2_timing': posthoc_cfg['l2_timing'],
        'learn': False, 'write_memory': False,
    }
    if posthoc_cfg['use_l2']:
        eval_kwargs['l2_min_fused'] = float(posthoc_cfg['l2_min_fused'])

    posthoc_sum = call_ablation('evaluate', 'posthoc_l3_ablation/test_avg8/posthoc_with_context', **eval_kwargs)
    posthoc_score = score(posthoc_sum, spec, 'test', samples=spec['test_samples'])
    posthoc_source = str((root / 'posthoc_l3_ablation/test_avg8/posthoc_with_context/response.json').resolve())

    result = {
        'state': 'complete', 'ablation': 'posthoc_l3_ablation', 'benchmark': spec['benchmark'],
        'seed': int(spec['seed']), 'metric': spec['validation_metric'],
        'allow_single_sample_test': False, 'test_used_for_selection': False,
        'reused_from_main_rl': reused_from_main_rl, 'posthoc_arm': posthoc_arm,
        'posthoc_cfg': deepcopy(posthoc_cfg),
        'skill_sha256': base_state.get('skill_sha256', ''),
        'bank_sha256': base_state.get('bank_sha256', ''),
        'index_sha256': base_state.get('index_sha256', ''),
        'val_avg8': rl_val_scores, 'best_pure_rl': best_pure_rl,
        'test_avg8': {
            'pure_rl_stripped': stripped_score,
            'posthoc_with_context': posthoc_score,
            'delta_vs_stripped': round(posthoc_score - stripped_score, 6),
        },
        'sources': {'pure_rl_stripped': stripped_source, 'posthoc_with_context': posthoc_source},
        'errors': {
            'pure_rl_stripped': stripped_sum.get('errors', -1),
            'posthoc_with_context': posthoc_sum.get('errors', -1),
        },
        'time': time.time(),
    }
    write_json(ablation_dir / 'summary.json', result)
    return result


def run_pure_rl_ablation(root: Path, spec: dict, backend, *, main_summary: dict | None = None) -> dict:
    """Standalone Pure RL (L3 only: L1=off, L2=off) 3-epoch VERL GRPO."""
    root = Path(root)
    val_pre_rl = read_json(root / 'val_pre_rl/selection.json')
    raw_val_score = float(val_pre_rl['pre_rl_val_scores']['raw'])
    raw_test_path = root / 'test_avg8/raw/response.json'
    if not raw_test_path.is_file():
        raise ValueError(f'Missing Pure RL baseline raw Test@8 receipt at {raw_test_path}')
    raw_test_sum = read_json(raw_test_path)
    raw_test_score = score(raw_test_sum, spec, 'test', samples=spec['test_samples'])

    ablation_dir = root / 'pure_rl_ablation'
    ablation_dir.mkdir(parents=True, exist_ok=True)

    def call_ablation(operation: str, name: str, **payload):
        folder = root / name
        request = {
            'operation': operation, 'benchmark': spec['benchmark'],
            'workdir': str(folder.resolve()), 'protocol': deepcopy(spec), **deepcopy(payload),
        }
        folder.mkdir(parents=True, exist_ok=True)
        req_path, result_path = folder / 'request.json', folder / 'response.json'
        if req_path.exists() and read_json(req_path) != request:
            raise ValueError('Cached Pure RL backend request differs: ' + name)
        write_json(req_path, request)
        if result_path.exists():
            return read_json(result_path)
        response = backend.execute(deepcopy(request))
        if operation == 'rl_epoch':
            validate_state(response, spec, rl=True, require_l1=False, require_l2=False, expected_l2_timing='off')
            if response.get('skills', '') != '':
                raise ValueError('Pure RL must keep skills empty')
            if response.get('l2_timing') != 'off':
                raise ValueError(f'Pure RL must keep l2_timing=off, got {response.get("l2_timing")!r}')
        elif operation == 'evaluate':
            score(response, spec, payload['split'], samples=payload['samples'])
        write_json(result_path, response)
        return response

    frozen_raw = raw_state(adapter=None)
    raw_cfg = {'tier': 'RAW', 'use_l1': False, 'use_l2': False, 'l2_timing': 'off'}
    candidates = [{
        'id': 'raw', 'arm': 'raw', 'tier': 'RAW', 'round': 0,
        'val_score': raw_val_score, 'adapter': None, 'state': frozen_raw,
    }]
    rl_candidates = []
    current = deepcopy(frozen_raw)
    for ep in range(1, spec['rl_epochs'] + 1):
        current = call_ablation(
            'rl_epoch', f'pure_rl_ablation/rl/epoch{ep:02d}',
            parent_state=current, frozen_l1_l2=frozen_raw, arm_cfg=raw_cfg, rl_subdir='pure_rl_ablation/rl',
            train_ids=spec['splits']['train'], epoch=ep, seed=spec['seed'] + ep,
            samples=spec['rollouts_per_train_task'], continue_optimizer=True, update_l1=False, update_l2=False,
        )
        vsum = call_ablation(
            'evaluate', f'pure_rl_ablation/rl/epoch{ep:02d}/val',
            state=deepcopy(current), ids=spec['splits']['val'], train_ids=spec['splits']['train'],
            split='val', samples=spec['val_samples'], use_l1=False, use_l2=False, l2_timing='off',
            learn=False, write_memory=False,
        )
        vscore = score(vsum, spec, 'val', samples=spec['val_samples'])
        row = {
            'id': f'rl{ep}', 'arm': f'raw+rl{ep}', 'tier': 'RL', 'round': ep,
            'val_score': vscore, 'adapter': current.get('adapter'), 'state': current,
        }
        rl_candidates.append(row)
        candidates.append(row)

    best_rl = select_best_by_val(rl_candidates)
    selected_final = select_best_by_val(candidates)
    write_json(ablation_dir / 'selected_final.json', {
        'id': selected_final['id'], 'arm': selected_final['arm'], 'tier': selected_final['tier'],
        'round': selected_final['round'], 'val_score': selected_final['val_score'],
        'best_rl_id': best_rl['id'], 'best_rl_val_score': best_rl['val_score'], 'test_used_for_selection': False,
    })

    best_rl_test_sum = call_ablation(
        'evaluate', 'pure_rl_ablation/test_avg8/best_rl',
        state=raw_state(adapter=best_rl.get('adapter')), ids=spec['splits']['test'], train_ids=spec['splits']['train'],
        split='test', samples=spec['test_samples'], use_l1=False, use_l2=False, l2_timing='off',
        learn=False, write_memory=False,
    )
    best_rl_test_score = score(best_rl_test_sum, spec, 'test', samples=spec['test_samples'])

    if selected_final['id'] == best_rl['id']:
        final_test_sum, final_test_score = best_rl_test_sum, best_rl_test_score
        final_test_source = str((root / 'pure_rl_ablation/test_avg8/best_rl/response.json').resolve())
    else:
        final_test_sum, final_test_score = raw_test_sum, raw_test_score
        final_test_source = str(raw_test_path.resolve())

    result = {
        'state': 'complete', 'ablation': 'pure_rl_ablation', 'benchmark': spec['benchmark'],
        'seed': int(spec['seed']), 'metric': spec['validation_metric'],
        'allow_single_sample_test': False, 'test_used_for_selection': False, 'reused_from_main_rl': False,
        'use_l1': False, 'use_l2': False, 'l2_timing': 'off',
        'val_avg8': {c['id']: c['val_score'] for c in candidates},
        'best_rl': {k: best_rl.get(k) for k in ('id', 'arm', 'round', 'val_score', 'adapter')},
        'selected_final': {k: selected_final.get(k) for k in ('id', 'arm', 'tier', 'round', 'val_score')},
        'test_avg8': {'raw': raw_test_score, 'best_rl': best_rl_test_score, 'final': final_test_score},
        'sources': {
            'raw': str(raw_test_path.resolve()),
            'best_rl': str((root / 'pure_rl_ablation/test_avg8/best_rl/response.json').resolve()),
            'final': final_test_source,
        },
        'errors': {
            'raw': raw_test_sum.get('errors', -1),
            'best_rl': best_rl_test_sum.get('errors', -1),
            'final': final_test_sum.get('errors', -1),
        },
        'time': time.time(),
    }
    write_json(ablation_dir / 'summary.json', result)
    return result


def run(root, spec: dict, backend, *, run_l1_l3_ablation_stage5: bool = True) -> dict:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'layerevo.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pinned = root / 'specification.json'
        if pinned.exists() and read_json(pinned) != spec:
            raise ValueError('Changed specification requires a fresh output root')
        write_json(pinned, spec)

        def call(operation: str, name: str, **payload):
            folder = root / name
            request = {
                'operation': operation, 'benchmark': spec['benchmark'],
                'workdir': str(folder.resolve()), 'protocol': deepcopy(spec), **deepcopy(payload),
            }
            folder.mkdir(parents=True, exist_ok=True)
            req_path, result_path = folder / 'request.json', folder / 'response.json'
            if req_path.exists() and read_json(req_path) != request:
                raise ValueError('Cached backend request differs: ' + name)
            write_json(req_path, request)
            if result_path.exists() and operation != 'preflight':
                return read_json(result_path)
            response = backend.execute(deepcopy(request))
            if operation in {'cold_start', 'evolve'}:
                validate_state(response, spec, rl=False, require_l1=True, require_l2=True)
            elif operation == 'rl_epoch':
                arm_cfg = payload['arm_cfg']
                validate_state(
                    response, spec, rl=True, require_l1=bool(arm_cfg['use_l1']),
                    require_l2=bool(arm_cfg['use_l2']), expected_l2_timing=arm_cfg['l2_timing'],
                )
                for key in _frozen_guard_keys(arm_cfg):
                    if response.get(key) != payload['frozen_l1_l2'].get(key):
                        raise ValueError('RL changed frozen L1/L2: ' + key)
            elif operation == 'evaluate':
                score(response, spec, payload['split'], samples=payload['samples'])
            elif operation == 'preflight':
                required = {
                    'ready': True,
                    'embedding_model': spec['l2']['embedding_model'],
                    'l2_timing': spec['l2']['timing'],
                    'l2_selection_mode': spec['l2']['selection'],
                    'l2_alpha': spec['l2']['alpha'],
                    'l2_min_fused': spec['l2']['min_fused'],
                    'l2_max_failed': spec['l2']['max_failed'],
                    'allow_single_sample_test': False,
                    'static_fallback_allowed': False,
                    'train_only_verified': True,
                    'rl_context_alignment_verified': True,
                    'rl_executor': spec['rl']['executor'],
                    'flash_attention_verified': True,
                    'episode_equal_loss_verified': True,
                    'zero_advantage_filtering_verified': True,
                    'sampling_clean_verified': True,
                    'l1_contract_guard_verified': True,
                }
                missing = [k for k, v in required.items() if response.get(k) != v]
                if missing:
                    raise ValueError('Backend preflight failed on: ' + ', '.join(missing))
            write_json(result_path, response)
            return response

        def evaluate(
            name: str, state: dict, split: str, *,
            use_l1: bool = True, use_l2: bool = True,
            l2_timing: str | None = None, l2_min_fused: float | None = None, samples: int | None = None,
        ):
            n_samples = spec['val_samples'] if split == 'val' else spec['test_samples']
            if samples is not None:
                if split == 'test' and int(samples) != spec['test_samples']:
                    raise ValueError('Protocol forbids single-sample test; test evaluations must use Avg@8')
                n_samples = int(samples)
            effective_timing = 'off' if not use_l2 else (l2_timing or spec['l2']['timing'])
            eval_state = deepcopy(state)
            if not use_l2:
                eval_state = (
                    l1_only_state(eval_state, keep_adapter=True)
                    if use_l1
                    else raw_state(adapter=eval_state.get('adapter'))
                )
            elif l2_min_fused is not None:
                eval_state['l2_min_fused'] = float(l2_min_fused)
            summary = call(
                'evaluate', name, state=eval_state, ids=spec['splits'][split], train_ids=spec['splits']['train'],
                split=split, samples=n_samples, use_l1=use_l1, use_l2=use_l2, l2_timing=effective_timing,
                learn=False, write_memory=False,
            )
            return score(summary, spec, split, samples=n_samples), summary

        call('preflight', 'preflight')
        train = spec['splits']['train']
        is_single_turn = spec['benchmark'] in SINGLE_TURN
        default_timing = spec['l2']['timing']

        cold = call(
            'cold_start', 'cold', train_ids=train, seed=spec['seed'], samples=spec['rollouts_per_train_task'],
            update_l1=True, use_l2=False, build_l2_from_train=True, initial_skills='', initial_adapter=None,
        )
        cold_l1_score, _ = evaluate('cold/val_l1', cold, 'val', use_l1=True, use_l2=False)
        cold_score, _ = evaluate('cold/val', cold, 'val', use_l1=True, use_l2=True, l2_timing=default_timing)
        base = {
            'id': 'cold', 'tier': 'L1+L2', 'round': 0, 'use_l1': True, 'use_l2': True,
            'l2_timing': default_timing, 'state': cold, 'val_score': cold_score,
        }

        frontier = [{'id': 'joint', 'source': base}]
        joint_candidates = []
        for depth in range(1, spec['joint_depth'] + 1):
            next_frontier = []

            def execute_branch(branch):
                parent = branch['source']
                node_id = branch['id'] + '-d' + str(depth)
                seed = int(hashlib.sha256((str(spec['seed']) + node_id).encode()).hexdigest()[:8], 16)
                state = call(
                    'evolve', 'nodes/' + node_id, parent_state=parent['state'], train_ids=train,
                    samples=spec['rollouts_per_train_task'], seed=seed, depth=depth, update_l1=True, update_l2=True,
                )
                value, _ = evaluate(
                    'nodes/' + node_id + '/val', state, 'val',
                    use_l1=True, use_l2=True, l2_timing=default_timing,
                )
                node = {
                    'id': node_id, 'tier': 'L1+L2', 'round': depth, 'use_l1': True, 'use_l2': True,
                    'l2_timing': default_timing, 'state': state, 'val_score': value,
                    'parent_id': parent['id'], 'seed': seed,
                }
                return node, successors(parent, node, depth)

            workers = min(len(frontier), getattr(backend, 'parallel_branch_workers', 1))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    results = list(pool.map(execute_branch, frontier))
            else:
                results = [execute_branch(branch) for branch in frontier]
            for node, following in results:
                joint_candidates.append(node)
                next_frontier.extend(following)
            frontier = next_frontier

        selected_l1_l2 = choose_l1_l2([base] + joint_candidates)
        write_json(root / 'selected_l1_l2.json', selected_l1_l2)

        if os.environ.get('LAYEREVO_STOP_AFTER_L1_L2') == '1':
            partial = {
                'state': 'complete_l1_l2', 'benchmark': spec['benchmark'],
                'test_used_for_selection': False, 'allow_single_sample_test': False,
                'selected_l1_l2': selected_l1_l2, 'cold': base, 'joint_candidates': joint_candidates,
            }
            write_json(root / 'l1_l2_summary.json', partial)
            return partial

        base_state = selected_l1_l2['state']
        pre_rl_candidates: list[dict] = []

        raw_cfg = {'tier': 'RAW', 'use_l1': False, 'use_l2': False, 'l2_timing': 'off'}
        raw_val, _ = evaluate('val_pre_rl/raw', raw_state(), 'val', use_l1=False, use_l2=False)
        pre_rl_candidates.append({
            'id': 'raw', 'arm': 'raw', 'tier': 'RAW', 'round': 0, 'val_score': raw_val,
            'arm_cfg': raw_cfg, 'val_source': str((root / 'val_pre_rl/raw/response.json').resolve()),
        })

        l1_cfg = {'tier': 'L1', 'use_l1': True, 'use_l2': False, 'l2_timing': 'off'}
        if base_state['skill_sha256'] == cold['skill_sha256']:
            l1_val = cold_l1_score
            l1_val_source = str((root / 'cold/val_l1/response.json').resolve())
        else:
            l1_val, _ = evaluate('val_pre_rl/l1_only', base_state, 'val', use_l1=True, use_l2=False)
            l1_val_source = str((root / 'val_pre_rl/l1_only/response.json').resolve())
        pre_rl_candidates.append({
            'id': 'l1_only', 'arm': 'l1_only', 'tier': 'L1', 'round': 0, 'val_score': l1_val,
            'arm_cfg': l1_cfg, 'val_source': l1_val_source,
        })

        default_min_fused = float(spec['l2']['min_fused'])
        default_arm_name = f'l1_l2_{default_timing}'
        winner_val_path = (
            root / 'cold/val/response.json'
            if selected_l1_l2['id'] == 'cold'
            else root / 'nodes' / selected_l1_l2['id'] / 'val/response.json'
        )
        l1_l2_candidates: list[dict] = []
        default_cand = {
            'id': default_arm_name, 'arm': default_arm_name, 'tier': 'L1+L2', 'round': 0,
            'val_score': float(selected_l1_l2['val_score']),
            'arm_cfg': {
                'tier': 'L1+L2', 'use_l1': True, 'use_l2': True,
                'l2_timing': default_timing, 'l2_min_fused': default_min_fused,
            },
            'val_source': str(winner_val_path.resolve()),
        }
        l1_l2_candidates.append(default_cand)
        pre_rl_candidates.append(default_cand)

        if not is_single_turn:
            other_timing = 'static' if default_timing == 'dynamic' else 'dynamic'
            other_arm_name = f'l1_l2_{other_timing}'
            other_cfg = {
                'tier': 'L1+L2', 'use_l1': True, 'use_l2': True,
                'l2_timing': other_timing, 'l2_min_fused': default_min_fused,
            }
            other_val, _ = evaluate(
                f'val_pre_rl/{other_arm_name}', arm_state_from_base(base_state, other_cfg), 'val',
                use_l1=True, use_l2=True, l2_timing=other_timing, l2_min_fused=default_min_fused,
            )
            other_cand = {
                'id': other_arm_name, 'arm': other_arm_name, 'tier': 'L1+L2', 'round': 0,
                'val_score': other_val, 'arm_cfg': other_cfg,
                'val_source': str((root / f'val_pre_rl/{other_arm_name}/response.json').resolve()),
            }
            l1_l2_candidates.append(other_cand)
            pre_rl_candidates.append(other_cand)

        top2_timings = ('static',) if is_single_turn else ('static', 'dynamic')
        for t2_timing in top2_timings:
            t2_arm_name = f'l1_l2_{t2_timing}_top2'
            t2_cfg = {
                'tier': 'L1+L2', 'use_l1': True, 'use_l2': True,
                'l2_timing': t2_timing, 'l2_min_fused': L2_TOP2_MIN_FUSED,
            }
            t2_val, _ = evaluate(
                f'val_pre_rl/{t2_arm_name}', arm_state_from_base(base_state, t2_cfg), 'val',
                use_l1=True, use_l2=True, l2_timing=t2_timing, l2_min_fused=L2_TOP2_MIN_FUSED,
            )
            t2_cand = {
                'id': t2_arm_name, 'arm': t2_arm_name, 'tier': 'L1+L2', 'round': 0,
                'val_score': t2_val, 'arm_cfg': t2_cfg,
                'val_source': str((root / f'val_pre_rl/{t2_arm_name}/response.json').resolve()),
            }
            l1_l2_candidates.append(t2_cand)
            pre_rl_candidates.append(t2_cand)

        best_l1_l2_cand = select_best_by_val(l1_l2_candidates)
        l2_only_timing = best_l1_l2_cand['arm_cfg']['l2_timing']
        l2_only_min_fused = float(best_l1_l2_cand['arm_cfg'].get('l2_min_fused', default_min_fused))
        l2_only_cfg = {
            'tier': 'L2', 'use_l1': False, 'use_l2': True,
            'l2_timing': l2_only_timing, 'l2_min_fused': l2_only_min_fused,
        }
        l2_only_val_dir = (
            'val_pre_rl/l2_only_top2'
            if math.isclose(l2_only_min_fused, L2_TOP2_MIN_FUSED, abs_tol=1e-9)
            else 'val_pre_rl/l2_only'
        )
        l2_only_val, _ = evaluate(
            l2_only_val_dir, arm_state_from_base(base_state, l2_only_cfg), 'val',
            use_l1=False, use_l2=True, l2_timing=l2_only_timing, l2_min_fused=l2_only_min_fused,
        )
        pre_rl_candidates.append({
            'id': 'l2_only', 'arm': 'l2_only', 'tier': 'L2', 'round': 0, 'val_score': l2_only_val,
            'arm_cfg': l2_only_cfg, 'val_source': str((root / f'{l2_only_val_dir}/response.json').resolve()),
        })

        selected_pre_rl = select_best_by_val(pre_rl_candidates)
        selected_pre_rl_min_fused = (
            float(selected_pre_rl['arm_cfg'].get('l2_min_fused', default_min_fused))
            if selected_pre_rl['arm_cfg'].get('use_l2')
            else None
        )
        write_json(root / 'val_pre_rl/selection.json', {
            'benchmark': spec['benchmark'], 'seed': spec['seed'], 'selection_split': 'val',
            'samples_per_task': spec['val_samples'], 'test_used_for_selection': False,
            'allow_single_sample_test': False, 'l2_policy': spec['l2']['policy_name'],
            'l2_only_timing': l2_only_timing, 'l2_only_min_fused': l2_only_min_fused,
            'selected_pre_rl_arm': selected_pre_rl['arm'], 'selected_pre_rl_tier': selected_pre_rl['tier'],
            'selected_pre_rl_val': selected_pre_rl['val_score'],
            'selected_pre_rl_min_fused': selected_pre_rl_min_fused,
            'selected_pre_rl_cfg': selected_pre_rl['arm_cfg'],
            'pre_rl_val_scores': {c['arm']: c['val_score'] for c in pre_rl_candidates},
            'time': time.time(),
        })

        if os.environ.get('LAYEREVO_STOP_AFTER_PRE_RL') == '1':
            pre_rl_partial = {
                'state': 'complete_pre_rl', 'benchmark': spec['benchmark'],
                'test_used_for_selection': False, 'allow_single_sample_test': False,
                'selected_l1_l2': selected_l1_l2, 'selected_pre_rl_arm': selected_pre_rl['arm'],
                'selected_pre_rl_tier': selected_pre_rl['tier'], 'selected_pre_rl_val': selected_pre_rl['val_score'],
                'selected_pre_rl_min_fused': selected_pre_rl_min_fused,
                'pre_rl_val_scores': {c['arm']: c['val_score'] for c in pre_rl_candidates},
            }
            write_json(root / 'pre_rl_summary.json', pre_rl_partial)
            return pre_rl_partial

        win_cfg = selected_pre_rl['arm_cfg']
        frozen_for_rl = arm_state_from_base(base_state, win_cfg)
        current = deepcopy(frozen_for_rl)
        rl_candidates: list[dict] = []
        for ep in range(1, spec['rl_epochs'] + 1):
            current = call(
                'rl_epoch', f'rl/epoch{ep:02d}',
                parent_state=current, frozen_l1_l2=frozen_for_rl, arm_cfg=win_cfg, rl_subdir='rl',
                train_ids=train, epoch=ep, seed=spec['seed'] + ep, samples=spec['rollouts_per_train_task'],
                continue_optimizer=True, update_l1=False, update_l2=False,
            )
            vscore, _ = evaluate(
                f'rl/epoch{ep:02d}/val', current, 'val',
                use_l1=win_cfg['use_l1'], use_l2=win_cfg['use_l2'],
                l2_timing=win_cfg['l2_timing'],
                l2_min_fused=win_cfg.get('l2_min_fused') if win_cfg['use_l2'] else None,
            )
            rl_candidates.append({
                'id': f'rl{ep}', 'arm': f'{selected_pre_rl["arm"]}+rl{ep}', 'tier': 'RL', 'round': ep,
                'val_score': vscore, 'adapter': current.get('adapter'), 'state': current,
                'arm_cfg': win_cfg, 'val_source': str((root / f'rl/epoch{ep:02d}/val/response.json').resolve()),
            })

        best_rl = select_best_by_val(rl_candidates)
        selected_final = select_best_by_val(pre_rl_candidates + rl_candidates)
        write_json(root / 'selected_rl.json', {
            'id': best_rl['id'], 'arm': best_rl['arm'], 'tier': best_rl['tier'],
            'round': best_rl['round'], 'val_score': best_rl['val_score'],
            'adapter': best_rl.get('adapter'), 'test_used_for_selection': False,
        })
        write_json(root / 'selected_final.json', {
            'id': selected_final['id'], 'arm': selected_final['arm'], 'tier': selected_final['tier'],
            'round': selected_final['round'], 'val_score': selected_final['val_score'],
            'adapter': selected_final.get('adapter'), 'test_used_for_selection': False,
        })

        pre_rl_test_scores: dict[str, float] = {}
        pre_rl_test_summaries: dict[str, dict] = {}
        pre_rl_test_sources: dict[str, str] = {}
        for cand in pre_rl_candidates:
            arm = cand['arm']
            cfg = cand['arm_cfg']
            eval_name = (
                'test_avg8/l2_only_top2'
                if arm == 'l2_only'
                and math.isclose(float(cfg.get('l2_min_fused', default_min_fused)), L2_TOP2_MIN_FUSED, abs_tol=1e-9)
                else f'test_avg8/{arm}'
            )
            tscore, tsum = evaluate(
                eval_name, arm_state_from_base(base_state, cfg), 'test',
                use_l1=cfg['use_l1'], use_l2=cfg['use_l2'], l2_timing=cfg['l2_timing'],
                l2_min_fused=cfg.get('l2_min_fused') if cfg['use_l2'] else None, samples=spec['test_samples'],
            )
            pre_rl_test_scores[arm] = tscore
            pre_rl_test_summaries[arm] = tsum
            pre_rl_test_sources[arm] = str((root / f'{eval_name}/response.json').resolve())

        if selected_final['tier'] != 'RL':
            final_test_score = pre_rl_test_scores[selected_final['arm']]
            final_test_sum = pre_rl_test_summaries[selected_final['arm']]
            final_test_source = pre_rl_test_sources[selected_final['arm']]
        else:
            fcfg = selected_final['arm_cfg']
            final_test_score, final_test_sum = evaluate(
                'test_avg8/final', selected_final['state'], 'test',
                use_l1=fcfg['use_l1'], use_l2=fcfg['use_l2'], l2_timing=fcfg['l2_timing'],
                l2_min_fused=fcfg.get('l2_min_fused') if fcfg['use_l2'] else None, samples=spec['test_samples'],
            )
            final_test_source = str((root / 'test_avg8/final/response.json').resolve())

        if selected_final['id'] == best_rl['id']:
            rl_ctx_score, rl_ctx_sum, rl_ctx_source = final_test_score, final_test_sum, final_test_source
        else:
            bcfg = best_rl['arm_cfg']
            rl_ctx_score, rl_ctx_sum = evaluate(
                'test_avg8/best_rl_with_context', best_rl['state'], 'test',
                use_l1=bcfg['use_l1'], use_l2=bcfg['use_l2'], l2_timing=bcfg['l2_timing'],
                l2_min_fused=bcfg.get('l2_min_fused') if bcfg['use_l2'] else None, samples=spec['test_samples'],
            )
            rl_ctx_source = str((root / 'test_avg8/best_rl_with_context/response.json').resolve())

        if best_rl['state'].get('adapter'):
            rl_intern_score, rl_intern_sum = evaluate(
                'test_avg8/best_rl_no_l1_l2', build_internalization_state(best_rl['state']), 'test',
                use_l1=False, use_l2=False, l2_timing='off', samples=spec['test_samples'],
            )
            rl_intern_source = str((root / 'test_avg8/best_rl_no_l1_l2/response.json').resolve())
        else:
            rl_intern_score = pre_rl_test_scores['raw']
            rl_intern_sum = pre_rl_test_summaries['raw']
            rl_intern_source = pre_rl_test_sources['raw']

        raw_score = pre_rl_test_scores['raw']
        gain_ctx = rl_ctx_score - raw_score
        gain_intern = rl_intern_score - raw_score
        retention = (gain_intern / gain_ctx) if gain_ctx > 1e-9 else None

        summary = {
            'state': 'complete', 'benchmark': spec['benchmark'], 'seed': spec['seed'],
            'metric': spec['validation_metric'], 'val_samples': spec['val_samples'],
            'test_samples': spec['test_samples'], 'allow_single_sample_test': False,
            'test_used_for_selection': False, 'l2_policy': spec['l2']['policy_name'],
            'l2_config': deepcopy(spec['l2']), 'selected_l1_l2_node': selected_l1_l2['id'],
            'selected_pre_rl_arm': selected_pre_rl['arm'], 'selected_pre_rl_min_fused': selected_pre_rl_min_fused,
            'l2_only_timing': l2_only_timing, 'l2_only_min_fused': l2_only_min_fused,
            'pre_rl_val_avg8': {c['arm']: c['val_score'] for c in pre_rl_candidates},
            'rl_val_avg8': {c['id']: c['val_score'] for c in rl_candidates},
            'best_rl': {k: best_rl.get(k) for k in ('id', 'arm', 'round', 'val_score', 'adapter')},
            'selected_final': {k: selected_final.get(k) for k in ('id', 'arm', 'tier', 'round', 'val_score')},
            'test_avg8': {
                **pre_rl_test_scores,
                'selected_pre_rl': pre_rl_test_scores[selected_pre_rl['arm']],
                'final': final_test_score,
                'best_rl_with_context': rl_ctx_score,
                'best_rl_no_l1_l2': rl_intern_score,
                'internalization_delta_vs_raw': round(gain_intern, 6),
                'context_delta_vs_raw': round(gain_ctx, 6),
                'knowledge_retention_ratio': round(retention, 6) if retention is not None else None,
            },
            'sources': {
                **pre_rl_test_sources, 'final': final_test_source,
                'best_rl_with_context': rl_ctx_source, 'best_rl_no_l1_l2': rl_intern_source,
            },
            'errors': {
                **{arm: tsum.get('errors', -1) for arm, tsum in pre_rl_test_summaries.items()},
                'final': final_test_sum.get('errors', -1),
                'best_rl_with_context': rl_ctx_sum.get('errors', -1),
                'best_rl_no_l1_l2': rl_intern_sum.get('errors', -1),
            },
            'time': time.time(),
        }

        if run_l1_l3_ablation_stage5:
            l1_l3_result = run_l1_l3_ablation(root, spec, backend, main_summary=summary)
            summary['l1_only_rl'] = l1_l3_result
            summary['test_avg8']['l1_only_rl_best'] = l1_l3_result['test_avg8']['best_rl']
            summary['test_avg8']['l1_only_rl_final'] = l1_l3_result['test_avg8']['final']
            summary['errors']['l1_only_rl_best'] = l1_l3_result['errors']['best_rl']
            summary['errors']['l1_only_rl_final'] = l1_l3_result['errors']['final']

        write_json(root / 'summary.json', summary)
        if hasattr(backend, 'stop_local_inference'):
            backend.stop_local_inference(spec['benchmark'])
        return summary


def execution_specification(benchmark: str, root, requested_timing: str | None = None) -> dict:
    path = Path(root) / 'specification.json'
    pinned = read_json(path) if path.is_file() else None
    if requested_timing is None and pinned is not None:
        requested_timing = pinned['l2']['timing']
    if requested_timing is not None:
        os.environ[L2_TIMING_ENV] = requested_timing
    spec = specification(benchmark)
    if pinned is not None and spec != pinned:
        raise ValueError('Changed specification requires a fresh output root')
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=COUNTS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', help='module exposing synchronous execute(request)')
    parser.add_argument('--l2-timing', choices=('static', 'dynamic'))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--skip-l1-l3-ablation', action='store_true')
    args = parser.parse_args()
    spec = execution_specification(args.benchmark, args.output, args.l2_timing)
    if args.prepare_only:
        write_json(args.output / 'specification.json', spec)
        print(f'Protocol pinned for {args.benchmark}; execution not started.')
        return
    if not args.backend:
        parser.error('--backend is required unless --prepare-only is set')
    run(
        args.output, spec, importlib.import_module(args.backend),
        run_l1_l3_ablation_stage5=not args.skip_l1_l3_ablation,
    )


if __name__ == '__main__':
    main()
