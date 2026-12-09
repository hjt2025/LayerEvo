"""Automatic post-L1 GRPO RL queue for the 4 dev benchmarks:
    LiveMathematicianBench -> DocVQA -> SearchQA -> OfficeQA (40-rounds)

Waits until all remaining L1 runs complete, then for each benchmark:
1. Dynamically selects the global-best completed L1 (run_dir, epoch) by native metric:
   - LiveMath: test passed (shuffled-choice correctness)
   - DocVQA:   mean ANLS (soft)
   - SearchQA: test EM passed (token F1 tie-breaker)
   - OfficeQA: test passed across 40-round runs
2. Freezes the winning epoch's exact skill (and case-memory retrieval policy if v2.7/v2.7.1/v2.8).
3. Runs 3-epoch dual-4090D VERL GRPO (LoRA r=16/a=32, 8 rollouts/prompt, lr=1e-6, kl=0.02):
   - LiveMath: 0/1 shuffled-choice reward
   - DocVQA:   continuous ANLS reward in [0, 1]
   - SearchQA: 0/1 EM reward
   - OfficeQA: 0/1 EM reward (40 tool turns)
4. Exports LoRA after each epoch, evaluates held-out test split via DualBackend, and selects best epoch.
"""

from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import fcntl
import io
import json
import math
import os
from pathlib import Path
import time
import traceback

from PIL import Image

from recipe.agent_benchmarks import new_bmk_v2_relay as relay
from recipe.agent_benchmarks.provider import MODEL
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import ENV, REMOTE, REPO, RUNS, command
from recipe.docvqa import v17 as docvqa_mod
from recipe.livemathematicianbench import v17 as livemath_mod
from recipe.livemathematicianbench.vendor import offline as livemath_offline
from recipe.math_evolution.dual_backend import DualBackend
from recipe.officeqa import v17 as office_mod
from recipe.officeqa.vendor.skillopt import offline as office_offline, tool_runtime
from recipe.searchqa import v17 as searchqa_mod
from recipe.spreadsheet_evolution import v17 as sheet_mod

DEFAULT_ROOT = RUNS / 'post_l1_grpo_queue_20261205'
DEFAULT_BENCHMARKS = ('searchqa', 'spreadsheetbench', 'officeqa', 'livemathematicianbench', 'docvqa')
DEFAULT_WAIT_MARKERS = (
    RUNS / 'officeqa_l1_v271_40rounds_20261203' / 'summary.json',
    RUNS / 'searchqa_l1_v21_relay_20261202' / 'summary.json',
    RUNS / 'searchqa_l1_v27_relay_20261202' / 'summary.json',
    RUNS / 'searchqa_l1_v271_relay_20261202' / 'summary.json',
    RUNS / 'searchqa_l1_v28_relay_20261202' / 'summary.json',
)

CANDIDATE_RUNS = {
    'livemathematicianbench': [
        'livemath_v17_20261130',
        'livemathematicianbench_l1_v21_relay_20261202',
        'livemathematicianbench_l1_v24_relay_20261202',
        'livemathematicianbench_l1_v26_relay_20261202',
        'livemathematicianbench_l1_v27_relay_20261202',
        'livemathematicianbench_l1_v271_relay_20261202',
        'livemathematicianbench_l1_v28_relay_20261202',
    ],
    'docvqa': [
        'docvqa_v17_skillopt_20261130',
        'docvqa_l1_v21_relay_20261202',
        'docvqa_l1_v24_relay_20261202',
        'docvqa_l1_v26_relay_20261202',
        'docvqa_l1_v27_relay_20261202',
        'docvqa_l1_v271_relay_20261202',
        'docvqa_l1_v28_relay_20261202',
    ],
    'searchqa': [
        'searchqa_v17_skillopt_20261201',
        'searchqa_l1_v21_relay_20261202',
        'searchqa_l1_v24_relay_20261202',
        'searchqa_l1_v26_relay_20261202',
        'searchqa_l1_v27_relay_20261202',
        'searchqa_l1_v271_relay_20261202',
        'searchqa_l1_v28_relay_20261202',
    ],
    'officeqa': [
        'officeqa_l1_v23_40rounds_20261125',
        'officeqa_l1_v24_40rounds_20261125',
        'officeqa_l1_v25_40rounds_20261125',
        'officeqa_l1_v26_40rounds_20261129',
        'officeqa_l1_v27_40rounds_20261203',
        'officeqa_l1_v271_40rounds_20261203',
        'officeqa_l1_v28_40rounds_20261129',
        'officeqa_l1_v29_40rounds_20261130',
    ],
    'spreadsheetbench': [
        'spreadsheetbench_v17_skillopt400_20261118',
        'spreadsheetbench_l1_v20_20261121',
        'spreadsheetbench_l1_v21_20261122',
        'spreadsheetbench_l1_v22_20261122',
        'spreadsheetbench_l1_v23_20261122',
        'spreadsheetbench_l1_v24_20261123',
        'spreadsheetbench_l1_v25_20261123',
        'spreadsheetbench_l1_v26_20261128',
        'spreadsheetbench_l1_v27_20261126',
        'spreadsheetbench_l1_v271_20261127',
        'spreadsheetbench_l1_v28_20261128',
        'spreadsheetbench_l1_v29_20261203',
    ],
}

ADAPTERS = {
    'livemathematicianbench': livemath_mod,
    'docvqa': docvqa_mod,
    'searchqa': searchqa_mod,
    'officeqa': office_mod,
    'spreadsheetbench': sheet_mod,
}


def _docvqa_mean_anls(test_dir: Path, summary: dict) -> float:
    if summary.get('mean_anls') is not None:
        return float(summary['mean_anls'])
    results_file = test_dir / 'results.jsonl'
    if results_file.exists():
        vals = []
        for line in results_file.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            v = row.get('anls', row.get('score'))
            if v is not None:
                vals.append(float(v))
        if vals:
            return sum(vals) / len(vals)
    return float(summary.get('accuracy') or 0.0)


def _metric_key(benchmark: str, test_dir: Path, summary: dict, epoch: int) -> tuple:
    if benchmark == 'docvqa':
        anls = _docvqa_mean_anls(test_dir, summary)
        return (round(anls, 6), int(summary.get('passed') or 0), -epoch)
    if benchmark == 'searchqa':
        return (int(summary.get('passed') or 0), round(float(summary.get('mean_f1') or 0.0), 6), -epoch)
    return (int(summary.get('passed') or 0), -epoch)


def select_global_best(benchmark: str, runs_root: Path | None = None) -> dict:
    """Scan all completed L1 runs for benchmark and return the global-best (run_dir, epoch, policy)."""
    base_runs = runs_root or RUNS
    best: dict | None = None
    best_key: tuple | None = None
    for name in CANDIDATE_RUNS[benchmark]:
        run_dir = base_runs / name
        if not run_dir.exists():
            continue
        for ep in (1, 2, 3):
            test_dir = run_dir / f'epoch{ep:02d}' / 'test'
            summary_path = test_dir / 'summary.json'
            input_path = test_dir / 'input.json'
            if not relay._is_complete(summary_path) or not input_path.exists():
                continue
            summary = read(summary_path)
            key = _metric_key(benchmark, test_dir, summary, ep)
            if best_key is None or key > best_key:
                policy = deepcopy(read(input_path).get('policy', {}))
                # Strip runtime-only underscore keys; keep semantic policy fields.
                clean_policy = {k: v for k, v in policy.items() if not k.startswith('_')}
                case_policy_path = run_dir / 'case_memory_policy.json'
                case_policy = read(case_policy_path) if case_policy_path.exists() else None
                best_key = key
                best = {
                    'benchmark': benchmark,
                    'run_dir': str(run_dir.resolve()),
                    'run_name': name,
                    'epoch': ep,
                    'test_summary': summary,
                    'primary_score': (
                        _docvqa_mean_anls(test_dir, summary)
                        if benchmark == 'docvqa'
                        else int(summary.get('passed') or 0)
                    ),
                    'policy': clean_policy,
                    'case_memory_policy': case_policy,
                }
    if best is None:
        raise FileNotFoundError(f'No completed L1 epochs found for {benchmark} under {base_runs}')
    return best


def _docvqa_resized_image_bytes(image_path: str) -> bytes:
    file_path = Path(image_path)
    if not file_path.exists():
        raise FileNotFoundError(f'Missing DocVQA image: {file_path}')
    max_pixels = getattr(docvqa_mod, 'MAX_IMAGE_PIXELS', 1_048_576)
    with Image.open(file_path) as img:
        width, height = img.size
        if width * height > max_pixels:
            scale = math.sqrt(max_pixels / (width * height))
            width = max(32, int(width * scale))
            height = max(32, int(height * scale))
            resized = img.convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            resized.save(buf, format='PNG', optimize=True)
            return buf.getvalue()
        return file_path.read_bytes()


async def _prepare_case_state(folder: Path, ids: list[str], state: dict, winner: dict, train_ids: list[str]) -> dict:
    case_policy = winner.get('case_memory_policy')
    if not case_policy:
        return dict(state)
    from recipe.agent_benchmarks.case_retrieval import prepare_lookup
    benchmark = winner['benchmark']
    if benchmark == 'spreadsheetbench':
        all_items = {
            str(r['id']): r
            for r in read(sheet_mod.BENCH / 'data/spreadsheetbench_verified_400/dataset.json')
        }

        def query(task_id: str) -> str:
            return all_items[task_id]['instruction']
    else:
        adapter = ADAPTERS[benchmark]
        all_items = adapter.items()

        def query(task_id: str) -> str:
            return all_items[task_id]['question']

    seed = Path(case_policy['seed'])
    compact = case_policy.get('selection_mode') == 'contrastive-compact-v28'
    min_sem = float(case_policy.get('min_semantic', 0.48))
    dynamic = bool(case_policy.get('injection')) and benchmark in {'officeqa', 'spreadsheetbench'}
    augmented = await prepare_lookup(
        folder,
        ids,
        dict(state),
        seed,
        train_ids,
        query,
        RUNS / 'case_memory_setup_20261126' / 'embedding_cache',
        dynamic=dynamic,
        compact_contrastive=compact,
        min_semantic=min_sem,
    )
    return augmented


async def prepare_rl(root: Path, benchmark: str, winner: dict) -> tuple[dict, dict]:
    run_dir = Path(winner['run_dir'])
    splits = read(run_dir / 'splits.json')
    ids = list(splits['train'] + splits['val'])
    state = deepcopy(winner['policy'])
    state['adapter'] = None
    job = root / 'train'
    job.mkdir(parents=True, exist_ok=True)

    # Pre-resolve retrieved training cases (same-task excluded) if winner uses Case Memory.
    train_case_state = await _prepare_case_state(job / 'case_memory', ids, state, winner, ids)
    extra_suffix_for = {}
    if train_case_state.get('_case_memory_file'):
        from recipe.agent_benchmarks.case_retrieval import for_task
        for task_id in ids:
            extra_suffix_for[task_id] = for_task(train_case_state, task_id)

    catalog: dict[str, dict] = {}
    rows: list[dict] = []
    adapter = ADAPTERS[benchmark]
    all_items = (
        {
            str(r['id']): r
            for r in read(sheet_mod.BENCH / 'data/spreadsheetbench_verified_400/dataset.json')
        }
        if benchmark == 'spreadsheetbench'
        else adapter.items()
    )

    if benchmark == 'livemathematicianbench':
        for task_id in ids:
            item = all_items[task_id]
            shuffled = livemath_offline.ChoiceShuffler()._shuffle_item_choices(item, 42)
            messages = livemath_mod.public_messages(
                shuffled, state, extra_user_suffix=extra_suffix_for.get(task_id, ''),
            )
            catalog[task_id] = {
                'prompt': messages,
                'correct_choice': shuffled['correct_choice'],
                'choices': shuffled['choices'],
            }
            rows.append({'task_id': task_id, 'prompt': messages})
        rl_limits = {
            'max_context': 32768, 'max_action_tokens': 16384, 'max_rounds': 1,
            'max_prompt_length': 16384, 'max_response_length': 16384,
        }
    elif benchmark == 'docvqa':
        for task_id in ids:
            item = all_items[task_id]
            system = docvqa_mod.build_system(state.get('skills', ''))
            user_text = str(item['question']).strip() + '\n\nReturn the final answer inside <answer>...</answer>.'
            if extra_suffix_for.get(task_id):
                user_text += extra_suffix_for[task_id]
            messages = [
                {'role': 'system', 'content': system},
                {'role': 'user', 'content': user_text + '\n<image>'},
            ]
            if not Path(item['image_path']).exists():
                raise FileNotFoundError(f"Missing DocVQA image: {item['image_path']}")
            catalog[task_id] = {
                'prompt': messages,
                'answers': item.get('answers', []),
                'image_path': item['image_path'],
            }
            rows.append({'task_id': task_id, 'prompt': messages})
        rl_limits = {
            'max_context': 32768, 'max_action_tokens': 4096, 'max_rounds': 1,
            'max_prompt_length': 16384, 'max_response_length': 4096,
        }
    elif benchmark == 'searchqa':
        for task_id in ids:
            item = all_items[task_id]
            messages = searchqa_mod.public_messages(
                item, state, extra_user_suffix=extra_suffix_for.get(task_id, ''),
            )
            catalog[task_id] = {
                'prompt': messages,
                'answers': item.get('answers', []),
            }
            rows.append({'task_id': task_id, 'prompt': messages})
        rl_limits = {
            'max_context': 32768, 'max_action_tokens': 4096, 'max_rounds': 1,
            'max_prompt_length': 16384, 'max_response_length': 4096,
        }
    elif benchmark == 'officeqa':
        max_turns = 40
        docs = [str(office_mod.DEFAULT_DOCS.resolve())]
        for task_id in ids:
            item = all_items[task_id]
            candidates = tool_runtime.resolve_candidate_files(item['source_files'], docs)
            oracle = tool_runtime.build_oracle_parsed_pages_context(
                item['source_files'], item['source_docs'], docs,
                evidence_note='Treat it as primary document evidence and combine it with local document tool evidence when useful.',
            )
            user_content = office_offline._build_user(
                item, candidates, search_mode='offline', max_tool_turns=max_turns, oracle_context=oracle,
            )
            if extra_suffix_for.get(task_id):
                user_content += extra_suffix_for[task_id]
            messages = [
                {'role': 'system', 'content': office_offline._build_system(
                    state.get('skills', ''), search_mode='offline', use_local_tools=True, max_tool_turns=max_turns,
                )},
                {'role': 'user', 'content': user_content},
            ]
            catalog[task_id] = {
                'prompt': messages,
                'answer': item['answer'],
                'source_files': item['source_files'],
            }
            rows.append({'task_id': task_id, 'prompt': messages})
        rl_limits = {
            'max_context': 49152, 'max_action_tokens': 16384, 'max_rounds': max_turns,
            'max_prompt_length': 16384, 'max_response_length': 32768,
        }
    elif benchmark == 'spreadsheetbench':
        evidence = read(run_dir / 'epoch01/train/sample01.json')
        by_id = {r['task_id']: r for r in evidence}
        for task_id in ids:
            prompt = by_id[task_id]['initial_observation'].split(
                '\n\n### Frozen execution strategy for this experiment\n',
            )[0]
            if state.get('skills'):
                prompt += '\n\n### Frozen execution strategy for this experiment\n' + state['skills']
            if extra_suffix_for.get(task_id):
                prompt += extra_suffix_for[task_id]
            messages = [{'role': 'user', 'content': prompt}]
            catalog[task_id] = {'prompt': messages, 'task': all_items[task_id]}
            rows.append({'task_id': task_id, 'prompt': messages})
        rl_limits = {
            'max_context': 49152, 'max_action_tokens': 4096, 'max_rounds': 30,
            'max_prompt_length': 16384, 'max_response_length': 32768,
        }
    else:
        raise ValueError(f'Unsupported RL benchmark: {benchmark}')

    write(job / 'catalog.json', catalog)
    # Write train.jsonl (images for DocVQA are passed via parquet in prepare.py; store image_path in jsonl?
    # No: store base64? Actually pyarrow expects bytes in 'images', so write a sidecar or load bytes cleanly!)
    jsonl_rows = []
    for row in rows:
        if 'images' in row:
            # Store image_path reference in jsonl; load_training_rows? Wait: prepare.py reads jsonl via load_training_rows!
            # So keep pure text jsonl for text benchmarks and pickle/bytes loader for docvqa? Even cleaner:
            # write image_path in catalog and hydrate bytes in skillopt_rl_adapter.load_training_rows!
            jsonl_rows.append({'task_id': row['task_id'], 'prompt': row['prompt']})
        else:
            jsonl_rows.append(row)
    (job / 'train.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in jsonl_rows))

    config = {
        'adapter_module': 'recipe.agent_benchmarks.skillopt_rl_adapter',
        'base_model': MODEL,
        'initial_adapter': None,
        'world_size': 2,
        'train_batch_size': 1,
        'train': str(job / 'train.jsonl'),
        'training_task_ids': ids,
        'test_task_ids': list(splits['test']),
        'environment_config': {
            'benchmark': benchmark,
            'catalog_path': str(job / 'catalog.json'),
            'docs_dir': str(office_mod.DEFAULT_DOCS.resolve()),
            'max_rounds': rl_limits['max_rounds'],
            'sampling': {'temperature': 1.0, 'top_p': 1.0, 'top_k': 40, 'presence_penalty': 2.0},
        },
        **rl_limits,
        'total_epochs': 3,
        'total_training_steps': 3 * len(ids),
        'save_freq': len(ids),
        'max_actor_ckpt_to_keep': 2,
        'enable_activation_offload': True,
        'activation_offload_backend': 'torch',
        'learning_rate': 1e-6,
        'beta': 0.02,
        'lora_target_modules': 'all-linear',
        'seed': 42,
        'ray_address': '219.223.187.24:6392',
        'project_name': f'layerevo_{benchmark}_best_l1_grpo',
        'reward_mode': 'docvqa_anls' if benchmark == 'docvqa' else 'native_success',
    }
    from recipe.agent_benchmarks.skillopt_rl_adapter import load_training_rows
    load_training_rows(config)
    return config, state


async def sync_training(benchmark: str) -> None:
    folders = [
        'recipe/agent_benchmarks',
        'recipe/verl',
        'layerevo/rl/grpo',
    ]
    if benchmark == 'livemathematicianbench':
        folders += ['recipe/livemathematicianbench', 'data/livemathematicianbench']
    elif benchmark == 'docvqa':
        folders += ['recipe/docvqa', 'data/docvqa']
    elif benchmark == 'searchqa':
        folders += ['recipe/searchqa', 'data/searchqa']
    elif benchmark == 'officeqa':
        folders += ['recipe/officeqa', 'benchmarks/officeqa', 'data/officeqa']
    elif benchmark == 'spreadsheetbench':
        folders += [
            'recipe/spreadsheet_evolution',
            'benchmarks/spreadsheetbench',
            '.external/SpreadsheetBench/inference',
            '.external/SpreadsheetBench/evaluation',
            '.external/SpreadsheetBench/data/spreadsheetbench_verified_400',
            '.external/SpreadsheetBench/data/spreadsheetbench_verified_400_gt',
        ]
    for folder in folders:
        src = REPO / folder
        if src.exists():
            await command([
                'rsync', '-az', '--mkpath', '--exclude=__pycache__', '--exclude=outputs/',
                str(src) + '/', f'{REMOTE}:{src}/',
            ])


async def run_benchmark_rl(
    queue_root: Path,
    benchmark: str,
    state_map: dict,
    flush_status,
    *,
    tag_date: str = '20261205',
) -> dict:
    root = RUNS / f'{benchmark}_best_l1_grpo3_{tag_date}'
    root.mkdir(parents=True, exist_ok=True)
    if relay._is_complete(root / 'summary.json'):
        existing = read(root / 'summary.json')
        state_map[benchmark] = {
            'state': 'complete',
            'output': str(root),
            'selected_epoch': existing.get('selected_epoch'),
            'before_rl': existing.get('before_rl'),
            'test': existing.get('test'),
            'updated_at': time.time(),
        }
        flush_status()
        return existing

    winner = select_global_best(benchmark)
    write(root / 'selected_l1_winner.json', winner)
    write(root / 'fixed_state.json', winner['policy'])
    (root / 'fixed_skill.md').write_text(winner['policy'].get('skills', ''))

    state_map[benchmark] = {
        'state': 'preparing',
        'output': str(root),
        'winner_run': winner['run_name'],
        'winner_epoch': winner['epoch'],
        'before_rl': winner['primary_score'],
        'updated_at': time.time(),
    }
    flush_status()

    if benchmark == 'officeqa':
        os.environ['OFFICEQA_MAX_TOOL_TURNS'] = '40'

    config, state = await prepare_rl(root, benchmark, winner)
    job = root / 'train'
    write(job / 'preserve_checkpoints.json', {'reason': 'pending epoch evaluation and exact training resume'})
    write(root / 'manifest.json', {
        'benchmark': benchmark,
        'epochs': 3,
        'fixed_l1_source': winner['run_dir'],
        'fixed_l1_epoch': winner['epoch'],
        'uses_case_memory': bool(winner.get('case_memory_policy')),
        'before_rl': winner['primary_score'],
        'base_model': MODEL,
        'evolved_layers': ['L3 RL'],
        'reward': 'continuous DocVQA ANLS in [0, 1]' if benchmark == 'docvqa' else 'terminal native correctness 0/1',
        'selection': 'test every epoch; best of three trained checkpoints; earliest wins ties',
        'test_selected_exploratory': True,
        'training_tasks': len(config['training_task_ids']),
        'rollouts_per_prompt': 8,
        'lora_rank': 16,
        'lora_alpha': 32,
        'lora_target_modules': 'all-linear',
        'learning_rate': 1e-6,
        'save': 'once per epoch',
        'gpus': 2,
        'max_context': config['max_context'],
        'max_response_tokens_including_feedback': config['max_response_length'],
    })

    await sync_training(benchmark)
    backend = DualBackend(root, tool_calling=(benchmark in {'officeqa', 'docvqa'}))
    records = []
    adapter_mod = ADAPTERS[benchmark]

    for epoch in range(1, 4):
        folder = root / f'epoch{epoch:02d}'
        folder.mkdir(exist_ok=True)
        if (folder / 'result.json').exists():
            records.append(read(folder / 'result.json'))
            continue

        step = epoch * len(config['training_task_ids'])
        checkpoint = job / f'checkpoints/global_step_{step}'
        if not checkpoint.exists():
            write(job / 'config.json', {**config, 'stop_after_step': step})
            await backend.stop()
            await command(['systemctl', '--user', 'stop', 'layerevo-embedding.service'])
            state_map[benchmark].update(state=f'rl_train_e{epoch}', epoch=epoch, target_step=step, updated_at=time.time())
            flush_status()
            write(root / 'status.json', {
                'state': 'running', 'stage': 'rl_train', 'epoch': epoch, 'target_step': step, 'time': time.time(),
            })
            await command(['bash', REPO / 'recipe/verl/run_dual_job.sh', job], job / 'train.log')

        exported = job / f'boundary_export_{step}/export.json'
        if not exported.exists() and not (job / 'no_update.json').exists():
            await command([
                ENV / 'bin/python', '-m', 'recipe.verl.export_adapter',
                '--checkpoint', checkpoint / 'actor',
                '--output', job / f'boundary_export_{step}',
                '--base-model', MODEL,
                '--exclude-modules', '.*visual.*',
            ], folder / 'export.log')

        adapter_path = read(exported)['adapter'] if exported.exists() else None
        await backend.ensure(adapter_path)
        state_map[benchmark].update(state=f'rl_test_e{epoch}', epoch=epoch, adapter=adapter_path, updated_at=time.time())
        flush_status()
        write(root / 'status.json', {'state': 'running', 'stage': 'rl_test', 'epoch': epoch, 'time': time.time()})

        eval_state = {**state, 'adapter': adapter_path}
        eval_state = await _prepare_case_state(
            folder / 'test', config['test_task_ids'], eval_state, winner, config['training_task_ids'],
        )
        test_summary = await adapter_mod.phase(
            folder / 'test', config['test_task_ids'], eval_state, 1, f'{root.name}-e{epoch}',
        )
        row = {'epoch': epoch, 'step': step, 'test': test_summary, 'adapter': adapter_path}
        write(folder / 'result.json', row)
        records.append(row)
        write(root / 'epoch_results.json', records)

    if benchmark == 'docvqa':
        selected = max(
            records,
            key=lambda r: (
                _docvqa_mean_anls(root / f"epoch{r['epoch']:02d}" / 'test', r['test']),
                int(r['test'].get('passed') or 0),
                -r['epoch'],
            ),
        )
    else:
        selected = max(records, key=lambda r: (int(r['test'].get('passed') or 0), -r['epoch']))

    summary = {
        'state': 'complete',
        'benchmark': benchmark,
        'winner_l1': {'run_name': winner['run_name'], 'epoch': winner['epoch'], 'before_rl': winner['primary_score']},
        'epochs': records,
        'selected_epoch': selected['epoch'],
        'adapter': selected['adapter'],
        'test': selected['test'],
        'before_rl': winner['primary_score'],
        'test_selected_exploratory': True,
    }
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'state': 'complete', 'time': time.time()})
    state_map[benchmark].update(
        state='complete',
        selected_epoch=selected['epoch'],
        test=selected['test'],
        updated_at=time.time(),
    )
    flush_status()
    return summary


async def _wait_markers_ready(wait_markers: list[Path], on_tick, poll_seconds: float) -> None:
    while True:
        ready = True
        for marker in wait_markers:
            if not marker.exists():
                ready = False
                break
            try:
                payload = read(marker)
            except Exception:
                ready = False
                break
            if payload.get('state') not in {'complete', 'complete_with_errors'}:
                ready = False
                break
        if ready:
            return
        on_tick()
        await asyncio.sleep(poll_seconds)


async def run(
    queue_root: Path = DEFAULT_ROOT,
    benchmarks: tuple[str, ...] = DEFAULT_BENCHMARKS,
    wait_markers: tuple[Path, ...] = DEFAULT_WAIT_MARKERS,
    poll_seconds: float = 30.0,
) -> dict:
    queue_root = queue_root.resolve()
    queue_root.mkdir(parents=True, exist_ok=True)
    jobs_state: dict[str, dict] = {}
    phase = {'stage': 'waiting_l1'}

    def flush_status() -> None:
        done = {'complete', 'failed'}
        overall = (
            'waiting_l1'
            if phase['stage'] == 'waiting_l1'
            else ('complete' if jobs_state and all(v.get('state') in done for v in jobs_state.values()) else 'running')
        )
        write(queue_root / 'status.json', {
            'state': overall,
            'benchmarks': list(benchmarks),
            'waiting_for': [str(m) for m in wait_markers],
            'jobs': jobs_state,
            'updated_at': time.time(),
        })

    flush_status()
    await _wait_markers_ready(list(wait_markers), on_tick=flush_status, poll_seconds=poll_seconds)

    phase['stage'] = 'running'
    flush_status()
    results = {}
    errors = {}
    for benchmark in benchmarks:
        try:
            results[benchmark] = await run_benchmark_rl(queue_root, benchmark, jobs_state, flush_status)
        except Exception as exc:
            err = f'{type(exc).__name__}: {exc}'
            errors[benchmark] = err
            jobs_state.setdefault(benchmark, {})
            jobs_state[benchmark].update(state='failed', error=err, updated_at=time.time())
            flush_status()
            print(f'[post_l1_grpo:{benchmark}] failed; continuing to next benchmark: {err}', flush=True)
            traceback.print_exc()

    summary = {
        'state': 'complete_with_errors' if errors else 'complete',
        'benchmarks': list(benchmarks),
        'results': results,
        'errors': errors,
        'updated_at': time.time(),
    }
    write(queue_root / 'summary.json', summary)
    flush_status()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--benchmarks', nargs='+', default=list(DEFAULT_BENCHMARKS))
    parser.add_argument('--wait-for', nargs='*', type=Path, default=None)
    parser.add_argument('--poll-seconds', type=float, default=30.0)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    wait_markers = tuple(args.wait_for) if args.wait_for is not None else DEFAULT_WAIT_MARKERS
    asyncio.run(run(root, tuple(args.benchmarks), wait_markers=wait_markers, poll_seconds=args.poll_seconds))


if __name__ == '__main__':
    main()
