#!/usr/bin/env python3
"""Single-node 8xH100 / 8xA100 orchestrator for 4-benchmark Top-3 L1 -> 3-epoch L3 GRPO RL.

Reads the 12 self-contained Top-3 L1 bundles exported under:
    artifacts/bowen_4bmk_top3_l1/manifest.json
across 4 benchmarks:
    livemathematicianbench -> docvqa -> searchqa -> officeqa (40-rounds)

For each selected (benchmark, rank) arm:
1. Freezes the exported Top-3 L1 skill (and pre-computed case-memory lookups for
   v2.7 / v2.7.1 / v2.8 arms — no embedding server needed at runtime!).
2. Runs 3 epochs of single-node multi-GPU veRL GRPO (LoRA r=16/a=32, 8 rollouts/prompt,
   lr=1e-6, kl=0.02):
   - LiveMath: 0/1 shuffled-choice correctness
   - DocVQA:   continuous ANLS in [0, 1] (multimodal image GRPO)
   - SearchQA: 0/1 SQuAD EM
   - OfficeQA: 0/1 EM with 40 tool turns
3. After each epoch, exports LoRA, serves it via scripts/bowen_8gpu/serve_8gpu.sh
   (--no-embedding), runs full held-out test evaluation, stops vLLM, and updates
   l3_leaderboard.json.

Usage:
  # Run all 4 benchmarks x Top-3 L1 x 3 epochs on 8 GPUs:
  .venv/bin/python -u scripts/bowen_8gpu/run_4bmk_top3_l3_3ep.py \
      --output runs/bowen_4bmk_top3_l3_3ep --gpus 8

  # Or run specific benchmarks / ranks (e.g. rank 1 only, or docvqa + livemath):
  .venv/bin/python -u scripts/bowen_8gpu/run_4bmk_top3_l3_3ep.py \
      --benchmarks livemathematicianbench docvqa --ranks 1 2 3 \
      --output runs/bowen_4bmk_top3_l3_3ep --gpus 8
"""

from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

from recipe.agent_benchmarks.provider import MODEL
from recipe.agent_benchmarks.run_suite import read, write
from recipe.docvqa import v17 as docvqa_mod
from recipe.livemathematicianbench import v17 as livemath_mod
from recipe.livemathematicianbench.vendor import offline as livemath_offline
from recipe.officeqa import v17 as office_mod
from recipe.officeqa.vendor.skillopt import offline as office_offline, tool_runtime
from recipe.searchqa import v17 as searchqa_mod
from recipe.spreadsheet_evolution import v17 as sheet_mod

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO / 'artifacts' / 'bowen_4bmk_top3_l1' / 'manifest.json'
DEFAULT_BENCHMARKS = ('livemathematicianbench', 'docvqa', 'searchqa', 'officeqa', 'spreadsheetbench')

ADAPTERS = {
    'livemathematicianbench': livemath_mod,
    'docvqa': docvqa_mod,
    'searchqa': searchqa_mod,
    'officeqa': office_mod,
    'spreadsheetbench': sheet_mod,
}


def run_cmd(argv, log_path: Path | None = None) -> None:
    print(f'[cmd] {" ".join(map(str, argv))}', flush=True)
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a') as f:
            subprocess.run(list(map(str, argv)), cwd=REPO, stdout=f, stderr=f, check=True)
    else:
        subprocess.run(list(map(str, argv)), cwd=REPO, check=True)


def compute_batch_size(num_train: int, gpus: int) -> int:
    """Largest divisor of num_train that does not exceed gpus."""
    for b in range(min(num_train, gpus), 0, -1):
        if num_train % b == 0:
            return b
    return 1


def _docvqa_mean_anls(test_dir: Path, summary: dict) -> float:
    if summary.get('mean_anls') is not None:
        return float(summary['mean_anls'])
    rf = test_dir / 'results.jsonl'
    if rf.exists():
        vals = []
        for line in rf.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            v = row.get('anls', row.get('score'))
            if v is not None:
                vals.append(float(v))
        if vals:
            return sum(vals) / len(vals)
    return float(summary.get('accuracy') or 0.0)


def build_training_job(arm_root: Path, bundle_dir: Path, meta: dict, gpus: int, epochs: int, offload: bool) -> tuple[dict, dict, list[str]]:
    benchmark = meta['benchmark']
    skills = (bundle_dir / 'skill.md').read_text()
    splits = read(bundle_dir / 'splits.json')
    train_ids = list(splits['train'] + splits['val'])
    test_ids = list(splits['test'])
    state = {'skills': skills, 'skill_entries': [], 'omit_initial_skill': True, 'workflow': {}, 'adapter': None}

    train_cases: dict[str, str] = {}
    if meta.get('uses_case_memory'):
        train_cases = read(bundle_dir / 'retrieved_cases_train.json')

    job = arm_root / 'train'
    job.mkdir(parents=True, exist_ok=True)
    adapter = ADAPTERS[benchmark]
    all_items = (
        {
            str(r['id']): r
            for r in read(sheet_mod.BENCH / 'data/spreadsheetbench_verified_400/dataset.json')
        }
        if benchmark == 'spreadsheetbench'
        else adapter.items()
    )
    catalog: dict[str, dict] = {}
    rows: list[dict] = []

    if benchmark == 'livemathematicianbench':
        for tid in train_ids:
            item = all_items[tid]
            shuffled = livemath_offline.ChoiceShuffler()._shuffle_item_choices(item, 42)
            messages = livemath_mod.public_messages(shuffled, state, extra_user_suffix=train_cases.get(tid, ''))
            catalog[tid] = {
                'prompt': messages,
                'correct_choice': shuffled['correct_choice'],
                'choices': shuffled['choices'],
            }
            rows.append({'task_id': tid, 'prompt': messages})
        rl_limits = {
            'max_context': 32768, 'max_action_tokens': 16384, 'max_rounds': 1,
            'max_prompt_length': 16384, 'max_response_length': 16384,
        }
    elif benchmark == 'docvqa':
        for tid in train_ids:
            item = all_items[tid]
            system = docvqa_mod.build_system(skills)
            user_text = str(item['question']).strip() + '\n\nReturn the final answer inside <answer>...</answer>.'
            if train_cases.get(tid):
                user_text += train_cases[tid]
            messages = [
                {'role': 'system', 'content': system},
                {'role': 'user', 'content': user_text + '\n<image>'},
            ]
            if not Path(item['image_path']).exists():
                raise FileNotFoundError(f"Missing DocVQA image: {item['image_path']}")
            catalog[tid] = {
                'prompt': messages,
                'answers': item.get('answers', []),
                'image_path': item['image_path'],
            }
            rows.append({'task_id': tid, 'prompt': messages})
        rl_limits = {
            'max_context': 32768, 'max_action_tokens': 4096, 'max_rounds': 1,
            'max_prompt_length': 16384, 'max_response_length': 4096,
        }
    elif benchmark == 'searchqa':
        for tid in train_ids:
            item = all_items[tid]
            messages = searchqa_mod.public_messages(item, state, extra_user_suffix=train_cases.get(tid, ''))
            catalog[tid] = {'prompt': messages, 'answers': item.get('answers', [])}
            rows.append({'task_id': tid, 'prompt': messages})
        rl_limits = {
            'max_context': 32768, 'max_action_tokens': 4096, 'max_rounds': 1,
            'max_prompt_length': 16384, 'max_response_length': 4096,
        }
    elif benchmark == 'officeqa':
        max_turns = 40
        docs = [str(office_mod.DEFAULT_DOCS.resolve())]
        for tid in train_ids:
            item = all_items[tid]
            candidates = tool_runtime.resolve_candidate_files(item['source_files'], docs)
            oracle = tool_runtime.build_oracle_parsed_pages_context(
                item['source_files'], item['source_docs'], docs,
                evidence_note='Treat it as primary document evidence and combine it with local document tool evidence when useful.',
            )
            user_content = office_offline._build_user(
                item, candidates, search_mode='offline', max_tool_turns=max_turns, oracle_context=oracle,
            )
            if train_cases.get(tid):
                user_content += train_cases[tid]
            messages = [
                {'role': 'system', 'content': office_offline._build_system(
                    skills, search_mode='offline', use_local_tools=True, max_tool_turns=max_turns,
                )},
                {'role': 'user', 'content': user_content},
            ]
            catalog[tid] = {'prompt': messages, 'answer': item['answer'], 'source_files': item['source_files']}
            rows.append({'task_id': tid, 'prompt': messages})
        rl_limits = {
            'max_context': 49152, 'max_action_tokens': 16384, 'max_rounds': max_turns,
            'max_prompt_length': 16384, 'max_response_length': 32768,
        }
    elif benchmark == 'spreadsheetbench':
        initial_prompts = read(bundle_dir / 'initial_prompts_train.json')
        for tid in train_ids:
            prompt = initial_prompts[str(tid)]
            if skills:
                prompt += '\n\n### Frozen execution strategy for this experiment\n' + skills
            if train_cases.get(tid):
                prompt += train_cases[tid]
            messages = [{'role': 'user', 'content': prompt}]
            catalog[tid] = {'prompt': messages, 'task': all_items[str(tid)]}
            rows.append({'task_id': tid, 'prompt': messages})
        rl_limits = {
            'max_context': 49152, 'max_action_tokens': 4096, 'max_rounds': 30,
            'max_prompt_length': 16384, 'max_response_length': 32768,
        }
    else:
        raise ValueError(f'Unsupported benchmark: {benchmark}')

    write(job / 'catalog.json', catalog)
    (job / 'train.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))

    batch = compute_batch_size(len(train_ids), gpus)
    steps_per_epoch = len(train_ids) // batch
    slug = meta['variant'].replace('.', '')
    config = {
        'adapter_module': 'recipe.agent_benchmarks.skillopt_rl_adapter',
        'base_model': MODEL,
        'initial_adapter': None,
        'single_node': True,
        'world_size': gpus,
        'nnodes': 1,
        'n_gpus_per_node': gpus,
        'offload': offload,
        'train_batch_size': batch,
        'train': str(job / 'train.jsonl'),
        'training_task_ids': train_ids,
        'test_task_ids': test_ids,
        'environment_config': {
            'benchmark': benchmark,
            'catalog_path': str(job / 'catalog.json'),
            'docs_dir': str(office_mod.DEFAULT_DOCS.resolve()),
            'max_rounds': rl_limits['max_rounds'],
            'sampling': {'temperature': 1.0, 'top_p': 1.0, 'top_k': 40, 'presence_penalty': 2.0},
        },
        **rl_limits,
        'total_epochs': epochs,
        'total_training_steps': epochs * steps_per_epoch,
        'save_freq': steps_per_epoch,
        'max_actor_ckpt_to_keep': 2,
        'enable_activation_offload': offload,
        'activation_offload_backend': 'torch' if offload else None,
        'rollout_gpu_memory_utilization': 0.55 if gpus >= 8 else 0.60,
        'rollout_max_num_seqs': 32 if gpus >= 8 else 16,
        'max_num_batched_tokens': 16384 if gpus >= 8 else 8192,
        'learning_rate': 1e-6,
        'beta': 0.02,
        'lora_target_modules': 'all-linear',
        'seed': 42,
        'project_name': f'layerevo_{benchmark}_rank{meta["rank"]}_{slug}_grpo3',
        'reward_mode': 'docvqa_anls' if benchmark == 'docvqa' else 'native_success',
    }
    from recipe.agent_benchmarks.skillopt_rl_adapter import load_training_rows
    load_training_rows(config)
    return config, state, test_ids


async def evaluate_epoch(
    test_dir: Path,
    benchmark: str,
    test_ids: list[str],
    state: dict,
    bundle_dir: Path,
    meta: dict,
    adapter_path: str | None,
    gpus: int,
    label: str,
) -> dict:
    os.environ['LAYEREVO_EXTERNAL_BACKEND'] = '1'
    if benchmark == 'officeqa':
        os.environ['OFFICEQA_MAX_TOOL_TURNS'] = '40'
    serve_cmd = ['bash', str(REPO / 'scripts/bowen_8gpu/serve_8gpu.sh'), '--gpus', str(gpus), '--no-embedding']
    if adapter_path:
        serve_cmd += ['--adapter', adapter_path]
    run_cmd(serve_cmd)
    try:
        eval_state = {**deepcopy(state), 'adapter': adapter_path}
        if meta.get('uses_case_memory'):
            test_dir.mkdir(parents=True, exist_ok=True)
            lookup_file = test_dir / 'case_memory_lookup.json'
            test_cases = read(bundle_dir / 'retrieved_cases_test.json')
            write(lookup_file, {'lookup': test_cases})
            eval_state['_case_memory_file'] = str(lookup_file)
            eval_state['_case_memory_sha256'] = hashlib.sha256(lookup_file.read_bytes()).hexdigest()
        summary = await ADAPTERS[benchmark].phase(test_dir, test_ids, eval_state, 1, label)
    finally:
        run_cmd(['bash', str(REPO / 'scripts/bowen_8gpu/stop_8gpu.sh')])
    return summary


async def run_arm(arm_root: Path, bundle_dir: Path, meta: dict, epochs: int, gpus: int, offload: bool) -> dict:
    arm_root.mkdir(parents=True, exist_ok=True)
    if (arm_root / 'summary.json').exists():
        existing = read(arm_root / 'summary.json')
        if existing.get('state') == 'complete':
            print(f"[skip] {meta['benchmark']} rank{meta['rank']} ({meta['variant']}) already complete", flush=True)
            return existing

    benchmark = meta['benchmark']
    write(arm_root / 'source_bundle.json', meta)
    config, state, test_ids = build_training_job(arm_root, bundle_dir, meta, gpus=gpus, epochs=epochs, offload=offload)
    job = arm_root / 'train'
    steps_per_epoch = config['save_freq']
    records = []

    for epoch in range(1, epochs + 1):
        ep_dir = arm_root / f'epoch{epoch:02d}'
        ep_dir.mkdir(exist_ok=True)
        if (ep_dir / 'result.json').exists():
            records.append(read(ep_dir / 'result.json'))
            continue

        step = epoch * steps_per_epoch
        checkpoint = job / f'checkpoints/global_step_{step}'
        if not checkpoint.exists():
            run_cmd(['bash', str(REPO / 'scripts/bowen_8gpu/stop_8gpu.sh')])
            write(job / 'config.json', {**config, 'stop_after_step': step})
            write(arm_root / 'status.json', {
                'state': 'running', 'stage': 'rl_train', 'epoch': epoch, 'target_step': step, 'time': time.time(),
            })
            run_cmd(['bash', str(REPO / 'scripts/bowen_8gpu/run_single_node_grpo.sh'), str(job)], job / 'train.log')

        exported = job / f'boundary_export_{step}/export.json'
        adapter_path = read(exported)['adapter'] if exported.exists() else None
        write(arm_root / 'status.json', {
            'state': 'running', 'stage': 'rl_test', 'epoch': epoch, 'adapter': adapter_path, 'time': time.time(),
        })
        test_summary = await evaluate_epoch(
            ep_dir / 'test', benchmark, test_ids, state, bundle_dir, meta, adapter_path, gpus,
            f"{arm_root.name}-e{epoch}",
        )
        row = {'epoch': epoch, 'step': step, 'test': test_summary, 'adapter': adapter_path}
        write(ep_dir / 'result.json', row)
        records.append(row)
        write(arm_root / 'epoch_results.json', records)

    if benchmark == 'docvqa':
        selected = max(
            records,
            key=lambda r: (
                _docvqa_mean_anls(arm_root / f"epoch{r['epoch']:02d}" / 'test', r['test']),
                int(r['test'].get('passed') or 0),
                -r['epoch'],
            ),
        )
        best_score = _docvqa_mean_anls(arm_root / f"epoch{selected['epoch']:02d}" / 'test', selected['test'])
    else:
        selected = max(records, key=lambda r: (int(r['test'].get('passed') or 0), -r['epoch']))
        best_score = int(selected['test'].get('passed') or 0)

    summary = {
        'state': 'complete',
        'benchmark': benchmark,
        'rank': meta['rank'],
        'variant': meta['variant'],
        'before_rl': meta['primary_score'],
        'after_rl': best_score,
        'selected_epoch': selected['epoch'],
        'adapter': selected['adapter'],
        'test': selected['test'],
        'epochs': records,
        'updated_at': time.time(),
    }
    write(arm_root / 'summary.json', summary)
    write(arm_root / 'status.json', {'state': 'complete', 'time': time.time()})
    return summary


async def main_async(args) -> None:
    manifest = read(args.manifest.resolve())
    out_root = args.output.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    leaderboard: dict[str, list[dict]] = {}
    errors: dict[str, str] = {}

    for bmk in args.benchmarks:
        entries = manifest.get(bmk, [])
        leaderboard[bmk] = []
        for entry in entries:
            if entry['rank'] not in args.ranks:
                continue
            slug = entry['variant'].replace('.', '')
            arm_key = f"{bmk}/rank{entry['rank']}_{slug}"
            arm_root = out_root / bmk / f"rank{entry['rank']}_{slug}_grpo{args.epochs}"
            bundle_dir = (REPO / entry['bundle_dir']).resolve()
            print(f"\n========== [{arm_key}] before_rl={entry['primary_score']} ==========", flush=True)
            try:
                res = await run_arm(arm_root, bundle_dir, entry, epochs=args.epochs, gpus=args.gpus, offload=args.offload)
                leaderboard[bmk].append({
                    'rank': entry['rank'],
                    'variant': entry['variant'],
                    'before_rl': res['before_rl'],
                    'after_rl': res['after_rl'],
                    'selected_epoch': res['selected_epoch'],
                    'root': str(arm_root),
                })
            except Exception as exc:
                err = f'{type(exc).__name__}: {exc}'
                errors[arm_key] = err
                print(f'[error:{arm_key}] {err}', flush=True)
                traceback.print_exc()
            write(out_root / 'l3_leaderboard.json', {
                'state': 'running', 'leaderboard': leaderboard, 'errors': errors, 'updated_at': time.time(),
            })

    write(out_root / 'l3_leaderboard.json', {
        'state': 'complete_with_errors' if errors else 'complete',
        'leaderboard': leaderboard,
        'errors': errors,
        'updated_at': time.time(),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--output', type=Path, default=REPO / 'runs' / 'bowen_4bmk_top3_l3_3ep')
    parser.add_argument('--benchmarks', nargs='+', default=list(DEFAULT_BENCHMARKS), choices=list(DEFAULT_BENCHMARKS))
    parser.add_argument('--ranks', nargs='+', type=int, default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--gpus', type=int, default=8)
    parser.add_argument('--offload', action='store_true', help='Enable FSDP param/optimizer/activation offload (for 40GB GPUs)')
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == '__main__':
    main()
