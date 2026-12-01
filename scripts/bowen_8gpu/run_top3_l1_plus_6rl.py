#!/usr/bin/env python3
"""Stage 2 orchestrator for BoWen's 8xH100 / 8xA100 server:
Take the Top 3 winning ALFWorld L1 runs, freeze each run's best evolved L1 skill,
and run 6 epochs of online GRPO RL (single-node multi-GPU veRL) with full 134-task
unseen test evaluation after every epoch.

Usage:
  # Auto-load Top 3 from Stage 1 leaderboard:
  .venv/bin/python -u scripts/bowen_8gpu/run_top3_l1_plus_6rl.py \
      --leaderboard runs/bowen_alfworld_suite/l1_leaderboard.json \
      --output runs/bowen_alfworld_suite/top3_l1_6rl \
      --gpus 8

  # Or pass 3 explicit L1 run directories:
  .venv/bin/python -u scripts/bowen_8gpu/run_top3_l1_plus_6rl.py \
      --l1-runs runs/alfworld_l1_bowen_v29 runs/alfworld_l1_bowen_v27 runs/alfworld_l1_bowen_v24 \
      --output runs/bowen_alfworld_suite/top3_l1_6rl \
      --gpus 8
"""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from recipe.agent_benchmarks.provider import MODEL
from recipe.agent_benchmarks.run_suite import read, write
from recipe.alfworld import v21_adapter as alfworld
from recipe.alfworld.grpo_adapter import load_training_rows, runtime_prompt
from recipe.alfworld.merged_test_gate_l1 import training_tasks
from recipe.alfworld.official_session import OfficialSession
from recipe.alfworld.protocol import SEED
from recipe.alfworld.text_baseline import public_observation

REPO = Path(__file__).resolve().parents[2]


def run_cmd(argv, log_path=None):
    print(f'[cmd] {" ".join(map(str, argv))}', flush=True)
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a') as f:
            subprocess.run(list(map(str, argv)), cwd=REPO, stdout=f, stderr=f, check=True)
    else:
        subprocess.run(list(map(str, argv)), cwd=REPO, check=True)


def build_native_catalog(cache_path: Path):
    """Build exact native reset observations for all 57 ALFWorld train+val tasks."""
    if cache_path.exists():
        rows = read(cache_path)
        if len(rows) == 57:
            return rows
    print('[rl] Building native 57-task ALFWorld reset catalog...', flush=True)
    games = []
    for task in training_tasks():
        session = OfficialSession(task.game_file)
        try:
            obs = public_observation(session, session.reset())
        finally:
            session.close()
        games.append({'task_id': task.task_id, 'game_file': task.game_file, 'observation': obs})
    write(cache_path, games)
    return games


def load_l1_winner(run_dir: Path):
    summary = read(run_dir / 'summary.json')
    manifest = read(run_dir / 'manifest.json')
    if summary.get('state') != 'complete':
        raise ValueError(f'L1 run is not complete: {run_dir}')
    state = deepcopy(summary['selected_state'])
    if not state.get('skills'):
        raise ValueError(f'L1 run has empty selected skill: {run_dir}')
    version = manifest.get('version', run_dir.name).replace('L1 ', '').strip()
    return {
        'variant': version,
        'run_dir': str(run_dir.resolve()),
        'l1_score': int(summary['selected_test_score']),
        'baseline_score': int(summary['baseline']['passed']),
        'state': state,
    }


def prepare_rl_epoch(epoch_dir: Path, games: list[dict], fixed_skills: str,
                     initial_adapter: str | None, gpus: int, offload: bool,
                     project_name: str):
    train_dir = epoch_dir / 'train'
    train_dir.mkdir(parents=True, exist_ok=True)
    environment = {
        'training_splits': ['train', 'val'],
        'omit_initial_skill': True,
        'fixed_skills': fixed_skills,
        'fixed_workflow': {},
        'terminal_decision_only': False,
        'catalog_path': str((train_dir / 'catalog.json').resolve()),
        'sampling': {'temperature': 1.0, 'top_p': 1.0, 'top_k': 40, 'presence_penalty': 2.0},
    }
    write(train_dir / 'catalog.json', games)
    sys_prompt = runtime_prompt(environment)
    rows = [
        {'task_id': g['task_id'], 'prompt': [
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': g['observation']},
        ]}
        for g in games
    ]
    data_path = train_dir / 'train.jsonl'
    data_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))

    # 57 tasks * 8 generations/task = 456 trajectories/epoch; batch=1 -> 57 GRPO updates/epoch
    # (1 prompt * 8 generations = 8 sequences/step, divides cleanly on 1, 2, 4, or 8 GPUs)
    config = {
        'adapter_module': 'recipe.alfworld.grpo_adapter',
        'base_model': MODEL,
        'initial_adapter': initial_adapter,
        'single_node': True,
        'world_size': gpus,
        'nnodes': 1,
        'n_gpus_per_node': gpus,
        'offload': offload,
        'enforce_eager': False,
        'rollout_gpu_memory_utilization': 0.55 if not offload else 0.60,
        'train_batch_size': 1,
        'train': str(data_path.resolve()),
        'environment_config': environment,
        'max_context': 32768,
        'max_action_tokens': 4096,
        'max_rounds': 50,
        'max_prompt_length': 8192,
        'max_response_length': 24576,
        'total_training_steps': 57,
        'learning_rate': 1e-6,
        'beta': 0.02,
        'lora_target_modules': 'all-linear',
        'seed': SEED,
        'save_freq': 19,
        'project_name': project_name,
        'reward_mode': 'native_success',
    }
    write(train_dir / 'config.json', config)
    load_training_rows(config)
    return train_dir


async def evaluate_epoch(test_dir: Path, test_ids: list[str], state: dict, adapter: str | None,
                         gpus: int, label: str):
    os.environ['LAYEREVO_EXTERNAL_BACKEND'] = '1'
    os.environ.setdefault('ALFWORLD_CONCURRENCY', '64')
    serve_cmd = ['bash', str(REPO / 'scripts/bowen_8gpu/serve_8gpu.sh'), '--gpus', str(gpus), '--no-embedding']
    if adapter:
        serve_cmd += ['--adapter', adapter]
    run_cmd(serve_cmd)
    try:
        eval_state = {**deepcopy(state), 'adapter': adapter}
        summary = await alfworld.phase(test_dir, test_ids, eval_state, samples=1, label=label)
    finally:
        run_cmd(['bash', str(REPO / 'scripts/bowen_8gpu/stop_8gpu.sh')])
    return summary


async def run_arm_6rl(arm_root: Path, winner: dict, games: list[dict], test_ids: list[str],
                      epochs: int, gpus: int, offload: bool):
    arm_root.mkdir(parents=True, exist_ok=True)
    fixed_state = deepcopy(winner['state'])
    fixed_state['adapter'] = None
    fixed_skills = fixed_state['skills']
    (arm_root / 'fixed_skill.md').write_text(fixed_skills + '\n')
    write(arm_root / 'arm_manifest.json', {
        'variant': winner['variant'],
        'l1_source': winner['run_dir'],
        'l1_score': winner['l1_score'],
        'baseline_score': winner['baseline_score'],
        'rl_epochs': epochs,
        'gpus': gpus,
        'skill_sha256': hashlib.sha256(fixed_skills.encode()).hexdigest(),
    })

    adapter = None
    records = []
    for epoch in range(1, epochs + 1):
        ep_dir = arm_root / f'epoch{epoch:02d}'
        ep_result = ep_dir / 'result.json'
        if ep_result.exists():
            saved = read(ep_result)
            adapter = saved['adapter']
            records.append(saved)
            print(f"[{winner['variant']} RL ep{epoch:02d}] Cached: test={saved['test']['passed']}/134", flush=True)
            continue

        # 1. Ensure serving GPUs are freed before GRPO training
        run_cmd(['bash', str(REPO / 'scripts/bowen_8gpu/stop_8gpu.sh')])

        # 2. Prepare & run single-node multi-GPU GRPO epoch (57 tasks x 8 gens)
        train_dir = prepare_rl_epoch(
            ep_dir, games, fixed_skills, adapter, gpus=gpus, offload=offload,
            project_name=f"layerevo_alfworld_{winner['variant'].replace('.', '')}_grpo",
        )
        if not (train_dir / 'result.json').exists():
            print(f"[{winner['variant']} RL ep{epoch:02d}] Training 57 steps on {gpus} GPUs...", flush=True)
            run_cmd(['bash', str(REPO / 'scripts/bowen_8gpu/run_single_node_grpo.sh'), str(train_dir)],
                    log_path=train_dir / 'train.log')
            exported = None if (train_dir / 'no_update.json').exists() else read(train_dir / 'final_export/export.json')['adapter']
            write(train_dir / 'result.json', {
                'adapter': exported, 'updated': bool(exported), 'epoch': epoch,
                'training_tasks': 57, 'training_steps': 57, 'gpus': gpus,
            })
        next_adapter = read(train_dir / 'result.json')['adapter'] or adapter

        # 3. Evaluate on all 134 unseen ALFWorld test tasks with frozen L1 skill + trained LoRA
        print(f"[{winner['variant']} RL ep{epoch:02d}] Evaluating 134 unseen test tasks (adapter={next_adapter})...", flush=True)
        test_summary = await evaluate_epoch(
            ep_dir / 'test', test_ids, fixed_state, next_adapter, gpus=gpus,
            label=f"bowen-{winner['variant']}-rl-ep{epoch:02d}",
        )
        record = {
            'epoch': epoch,
            'adapter': next_adapter,
            'updated': bool(read(train_dir / 'result.json')['updated']),
            'test': test_summary,
            'time': time.time(),
        }
        write(ep_result, record)
        records.append(record)
        write(arm_root / 'epochs.json', records)
        adapter = next_adapter
        print(f"[{winner['variant']} RL ep{epoch:02d}] DONE: {test_summary['passed']}/134 ({test_summary['accuracy']*100:.2f}%)", flush=True)

    best = max(records, key=lambda r: (r['test']['passed'], -r['epoch']))
    arm_summary = {
        'state': 'complete',
        'variant': winner['variant'],
        'l1_source': winner['run_dir'],
        'baseline_score': winner['baseline_score'],
        'l1_only_score': winner['l1_score'],
        'best_rl_epoch': best['epoch'],
        'best_rl_score': best['test']['passed'],
        'best_adapter': best['adapter'],
        'epochs': records,
    }
    write(arm_root / 'summary.json', arm_summary)
    return arm_summary


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--leaderboard', type=Path, help='Stage 1 l1_leaderboard.json (auto-picks top_k_for_rl)')
    parser.add_argument('--l1-runs', nargs='+', type=Path, help='Explicit list of Top-3 L1 run directories')
    parser.add_argument('--output', type=Path, default=REPO / 'runs/bowen_alfworld_suite/top3_l1_6rl')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--gpus', type=int, default=8, help='GPUs per single-node GRPO job (4 or 8 recommended on H100/A100)')
    parser.add_argument('--offload', action='store_true', help='Enable FSDP2 param/optimizer CPU offload (not needed on 80GB H100/A100)')
    args = parser.parse_args()

    if not args.leaderboard and not args.l1_runs:
        raise SystemExit('Specify either --leaderboard or --l1-runs')

    if args.l1_runs:
        l1_dirs = [p.resolve() for p in args.l1_runs]
    else:
        lb = read(args.leaderboard.resolve())
        l1_dirs = [Path(row['run_dir']).resolve() for row in lb['top_k_for_rl']]

    winners = [load_l1_winner(d) for d in l1_dirs]
    out_root = args.output.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    games = build_native_catalog(out_root / 'rl_catalog_57.json')
    all_items = alfworld.items()
    test_ids = [tid for tid, row in all_items.items() if row['split'] == 'test']
    assert len(test_ids) == 134

    results = []
    for idx, winner in enumerate(winners, 1):
        arm_name = f"rank{idx}_{winner['variant'].replace('.', '')}"
        print(f"\n================ Stage 2 Arm {idx}/{len(winners)}: {winner['variant']} (L1={winner['l1_score']}/134) + {args.epochs}-epoch GRPO ================", flush=True)
        res = await run_arm_6rl(out_root / arm_name, winner, games, test_ids,
                                epochs=args.epochs, gpus=args.gpus, offload=args.offload)
        results.append(res)

    final = {'state': 'complete', 'epochs': args.epochs, 'gpus': args.gpus, 'arms': results, 'time': time.time()}
    write(out_root / 'top3_l1_6rl_summary.json', final)

    print('\n================ Final Top-3 L1 + 6-Epoch RL Summary ================')
    for r in results:
        curve = ' -> '.join(f"E{e['epoch']}:{e['test']['passed']}" for e in r['epochs'])
        print(f"{r['variant']:6s} | Base {r['baseline_score']}/134 -> L1 {r['l1_only_score']}/134 -> Best RL {r['best_rl_score']}/134 (E{r['best_rl_epoch']}) | {curve}")


if __name__ == '__main__':
    asyncio.run(main())
