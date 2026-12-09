"""ALFWorld L1 (v1.7) + L2-Episodic (v2.8 contrastive) + L3 GRPO (3 epochs)
with automatic post-DocVQA handoff and continuation to SpreadsheetBench -> LiveMath.

Start point:
- L1: v1.7 (`runs/alfworld_v17_best_grpo_20261115/fixed_skill.md`, 64/134 alone)
- L2-Episodic: v2.8 contrastive-compact (`min_semantic=0.48`, same-task excluded,
  reusing `v1.9.3` 171-entry training experience bank; L1+L2 baseline = 97/134 = 72.39%)
- L3: 3-epoch dual-4090D VERL GRPO on 57 train+val tasks (171 steps, 8 rollouts/prompt,
  LoRA r=16/a=32 all-linear, lr=1e-6, kl=0.02, native 0/1 episode success reward),
  keeping BOTH L1 v1.7 skill and L2 v2.8 retrieved cases active in training and 134-task test.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from benchmarks.alfworld.task import load_benchmark_tasks
from recipe.agent_benchmarks import alfworld_cloud_suite as alf_suite
from recipe.agent_benchmarks import post_l1_grpo_queue as grpo_q
from recipe.agent_benchmarks.case_retrieval import for_task
from recipe.agent_benchmarks.provider import MODEL
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import ENV, REMOTE, REPO, RUNS, command
from recipe.alfworld import arms as alf_arms
from recipe.alfworld.grpo_adapter import load_training_rows, runtime_prompt
from recipe.alfworld.official_session import OfficialSession
from recipe.alfworld.text_baseline import public_observation
from recipe.math_evolution.dual_backend import DualBackend

DEFAULT_OUTPUT = RUNS / 'alfworld_l1_v17_l2_v28_grpo3_20261209'
DEFAULT_DOCVQA_SUMMARY = RUNS / 'docvqa_best_l1_grpo3_20261205' / 'summary.json'
PRECOMPUTED_TEST_CASES = (
    RUNS / 'alfworld_cloud_suite_20261208' / 'l1_v17_plus_l2_v28_contrastive'
    / 'case_memory' / 'retrieved_cases.json'
)
FOLLOWUP_GRPO_BENCHMARKS = ('spreadsheetbench', 'livemathematicianbench')


def _ctl_embedding(action: str) -> None:
    subprocess.run(
        ['systemctl', '--user', action, 'layerevo-embedding.service'],
        check=False,
        capture_output=True,
        text=True,
    )


async def _wait_embedding_ready(timeout: float = 90.0) -> None:
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with opener.open('http://127.0.0.1:28196/v1/models', timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        await asyncio.sleep(2.0)
    raise RuntimeError('Timed out waiting for layerevo-embedding.service on 127.0.0.1:28196')


async def prepare_alfworld_l1_l2_grpo(root: Path) -> tuple[dict, dict, str]:
    """Prepare 57 train+val tasks with L1 v1.7 skill + L2 v2.8 contrastive retrieved cases."""
    v17_skills = alf_suite.V17_SKILL_PATH.read_text()
    train_tasks = load_benchmark_tasks('train') + load_benchmark_tasks('val')
    train_only_ids = [t.task_id for t in load_benchmark_tasks('train')]

    job = root / 'train'
    job.mkdir(parents=True, exist_ok=True)
    train_cm_file = job / 'case_memory' / 'retrieved_cases.json'
    if not train_cm_file.exists():
        _ctl_embedding('start')
        try:
            await _wait_embedding_ready()
            train_cm_state = await alf_suite.prepare_alfworld_v28_case_memory(
                job / 'case_memory', train_tasks, train_only_ids, min_semantic=0.48,
            )
        finally:
            _ctl_embedding('stop')
    else:
        train_cm_state = {
            '_case_memory_file': str(train_cm_file),
            '_case_memory_sha256': hashlib.sha256(train_cm_file.read_bytes()).hexdigest(),
        }

    # Prepare test retrieved_cases (reuse verified 97/134 lookup if present!)
    test_cm_dir = root / 'test_case_memory'
    test_cm_dir.mkdir(parents=True, exist_ok=True)
    test_cm_file = test_cm_dir / 'retrieved_cases.json'
    if not test_cm_file.exists():
        if PRECOMPUTED_TEST_CASES.exists():
            test_cm_file.write_bytes(PRECOMPUTED_TEST_CASES.read_bytes())
        else:
            _ctl_embedding('start')
            try:
                await _wait_embedding_ready()
                test_tasks = load_benchmark_tasks('test')
                await alf_suite.prepare_alfworld_v28_case_memory(
                    test_cm_dir, test_tasks, train_only_ids, min_semantic=0.48,
                )
            finally:
                _ctl_embedding('stop')

    environment = {
        'catalog_path': str((job / 'catalog.json').resolve()),
        'training_splits': ['train', 'val'],
        'fixed_skills': v17_skills,
        'omit_initial_skill': False,
        'fixed_workflow': {},
        'sampling': {'temperature': 1.0, 'top_p': 1.0, 'top_k': 40, 'presence_penalty': 2.0},
    }
    sys_prompt = runtime_prompt(environment)

    games = []
    rows = []
    for task in train_tasks:
        def _reset(gf=task.game_file):
            sess = OfficialSession(gf)
            try:
                obs = sess.reset()
                return public_observation(sess, obs)
            finally:
                if hasattr(sess, 'close'):
                    sess.close()
        native_obs = await asyncio.to_thread(_reset)
        obs_with_cases = native_obs + for_task(train_cm_state, task.task_id)
        games.append({
            'task_id': task.task_id,
            'game_file': task.game_file,
            'observation': obs_with_cases,
        })
        rows.append({
            'task_id': task.task_id,
            'prompt': [
                {'role': 'system', 'content': sys_prompt},
                {'role': 'user', 'content': obs_with_cases},
            ],
        })

    write(job / 'catalog.json', games)
    train_jsonl = job / 'train.jsonl'
    train_jsonl.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))

    config = {
        'adapter_module': 'recipe.alfworld.grpo_adapter',
        'base_model': MODEL,
        'initial_adapter': None,
        'world_size': 2,
        'train_batch_size': 1,
        'train': str(train_jsonl.resolve()),
        'environment_config': environment,
        'max_context': 49152,
        'max_action_tokens': 4096,
        'max_rounds': 50,
        'max_prompt_length': 12288,
        'max_response_length': 36864,
        'total_epochs': 3,
        'total_training_steps': 3 * len(train_tasks),
        'save_freq': len(train_tasks),
        'max_actor_ckpt_to_keep': 2,
        'enable_activation_offload': True,
        'activation_offload_backend': 'torch',
        'learning_rate': 1e-6,
        'beta': 0.02,
        'lora_target_modules': 'all-linear',
        'seed': alf_arms.SEED,
        'ray_address': '219.223.187.24:6392',
        'project_name': 'layerevo_alfworld_l1_v17_l2_v28_grpo',
        'reward_mode': 'native_success',
    }
    load_training_rows(config)

    eval_base_state = {
        'skills': v17_skills,
        'workflow': {},
        'adapter': None,
        'omit_initial_skill': False,
        '_case_memory_file': str(test_cm_file.resolve()),
        '_case_memory_sha256': hashlib.sha256(test_cm_file.read_bytes()).hexdigest(),
    }
    return config, eval_base_state, v17_skills


async def sync_alfworld_training() -> None:
    for folder in ['recipe/alfworld', 'recipe/agent_benchmarks', 'recipe/verl', 'layerevo/rl/grpo', 'benchmarks/alfworld']:
        src = REPO / folder
        if src.exists():
            await command([
                'rsync', '-az', '--mkpath', '--exclude=__pycache__', '--exclude=outputs/',
                str(src) + '/', f'{REMOTE}:{src}/',
            ])


async def run_alfworld_l1_l2_grpo(root: Path, state_map: dict, flush_status) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'summary.json').exists():
        existing = read(root / 'summary.json')
        if existing.get('state') == 'complete':
            state_map['alfworld_l1_l2_v28'] = {
                'state': 'complete',
                'output': str(root),
                'selected_epoch': existing.get('selected_epoch'),
                'before_rl': existing.get('before_rl'),
                'test': existing.get('test'),
                'updated_at': time.time(),
            }
            flush_status()
            return existing

    state_map['alfworld_l1_l2_v28'] = {
        'state': 'preparing',
        'output': str(root),
        'before_rl': 97,
        'updated_at': time.time(),
    }
    flush_status()

    config, eval_base_state, v17_skills = await prepare_alfworld_l1_l2_grpo(root)
    job = root / 'train'
    write(job / 'preserve_checkpoints.json', {'reason': 'pending epoch evaluation and exact training resume'})
    (root / 'fixed_skill.md').write_text(v17_skills)
    write(root / 'manifest.json', {
        'benchmark': 'alfworld',
        'ablation': 'L1 (v1.7) + L2-Episodic (v2.8 contrastive) + L3 GRPO (3 epochs)',
        'before_rl': 97,
        'before_rl_accuracy': 97 / 134,
        'epochs': 3,
        'training_tasks': 57,
        'test_tasks': 134,
        'rollouts_per_prompt': 8,
        'lora_rank': 16,
        'lora_alpha': 32,
        'learning_rate': 1e-6,
        'beta': 0.02,
    })

    await sync_alfworld_training()
    backend = DualBackend(root, tool_calling=False)
    records = []

    for epoch in range(1, 4):
        folder = root / f'epoch{epoch:02d}'
        folder.mkdir(exist_ok=True)
        if (folder / 'result.json').exists():
            records.append(read(folder / 'result.json'))
            continue

        step = epoch * 57
        checkpoint = job / f'checkpoints/global_step_{step}'
        if not checkpoint.exists():
            write(job / 'config.json', {**config, 'stop_after_step': step})
            await backend.stop()
            _ctl_embedding('stop')
            state_map['alfworld_l1_l2_v28'].update(
                state=f'rl_train_e{epoch}', epoch=epoch, target_step=step, updated_at=time.time(),
            )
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
        state_map['alfworld_l1_l2_v28'].update(
            state=f'rl_test_e{epoch}', epoch=epoch, adapter=adapter_path, updated_at=time.time(),
        )
        flush_status()
        write(root / 'status.json', {'state': 'running', 'stage': 'rl_test', 'epoch': epoch, 'time': time.time()})

        eval_state = {**eval_base_state, 'adapter': adapter_path}
        test_summary = await alf_arms.sample(folder / 'test', 'test', eval_state, 1)
        row = {'epoch': epoch, 'step': step, 'test': test_summary, 'adapter': adapter_path}
        write(folder / 'result.json', row)
        records.append(row)
        write(root / 'epoch_results.json', records)

    selected = max(records, key=lambda r: (int(r['test'].get('passed') or 0), -r['epoch']))
    summary = {
        'state': 'complete',
        'benchmark': 'alfworld',
        'ablation': 'L1 (v1.7) + L2-Episodic (v2.8 contrastive) + L3 GRPO',
        'before_rl': 97,
        'epochs': records,
        'selected_epoch': selected['epoch'],
        'adapter': selected['adapter'],
        'test': selected['test'],
        'test_selected_exploratory': True,
    }
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'state': 'complete', 'time': time.time()})
    state_map['alfworld_l1_l2_v28'].update(
        state='complete', selected_epoch=selected['epoch'], test=selected['test'], updated_at=time.time(),
    )
    flush_status()
    return summary


def stop_current_grpo_queue() -> None:
    subprocess.run(
        ['systemctl', '--user', 'disable', '--now', 'layerevo-post-l1-grpo-queue.service'],
        check=False,
        capture_output=True,
        text=True,
    )


async def run_insert_pipeline(
    output_root: Path = DEFAULT_OUTPUT,
    wait_docvqa_summary: Path | None = DEFAULT_DOCVQA_SUMMARY,
    followup_benchmarks: tuple[str, ...] = FOLLOWUP_GRPO_BENCHMARKS,
    poll_seconds: float = 5.0,
) -> dict:
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    jobs_state: dict[str, dict] = {}
    phase = {'stage': 'waiting_docvqa' if wait_docvqa_summary else 'running'}

    def flush() -> None:
        write(output_root / 'queue_status.json', {
            'state': phase['stage'],
            'wait_docvqa_summary': str(wait_docvqa_summary) if wait_docvqa_summary else None,
            'order': ['alfworld_l1_l2_v28', *followup_benchmarks],
            'jobs': jobs_state,
            'updated_at': time.time(),
        })

    flush()
    if wait_docvqa_summary is not None:
        await grpo_q._wait_markers_ready([wait_docvqa_summary], on_tick=flush, poll_seconds=poll_seconds)
        stop_current_grpo_queue()
        await asyncio.sleep(5.0)

    phase['stage'] = 'running'
    flush()
    errors = {}
    try:
        await run_alfworld_l1_l2_grpo(output_root, jobs_state, flush)
    except Exception as exc:
        err = f'{type(exc).__name__}: {exc}'
        errors['alfworld_l1_l2_v28'] = err
        jobs_state.setdefault('alfworld_l1_l2_v28', {}).update(state='failed', error=err, updated_at=time.time())
        flush()
        traceback.print_exc()

    for bmk in followup_benchmarks:
        try:
            await grpo_q.run_benchmark_rl(output_root, bmk, jobs_state, flush)
        except Exception as exc:
            err = f'{type(exc).__name__}: {exc}'
            errors[bmk] = err
            jobs_state.setdefault(bmk, {}).update(state='failed', error=err, updated_at=time.time())
            flush()
            traceback.print_exc()

    phase['stage'] = 'complete_with_errors' if errors else 'complete'
    summary = {'state': phase['stage'], 'jobs': jobs_state, 'errors': errors, 'updated_at': time.time()}
    write(output_root / 'queue_summary.json', summary)
    flush()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--wait-docvqa', type=Path, default=DEFAULT_DOCVQA_SUMMARY)
    parser.add_argument('--no-wait', action='store_true')
    parser.add_argument('--followup', nargs='*', default=list(FOLLOWUP_GRPO_BENCHMARKS))
    parser.add_argument('--poll-seconds', type=float, default=5.0)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'insert.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    wait_path = None if args.no_wait else args.wait_docvqa
    asyncio.run(run_insert_pipeline(
        output_root=root,
        wait_docvqa_summary=wait_path,
        followup_benchmarks=tuple(args.followup),
        poll_seconds=args.poll_seconds,
    ))


if __name__ == '__main__':
    main()
