"""Dual-node VERL V1 + vLLM + FlashAttention 2 ALFWorld v5 pipeline (no HF/PEFT).

Upgrades over v4_alfworld_verl.py:
- Clean decoding: presence_penalty=0.0, top_k=-1, enable_thinking=False.
- Validation: avg@8 (8 samples per val task) across RL, L1+L2, and L1-only candidates.
- Final selection: chooses highest avg@8 score from all non-no_skill tiers, breaking ties
  by RL > L1+L2 > L1, then earlier round, then stable node ID.
- L2 threshold: min_semantic=0.6.
- RL loss: episode-equal weighting + zero-advantage group filtering via v5_episode_loss.
- Attention: FlashAttention 2 active from step 0 (flash_attention_tuning.json after_optimizer_step=0).
"""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from recipe.agent_benchmarks import v5
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'runs/v5_alfworld_verl'
REMOTE = os.environ.get('LAYEREVO_VERL_REMOTE', 'tsinghua@219.223.185.205')


def prepare_job(root, state, train_ids, test_ids, *, base_model=None, smoke=False):
    from recipe.alfworld.grpo_adapter import runtime_prompt
    from recipe.alfworld.official_session import OfficialSession
    from recipe.alfworld.text_baseline import public_observation, system_prompt
    from recipe.alfworld.v21_adapter import items
    from recipe.verl.v5_prepare import prepare_v5

    root = Path(root)
    job = root / 'train'
    job.mkdir(parents=True, exist_ok=True)
    spec = v5.specification('alfworld')
    ids = list(train_ids)
    env = {
        'benchmark': 'alfworld',
        'catalog_path': str(job / 'catalog.json'),
        'training_splits': ['train'],
        'fixed_skills': state['skills'],
        'omit_initial_skill': True,
        'runtime_system_prompt': system_prompt(False) + '\nEvolved reusable rules:\n' + state['skills'],
        'dynamic_case_state': {**state, 'l2_min_semantic': spec['l2']['min_semantic']},
        'l2_min_semantic': spec['l2']['min_semantic'],
        'sampling': {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'presence_penalty': 0.0},
    }
    catalog_rows = []
    train_rows = []
    all_items = items()
    for task in ids:
        session = OfficialSession(all_items[task]['game_file'])
        try:
            obs = public_observation(session, session.reset())
        finally:
            session.close()
        catalog_rows.append({
            'task_id': task,
            'game_file': all_items[task]['game_file'],
            'observation': obs,
            'native_observation': obs,
            'retrieved_cases': '',
        })
        train_rows.append({
            'task_id': task,
            'prompt': [
                {'role': 'system', 'content': runtime_prompt(env)},
                {'role': 'user', 'content': obs},
            ],
        })
    write(job / 'catalog.json', catalog_rows)
    (job / 'train.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in train_rows))

    config = {
        'adapter_module': 'recipe.verl.v5_adapter',
        'base_model': str(base_model or (REPO / '.models/Qwen3.5-4B')),
        'initial_adapter': None,
        'train': str(job / 'train.jsonl'),
        'training_task_ids': ids,
        'test_task_ids': list(test_ids),
        'environment_config': env,
        'single_node': False,
        'world_size': 2,
        'offload': True,
        'train_batch_size': 1,
        'max_context': 32768,
        'max_action_tokens': 4096,
        'max_rounds': 50,
        'max_prompt_length': 28608,
        'max_response_length': 4096,
        'total_epochs': 3,
        'total_training_steps': 1 if smoke else 3 * len(ids),
        'save_freq': 1 if smoke else len(ids),
        'stop_after_step': 1 if smoke else len(ids),
        'max_actor_ckpt_to_keep': 3,
        'enable_activation_offload': True,
        'segmented_action_training': True,
        'shuffle_train': False,
        'learning_rate': spec['rl']['learning_rate'],
        'beta': spec['rl']['beta'],
        'lora_rank': spec['rl']['lora_rank'],
        'lora_alpha': spec['rl']['lora_alpha'],
        'lora_target_modules': spec['rl']['lora_target_modules'],
        'lora_exclude_modules': spec['rl']['lora_exclude_modules'],
        'seed': spec['seed'],
        'lr_warmup_steps_ratio': 0.0,
        'ray_address': os.environ.get('LAYEREVO_RAY_ADDRESS', '219.223.187.24:6392'),
        'project_name': 'layerevo_v5_alfworld_verl',
        'reward_mode': 'native_success',
        'paired_microbatch_tokens': 24576,
        'paired_microbatch_sort_by_length': True,
    }
    write(job / 'config.json', config)
    return prepare_v5(job / 'config.json', job)


async def evaluate_avg_k(root, ids, state, *, samples=8, use_l2=True):
    """Evaluate ALFWorld on vLLM with clean v5 decoding (presence_penalty=0.0, top_k=-1) & avg@k."""
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer
    from recipe.agent_benchmarks.v4_alfworld_verl import EvaluationEnvironment
    from recipe.verl.v5_agent_loop import run_v5_dynamic_episode

    root = Path(root)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    root.mkdir(parents=True, exist_ok=True)
    eval_state = state if use_l2 else v5.l1_only_state(state)
    tokenizer = AutoTokenizer.from_pretrained(REPO / '.models/Qwen3.5-4B', local_files_only=True)
    clients = [
        AsyncOpenAI(base_url=f'http://127.0.0.1:{port}/v1', api_key='EMPTY', timeout=1200, max_retries=2)
        for port in (18090, 18091)
    ]
    semaphore = asyncio.Semaphore(8)

    async def one(index, task, sample):
        path = root / f'task{index:03d}_s{sample:02d}/result.json'
        if path.exists():
            return read(path)
        async with semaphore:
            env = EvaluationEnvironment(task, eval_state)

            async def generate(prompt, budget, request_id):
                response = await clients[(index + sample) % 2].completions.create(
                    model='qwen3.5-4b',
                    prompt=prompt,
                    max_tokens=budget,
                    temperature=1.0,
                    top_p=1.0,
                    presence_penalty=0.0,
                    seed=9000 + index * 100 + sample,
                    logprobs=1,
                    extra_body={'top_k': -1, 'return_token_ids': True, 'add_special_tokens': False},
                )
                choice = response.choices[0]
                return SimpleNamespace(
                    token_ids=choice.token_ids,
                    log_probs=choice.logprobs.token_logprobs,
                    stop_reason=choice.finish_reason,
                    extra_fields={},
                )

            if use_l2:
                result = await run_v5_dynamic_episode(
                    env.conversation, tokenizer, generate, env, path.parent, 32768, 4096, 50
                )
            else:
                from recipe.verl.episode import run_episode
                result = await run_episode(
                    env.conversation, tokenizer, generate, lambda _m: env, path.parent,
                    max_context=32768, max_action_tokens=4096, max_rounds=50,
                    max_response_tokens=32768, enable_thinking=False,
                )
            row = {'task_id': task, 'sample': sample, 'passed': bool(result['reward_score'])}
            write(path, row)
            return row

    try:
        rows = await asyncio.gather(
            *(one(i, t, s) for s in range(1, samples + 1) for i, t in enumerate(ids))
        )
    finally:
        for client in clients:
            await client.close()

    total = len(ids) * samples
    passed = sum(bool(r['passed']) for r in rows)
    summary = {
        'state': 'complete',
        'version': 'v5',
        'samples': samples,
        'use_l2': use_l2,
        'total': total,
        'passed': passed,
        'accuracy': passed / total if total else 0.0,
        'errors': 0,
        'rows': rows,
    }
    write(root / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--state-json', type=Path, default=None, help='Frozen L1+L2 state.json to prepare VERL job from')
    args = parser.parse_args()
    spec = v5.specification('alfworld')
    args.output.mkdir(parents=True, exist_ok=True)
    v5.write(args.output / 'specification.json', spec)
    if args.prepare_only:
        if args.state_json:
            state = read(args.state_json)
            receipt = prepare_job(args.output, state, spec['splits']['train'], spec['splits']['test'])
            print(json.dumps(receipt, indent=2))
        else:
            print(f'Prepared v5 ALFWorld VERL specification at {args.output} (not started).')
        return
    raise SystemExit('Pass --prepare-only to stage v5 artifacts, or invoke via v5_run.py when ready to launch.')


if __name__ == '__main__':
    main()
