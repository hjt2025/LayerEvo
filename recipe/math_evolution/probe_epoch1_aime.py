"""Probe AIME 2024/2025 with the epoch1 GRPO adapter of the RL-enabled on-policy free arm.

Reuses the exact final-AIME machinery from run_six_suite (same prompt as the epoch1
acceptance eval, same sampling protocol) and writes results under
arms/on_policy_free/epoch1/l3_grpo/aime{year} so the arm's own final AIME paths
(arms/on_policy_free/aime{year}) stay untouched and resumable.
"""
import asyncio
from pathlib import Path

OUT = Path('/home/tsinghua/LayerEvo/runs/dapo_math_free_rl_256_dual_20261018')
ADAPTER = OUT / 'arms/on_policy_free/epoch1/l3_grpo/final_export/lora_adapter'
PROMPT = OUT / 'arms/on_policy_free/epoch1/candidate_prompt.j2'


class Args:
    pass


async def main():
    from transformers import AutoTokenizer
    from recipe.math_evolution import run_experiment as base
    from recipe.math_evolution.tasks import load_tasks
    from recipe.math_evolution.dual_backend import DualBackend

    args = Args()
    args.output = OUT
    args.tokenizer = Path('/home/tsinghua/LayerEvo/.models/Qwen3.5-4B')
    args.data_dir = Path('/home/tsinghua/LayerEvo/data/slime/retool')
    args.api_base, args.model = 'http://127.0.0.1:18092/v1', 'qwen3.5-4b'
    args.workers, args.timeout = 32, 3000
    args.temperature, args.top_p, args.top_k, args.presence_penalty = 1., 1., 40, 2.
    args.seed, args.disable_thinking, args.max_tokens = 6000, True, 32768

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    tests = {year: load_tasks(year, args.data_dir) for year in ['aime2024', 'aime2025']}
    backend = DualBackend(OUT)
    await backend.ensure(str(ADAPTER))
    for year, tasks in tests.items():
        await base.run_phase(args, tokenizer, f'arms/on_policy_free/epoch1/l3_grpo/{year}',
                             tasks, PROMPT, samples=12, per_record=True)
    await backend.stop()
    print('PROBE COMPLETE', flush=True)


if __name__ == '__main__':
    asyncio.run(main())
