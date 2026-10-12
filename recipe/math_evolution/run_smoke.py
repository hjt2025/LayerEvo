from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from layerevo.core.builder import RuntimeBuilder
from layerevo.core.model_config import ModelConfig
from layerevo.processors.context.strategies.system_prompt.template import TemplateSystemPromptBuilder
from layerevo.processors.context.system_prompt import SystemPromptProcessor
from layerevo.processors.evaluation.evaluation import EvaluationProcessor
from layerevo.providers.litellm_provider import LiteLLMProvider
from layerevo.tracing.journal import RunJournal

from recipe.math_evolution.tasks import (
    DATASETS, IntegerMathEvaluator, dataset_manifest, load_tasks, output_token_budget,
)


async def main(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    task = load_tasks(args.dataset, args.data_dir)[args.index]
    prompt_builder = TemplateSystemPromptBuilder(str(Path(__file__).with_name("math_agent.j2")))
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    prompt_tokens = len(tokenizer.apply_chat_template(
        [{"role": "system", "content": await prompt_builder.build()},
         {"role": "user", "content": task.description}],
        tokenize=True, return_dict=False, add_generation_prompt=True,
        enable_thinking=not args.disable_thinking,
    ))
    max_tokens = output_token_budget(args.max_tokens, args.context_limit, prompt_tokens)
    manifest = {
        "mode": "single_task_smoke", "datasets": dataset_manifest(args.data_dir),
        "model": args.model, "api_base": args.api_base,
        "requested_max_tokens": args.max_tokens, "max_tokens": max_tokens,
        "context_limit": min(args.context_limit, 32768), "prompt_tokens": prompt_tokens,
        "tokenizer": str(args.tokenizer.resolve()), "temperature": 0,
        "thinking": not args.disable_thinking,
        "dataset": args.dataset, "index": args.index,
    }
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Output directory already contains a different experiment")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    provider = LiteLLMProvider(
        f"openai/{args.model}", api_base=args.api_base, api_key="EMPTY",
        temperature=0, max_tokens=max_tokens,
        chat_template_kwargs={"enable_thinking": not args.disable_thinking},
        timeout=args.timeout,
    )
    config = (
        RuntimeBuilder()
        .slot(tracer=RunJournal(base_dir=str(root / "traces"), export_jsonl=True, silent=True))
        .add(SystemPromptProcessor(prompt_builder))
        .add(EvaluationProcessor(IntegerMathEvaluator(task.label)))
        .build()
    )
    runtime = ModelConfig(main=provider).agentic(config)
    try:
        result = await asyncio.wait_for(runtime.run(task), timeout=args.timeout)
    finally:
        await runtime.cleanup()
    record = {
        "task_id": task.metadata["task_id"], "split": task.metadata["split"],
        "exit_reason": result.exit_reason, "error": result.task_end.error,
        "evaluation": asdict(result.eval_result),
        "answer": task.label, "final_output": result.final_output,
        "input_tokens": result.task_end.total_input_tokens,
        "output_tokens": result.task_end.total_output_tokens,
        "run_id": result.task_end.run_id,
    }
    (root / "result.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "final_output"}, ensure_ascii=False, indent=2))
    if result.exit_reason != "done":
        raise RuntimeError(f"Smoke run did not complete: {result.exit_reason}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one real LayerEvo math trajectory; no evolution or weight training")
    parser.add_argument("--dataset", choices=DATASETS, default="dapo")
    parser.add_argument("--index", type=int, default=0, help="Zero-based index; fixed before inference")
    parser.add_argument("--data-dir", type=Path, default=Path("data/slime/retool"))
    parser.add_argument("--output", type=Path, default=Path("runs/math_dapo_aime_smoke"))
    parser.add_argument("--model", default="qwen3.5-4b")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--context-limit", type=int, default=32768)
    parser.add_argument("--tokenizer", type=Path, default=Path(".models/Qwen3.5-4B"))
    parser.add_argument("--timeout", type=float, default=1200)
    parser.add_argument("--disable-thinking", action="store_true")
    asyncio.run(main(parser.parse_args()))
