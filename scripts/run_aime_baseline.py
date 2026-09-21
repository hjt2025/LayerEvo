"""Checkpointed local-vLLM baseline for the pinned AIME 2026 benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from benchmarks.aime import AIMEEvaluator, load_aime_tasks, make_aime_runtime
from layerevo.core.model_config import ModelConfig
from layerevo.providers.litellm_provider import LiteLLMProvider


async def main(args: argparse.Namespace) -> None:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed: set[str] = set()
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            try:
                completed.add(str(json.loads(line)["task_id"]))
            except (json.JSONDecodeError, KeyError):
                continue

    tasks = load_aime_tasks(max_tasks=args.num_tasks)
    provider_kwargs = {}
    if args.disable_thinking:
        # vLLM expects this as a top-level OpenAI-compatible request field;
        # it prevents Qwen3.5 from returning only a hidden reasoning block.
        provider_kwargs["chat_template_kwargs"] = {"enable_thinking": False}
    provider = LiteLLMProvider(
        f"openai/{args.model}", api_base=args.api_base, api_key="EMPTY",
        temperature=0, max_tokens=args.max_tokens, **provider_kwargs,
    )
    evaluator = AIMEEvaluator()
    semaphore = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()

    async def run_one(task) -> None:
        if task.task_id in completed:
            return
        async with semaphore:
            task.max_steps = args.max_steps
            runtime = ModelConfig(main=provider).agentic(make_aime_runtime(logs_dir=args.logs_dir))
            record = {"task_id": task.task_id, "answer": task.answer}
            try:
                result = await runtime.run(task)
                # A length-truncated derivation can end in an arbitrary
                # intermediate integer.  It is not a submitted AIME answer.
                extracted = (
                    evaluator.extract_answer([result.final_output])
                    if result.exit_reason == "done"
                    else ""
                )
                verdict = evaluator.evaluate_answer(extracted, task.answer)
                record.update(
                    prediction=extracted,
                    reward=verdict.score,
                    passed=verdict.passed,
                    exit_reason=result.exit_reason,
                    output_tokens=result.task_end.total_output_tokens,
                )
            except Exception as exc:
                record.update(
                    prediction="", reward=0.0, passed=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            finally:
                await runtime.cleanup()
        async with write_lock:
            with output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False), flush=True)

    await asyncio.gather(*(run_one(task) for task in tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5-4b")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--disable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", default="runs/aime2026_qwen35_4b_direct_baseline.jsonl")
    parser.add_argument("--logs-dir", default="runs")
    asyncio.run(main(parser.parse_args()))
