"""Run a checkpointed Qwen/vLLM static baseline on pinned WebShop goals."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from benchmarks.webshop import WebShopSession, WebShopTask, bind_session, make_webshop_runtime
from layerevo.core.model_config import ModelConfig
from layerevo.providers.litellm_provider import LiteLLMProvider


async def main(args: argparse.Namespace) -> None:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed: set[int] = set()
    if output.exists():
        for line in output.read_text().splitlines():
            try:
                completed.add(int(json.loads(line)["goal_index"]))
            except (ValueError, KeyError, json.JSONDecodeError):
                continue

    provider = LiteLLMProvider(
        f"openai/{args.model}", api_base=args.api_base, api_key="EMPTY",
        temperature=0, max_tokens=args.max_tokens,
    )
    runtime = ModelConfig(main=provider).agentic(make_webshop_runtime(logs_dir=args.logs_dir))
    start, stop = args.start, args.start + args.num_tasks
    with output.open("a", encoding="utf-8") as stream:
        for goal_index in range(start, stop):
            if goal_index in completed:
                continue
            session = WebShopSession(str(goal_index), max_episode_steps=args.max_steps)
            record = {"goal_index": goal_index, "task_id": f"webshop:{goal_index}"}
            try:
                task = WebShopTask(session_id=str(goal_index), max_steps=args.max_steps)
                task.bind_observation(session.reset())
                with bind_session(session):
                    result = await runtime.run(task)
                record.update(
                    instruction=task.instruction,
                    reward=session.score,
                    passed=session.score >= 1.0,
                    env_steps=session.n_steps,
                    exit_reason=result.exit_reason,
                )
            except Exception as exc:  # preserve progress and continue the sweep
                record.update(error=f"{type(exc).__name__}: {exc}", reward=0.0, passed=False)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5-4b")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--num-tasks", type=int, default=6910)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--output", default="runs/webshop_qwen35_4b_baseline.jsonl")
    parser.add_argument("--logs-dir", default="runs")
    asyncio.run(main(parser.parse_args()))
