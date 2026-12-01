"""Run the pinned ALFWorld 39/134 benchmark with LayerEvo.

    python -m benchmarks.alfworld.run --preflight
    python -m benchmarks.alfworld.run --preflight --check-all
    python -m benchmarks.alfworld.run --dry-run --split test
    python -m benchmarks.alfworld.run --split train --model-config MODEL.yaml
    python -m benchmarks.alfworld.run --split test --model MODEL --resume
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import importlib.metadata
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from layerevo.core.config_schema import TracerConfig
from layerevo.core.events import EvalResult
from layerevo.core.runtime import RuntimeConfig

from .env import AlfWorldSession
from .prepare_data import DEFAULT_DATA, check_data
from .runtime import make_alfworld_runtime
from .task import load_benchmark_tasks
from .tools import bind_session


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def environment_versions() -> dict:
    versions = {}
    for name in ("alfworld", "textworld", "fast-downward-textworld"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def check_game(task) -> dict:
    session = AlfWorldSession(task.game_file)
    try:
        observation = session.reset()
        if not observation or not session.admissible_commands:
            raise RuntimeError("Environment reset did not provide observations and legal actions")
        after, _, _ = session.step("look")
        if not after:
            raise RuntimeError("Environment action returned an empty observation")
        return {"task_id": task.task_id, "split": task.split, "task_type": task.task_type, "ready": True}
    except Exception as exc:
        return {"task_id": task.task_id, "split": task.split, "task_type": task.task_type,
                "ready": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        session.close()


def preflight(data_dir: Path = DEFAULT_DATA, *, check_all: bool = False) -> dict:
    data = check_data(data_dir)
    versions = environment_versions()
    checks = []
    if data["ready"] and all(versions.values()):
        tasks = load_benchmark_tasks("train", data_dir) + load_benchmark_tasks("test", data_dir)
        if not check_all:
            seen = set()
            selected = []
            for task in tasks:
                key = (task.split, task.task_type)
                if key not in seen:
                    seen.add(key)
                    selected.append(task)
            tasks = selected
        with ThreadPoolExecutor(max_workers=4) as pool:
            checks = list(pool.map(check_game, tasks))
    return {"ready": data["ready"] and all(versions.values()) and bool(checks)
                     and all(row["ready"] for row in checks),
            "data": data, "versions": versions, "checked_games": len(checks),
            "environment_errors": [row for row in checks if not row["ready"]],
            "external_model_calls": 0}


def task_directory(output: Path, task) -> Path:
    return Path(output) / "tasks" / task.task_id.replace(":", "_")


async def run_episode(task, model_config, config: RuntimeConfig, output: Path, *,
                      max_env_steps: int = 50, max_steps: int = 60, token_budget: int = 120_000,
                      max_cost_usd: float = 5.0, session_factory=AlfWorldSession, episode_timeout: float = 900):
    directory = task_directory(output, task)
    directory.mkdir(parents=True, exist_ok=True)
    config = config.copy(tracer=TracerConfig(base_dir=str((directory / "traces").resolve()), silent=True))
    session = session_factory(task.game_file, max_episode_steps=max_env_steps)
    runtime = None
    started = time.monotonic()
    try:
        initial = await asyncio.to_thread(session.reset)
        from .tools import format_observation
        initial = format_observation(initial, session)
        run_task = dataclasses.replace(task, description=initial, max_steps=max_steps, token_budget=token_budget,
                                       max_cost_usd=max_cost_usd, metadata=dict(task.metadata))
        runtime = model_config.agentic(config)
        with bind_session(session):
            result = await asyncio.wait_for(runtime.run(run_task), timeout=episode_timeout)
        outcome = session.outcome()
        won = bool(outcome["won"]) and result.exit_reason != "error"
        verdict = EvalResult(passed=won, score=float(won), reward=float(won),
                             reason="environment goal satisfied" if won else "environment goal not satisfied")
        result.task_end = dataclasses.replace(result.task_end, eval_result=verdict)
        result.trajectory.backfill_rewards(verdict)
        record = {
            "task_id": task.task_id, "split": task.split, "task_type": task.task_type,
            "passed": won, "score": float(won), "env_steps": outcome["n_steps"],
            "exit_reason": result.exit_reason, "error": result.error, "final_output": result.final_output,
            "steps": result.total_steps, "tokens": result.total_tokens, "cost_usd": result.total_cost_usd,
            "elapsed_seconds": time.monotonic() - started, "run_id": result.run_id,
            "trace_dir": str((directory / "traces").resolve()),
        }
        write_json(directory / "outcome.json", outcome)
        if task.split == "train":
            write_json(directory / "training_records.json", result.trajectory.to_training_records())
        write_json(directory / "result.json", record)
        return record, result
    finally:
        try:
            if runtime is not None:
                await runtime.cleanup()
        finally:
            session.close()


def summarize(records: list[dict], total: int) -> dict:
    wins = sum(bool(row["passed"]) for row in records)
    by_type = {}
    for task_type in sorted({row["task_type"] for row in records}):
        group = [row for row in records if row["task_type"] == task_type]
        n_won = sum(bool(row["passed"]) for row in group)
        by_type[task_type] = {"total": len(group), "won": n_won, "success_rate": n_won / len(group)}
    return {"selected": total, "completed": len(records), "pending": total - len(records),
            "complete": len(records) == total, "won": wins,
            "success_rate": wins / len(records) if records else None,
            "errors": sum(row["exit_reason"] == "error" for row in records),
            "exit_reasons": dict(Counter(row["exit_reason"] for row in records)),
            "mean_env_steps": sum(row.get("env_steps", 0) for row in records) / len(records) if records else None,
            "tokens": sum(row.get("tokens", 0) for row in records),
            "cost_usd": sum(row.get("cost_usd", 0) for row in records), "by_task_type": by_type}


async def run_batch(tasks, model_config, config: RuntimeConfig, output: Path, *, resume: bool = False,
                    concurrency: int = 1, max_env_steps: int = 50, max_steps: int = 60,
                    token_budget: int = 120_000, max_cost_usd: float = 5.0, model_identity: str = "",
                    session_factory=AlfWorldSession):
    if not tasks or concurrency < 1:
        raise ValueError("Select tasks and concurrency >= 1")
    if len({task.task_id for task in tasks}) != len(tasks) or len({task.split for task in tasks}) != 1:
        raise ValueError("Batch tasks must be unique and belong to one partition")
    if tasks[0].split not in ("train", "test"):
        raise ValueError("Batch uses the fixed train/test partition")
    output = Path(output)
    descriptor = {
        "task_ids": [task.task_id for task in tasks], "split": tasks[0].split,
        "game_sha256": {task.task_id: hashlib.sha256(Path(task.game_file).read_bytes()).hexdigest() for task in tasks},
        "runtime_sha256": hashlib.sha256(config.to_yaml().encode()).hexdigest(),
        "model_identity": model_identity, "versions": environment_versions(),
        "max_env_steps": max_env_steps, "max_steps": max_steps, "token_budget": token_budget,
        "max_cost_usd": max_cost_usd,
    }
    path = output / "run_config.json"
    if path.exists():
        if not resume:
            raise ValueError("Run already exists; use --resume or a new --output")
        if json.loads(path.read_text()) != descriptor:
            raise ValueError("Cannot resume: task data, runtime, skills, model or budgets changed")
    else:
        if (output / "tasks").exists():
            raise ValueError("Existing task artifacts have no run manifest; use a new --output")
        write_json(path, descriptor)
    records = {}
    for task in tasks:
        path = task_directory(output, task) / "result.json"
        if path.exists():
            row = json.loads(path.read_text())
            if row["task_id"] != task.task_id or row["split"] != task.split:
                raise ValueError("Checkpoint task/partition mismatch")
            records[task.task_id] = row
    semaphore = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async def run_one(task):
        if task.task_id in records:
            return
        async with semaphore:
            try:
                row, _ = await run_episode(task, model_config, config, output, max_env_steps=max_env_steps,
                                           max_steps=max_steps, token_budget=token_budget, max_cost_usd=max_cost_usd,
                                           session_factory=session_factory)
            except Exception as exc:
                row = {"task_id": task.task_id, "split": task.split, "task_type": task.task_type,
                       "passed": False, "score": 0.0, "exit_reason": "error", "env_steps": 0,
                       "error": f"{type(exc).__name__}: {exc}"}
                write_json(task_directory(output, task) / "result.json", row)
            async with lock:
                records[task.task_id] = row
                write_json(output / "summary.json", summarize(list(records.values()), len(tasks)))
                print(f"{task.task_id}: {'WON' if row['passed'] else 'FAILED'} ({row['exit_reason']})", flush=True)

    await asyncio.gather(*(run_one(task) for task in tasks))
    ordered = [records[task.task_id] for task in tasks]
    summary = {"split": tasks[0].split, **summarize(ordered, len(tasks))}
    write_json(output / "results.json", ordered)
    write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-all", action="store_true", help="Reset/step all 191 environments during preflight")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skills-dir", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-env-steps", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--token-budget", type=int, default=120_000)
    parser.add_argument("--max-cost-usd", type=float, default=5.0)
    parser.add_argument("--resume", action="store_true")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model")
    model.add_argument("--model-config", type=Path)
    parser.add_argument("--api-base")
    args = parser.parse_args()
    if args.offset < 0 or args.limit is not None and args.limit < 1:
        parser.error("offset >= 0 and limit >= 1 are required")
    if min(args.concurrency, args.max_env_steps, args.max_steps, args.token_budget, args.max_cost_usd) <= 0:
        parser.error("Concurrency and budgets must be positive")
    args.output = args.output or Path("runs/alfworld") / args.split
    status = preflight(args.data_dir, check_all=args.check_all)
    if args.preflight:
        print(json.dumps(status, indent=2))
        if not status["ready"]:
            raise SystemExit(1)
        return
    if not status["ready"]:
        parser.error("ALFWorld preflight failed; run --preflight or bash recipe/alfworld/install.sh")
    tasks = load_benchmark_tasks(args.split, args.data_dir)[args.offset:]
    if args.limit is not None:
        tasks = tasks[:args.limit]
    if not tasks:
        parser.error("Selected task range is empty")
    config = make_alfworld_runtime(str(args.output / "traces"), max_cost_usd=args.max_cost_usd,
                                   skills_dir=args.skills_dir)
    if args.dry_run:
        from layerevo.core.runtime import _instantiate_runtime

        restored = RuntimeConfig.from_yaml(config.to_yaml())
        print(json.dumps({"ready": True, "split": args.split, "selected": len(tasks),
                          "task_ids": [task.task_id for task in tasks],
                          "tools": _instantiate_runtime(restored).tool_registry.list_names(),
                          "external_model_calls": 0}, indent=2))
        return
    if not (args.model or args.model_config):
        parser.error("Supply --model MODEL or --model-config PATH; use --dry-run without a model")
    from layerevo.core.model_config import ModelConfig

    if args.model_config:
        model_config = ModelConfig.from_yaml_file(args.model_config)
        identity = "config-sha256:" + hashlib.sha256(args.model_config.read_bytes()).hexdigest()
    else:
        from layerevo.providers.litellm_provider import LiteLLMProvider

        model_config = ModelConfig(main=LiteLLMProvider(args.model, **({"api_base": args.api_base} if args.api_base else {})))
        identity = json.dumps({"model": args.model, "api_base": args.api_base}, sort_keys=True)
    summary = asyncio.run(run_batch(tasks, model_config, config, args.output, resume=args.resume,
                                    concurrency=args.concurrency, max_env_steps=args.max_env_steps,
                                    max_steps=args.max_steps, token_budget=args.token_budget,
                                    max_cost_usd=args.max_cost_usd, model_identity=identity))
    print(json.dumps(summary, indent=2))
    if summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
