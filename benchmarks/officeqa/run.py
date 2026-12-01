"""OfficeQA batch runner, preflight and model-free dry run.

    python -m benchmarks.officeqa.run --preflight
    python -m benchmarks.officeqa.run --dry-run --split test
    python -m benchmarks.officeqa.run --split train --model MODEL --output runs/officeqa/train
    python -m benchmarks.officeqa.run --split test --model-config MODEL.yaml --output runs/officeqa/test
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import shutil
import time
from collections import Counter
from pathlib import Path

from layerevo import RuntimeConfig
from layerevo.core.config_schema import TracerConfig

from benchmarks.officeqa.evaluator import evaluate_answer, extract_answer
from benchmarks.officeqa.prepare_corpus import DEFAULT_DOCS, check_corpus
from benchmarks.officeqa.prepare_data import DEFAULT_OUTDIR
from benchmarks.officeqa.runtime import make_officeqa_runtime
from benchmarks.officeqa.task import OfficeQAQuestion, load_officeqa_questions


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def corpus_fingerprint(config: RuntimeConfig) -> str:
    digest = hashlib.sha256()
    roots = [Path(proc["docs_dir"]) for proc in config.processors
             if proc.get("_target_") == "benchmarks.officeqa.tools.CorpusContext"]
    if not roots:
        raise ValueError("OfficeQA runtime must configure CorpusContext")
    for root in roots:
        for path in sorted(root.glob("treasury_bulletin_*.txt")):
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Corpus contains a document symlink outside its root")
            digest.update(path.name.encode())
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def preflight(data_dir: Path = DEFAULT_OUTDIR, docs_dir: Path = DEFAULT_DOCS) -> dict:
    from recipe.officeqa import vendor

    questions = {split: load_officeqa_questions(split, data_dir) for split in ("train", "test")}
    corpus = check_corpus(docs_dir, data_dir)
    vendor_dir = Path(vendor.__file__).parent
    provenance = json.loads((vendor_dir / "provenance.json").read_text())
    scorer_ok = hashlib.sha256((vendor_dir / "reward.py").read_bytes()).hexdigest() == provenance["sha256"]
    from benchmarks.officeqa.tools import ripgrep_binary
    import subprocess
    try:
        rg_path = ripgrep_binary()
        probe = subprocess.run([rg_path, '--version'], capture_output=True, text=True, timeout=10, check=True)
        rg_ready = probe.stdout.startswith('ripgrep ')
    except (OSError, subprocess.SubprocessError):
        rg_path, rg_ready = None, False
    result = {
        "ready": corpus["ready"] and rg_ready and scorer_ok,
        "counts": {split: len(rows) for split, rows in questions.items()},
        "overlap": len({q.uid for q in questions["train"]} & {q.uid for q in questions["test"]}),
        "corpus": corpus,
        "ripgrep": rg_ready,
        "ripgrep_path": rg_path,
        "official_scorer_verified": scorer_ok,
        "model_required": False,
    }
    return result


async def run_question(question: OfficeQAQuestion, model_config, config: RuntimeConfig, output: Path,
                       *, max_steps: int = 60, token_budget: int = 120_000, max_cost_usd: float = 5.0,
                       episode_timeout: float = 900):
    task_dir = Path(output) / "tasks" / question.uid
    task_dir.mkdir(parents=True, exist_ok=True)
    config = config.copy(tracer=TracerConfig(base_dir=str((task_dir / "traces").resolve()), silent=True))
    # Pass only the question and generic constraints into the agent runtime.
    started = time.monotonic()
    runtime = model_config.agentic(config)
    try:
        result = await asyncio.wait_for(runtime.run(question.agent_task(
            max_steps=max_steps, token_budget=token_budget, max_cost_usd=max_cost_usd)), timeout=episode_timeout)
    finally:
        await runtime.cleanup()
    verdict = evaluate_answer(result.final_output, question.answer, question.tolerance)
    if result.exit_reason == "error":
        verdict = dataclasses.replace(verdict, passed=False, score=0.0, reward=0.0, reason="runtime error")
    result.task_end = dataclasses.replace(result.task_end, eval_result=verdict)
    result.trajectory.backfill_rewards(verdict)
    record = {
        "uid": question.uid, "split": question.split, "difficulty": question.difficulty,
        "prediction": extract_answer(result.final_output), "final_output": result.final_output,
        "passed": verdict.passed, "score": verdict.score, "exit_reason": result.exit_reason,
        "error": result.error, "steps": result.total_steps, "tokens": result.total_tokens,
        "cost_usd": result.total_cost_usd, "elapsed_seconds": time.monotonic() - started,
        "run_id": result.run_id, "trace_dir": str((task_dir / "traces").resolve()),
    }
    if question.split == "train":
        # No held-out trajectories are exported as training records.
        write_json(task_dir / "training_records.json", result.trajectory.to_training_records())
    write_json(task_dir / "result.json", record)
    return record, result


def summarize(records: list[dict], total: int) -> dict:
    passed = sum(bool(row["passed"]) for row in records)
    return {
        "selected": total, "completed": len(records), "pending": total - len(records),
        "complete": len(records) == total,
        "passed": passed, "accuracy": passed / len(records) if records else None,
        "errors": sum(row["exit_reason"] == "error" for row in records),
        "exit_reasons": dict(Counter(row["exit_reason"] for row in records)),
        "cost_usd": sum(row.get("cost_usd", 0) for row in records),
        "tokens": sum(row.get("tokens", 0) for row in records),
        "by_difficulty": {
            name: {"total": len(group), "passed": sum(bool(row["passed"]) for row in group),
                   "accuracy": sum(bool(row["passed"]) for row in group) / len(group)}
            for name in sorted({row["difficulty"] for row in records})
            if (group := [row for row in records if row["difficulty"] == name])
        },
    }


async def run_batch(questions: list[OfficeQAQuestion], model_config, config: RuntimeConfig, output: Path,
                    *, resume: bool = False, concurrency: int = 1, max_steps: int = 60,
                    token_budget: int = 120_000, max_cost_usd: float = 5.0, model_identity: str = "") -> dict:
    if not questions or concurrency < 1:
        raise ValueError("Select at least one question and concurrency >= 1")
    if len({q.uid for q in questions}) != len(questions) or len({q.split for q in questions}) != 1:
        raise ValueError("A batch must contain unique questions from one split")
    output = Path(output)
    # Bind checkpoints to task labels, skill content, tools, model and budgets.
    # Only digests of labels are saved; no reference answers are put into run artifacts.
    from recipe.officeqa import vendor

    descriptor = {
        "uids": [q.uid for q in questions], "split": questions[0].split,
        "data_sha256": hashlib.sha256(json.dumps([dataclasses.asdict(q) for q in questions],
                                                sort_keys=True).encode()).hexdigest(),
        "runtime_sha256": hashlib.sha256(config.to_yaml().encode()).hexdigest(),
        "corpus_sha256": corpus_fingerprint(config),
        "scorer_sha256": hashlib.sha256(Path(vendor.__file__).with_name("reward.py").read_bytes()).hexdigest(),
        "model_identity": model_identity,
        "max_steps": max_steps, "token_budget": token_budget, "max_cost_usd": max_cost_usd,
    }
    manifest_path = output / "run_config.json"
    if manifest_path.exists():
        if not resume:
            raise ValueError(f"Run already exists at {output}; use --resume or a new --output")
        if json.loads(manifest_path.read_text()) != descriptor:
            raise ValueError("Cannot resume: tasks, model, runtime, skills or budgets changed; use a new output directory")
    else:
        if (output / "tasks").exists():
            raise ValueError("Existing task artifacts have no run manifest; use a new output directory")
        write_json(manifest_path, descriptor)
    records = {}
    for question in questions:
        path = output / "tasks" / question.uid / "result.json"
        if path.exists():
            row = json.loads(path.read_text())
            if row["uid"] != question.uid or row["split"] != question.split:
                raise ValueError(f"Checkpoint identity mismatch: {path}")
            records[question.uid] = row
    lock = asyncio.Lock()
    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(question):
        if question.uid in records:
            return
        async with semaphore:
            try:
                row, _ = await run_question(question, model_config, config, output, max_steps=max_steps,
                                             token_budget=token_budget, max_cost_usd=max_cost_usd)
            except Exception as exc:
                row = {"uid": question.uid, "split": question.split, "difficulty": question.difficulty,
                       "passed": False, "score": 0.0, "exit_reason": "error",
                       "error": f"{type(exc).__name__}: {exc}", "prediction": "", "cost_usd": 0, "tokens": 0}
                write_json(output / "tasks" / question.uid / "result.json", row)
            async with lock:
                records[question.uid] = row
                write_json(output / "summary.json", summarize(list(records.values()), len(questions)))
                print(f"{question.uid}: {'PASS' if row['passed'] else 'FAIL'} ({row['exit_reason']})", flush=True)

    await asyncio.gather(*(run_one(q) for q in questions))
    ordered = [records[q.uid] for q in questions]
    summary = {"split": questions[0].split, **summarize(ordered, len(questions))}
    write_json(output / "results.json", ordered)
    write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--output", type=Path, help="Defaults to runs/officeqa/<split>")
    parser.add_argument("--skills-dir", type=Path)
    parser.add_argument("--no-web", action="store_true", help="Use only local corpus and calculation")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--token-budget", type=int, default=120_000)
    parser.add_argument("--max-cost-usd", type=float, default=5.0)
    parser.add_argument("--resume", action="store_true")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model", help="LiteLLM model identifier; credentials come from environment")
    model.add_argument("--model-config", type=Path, help="Existing LayerEvo ModelConfig YAML")
    parser.add_argument("--api-base", help="OpenAI-compatible endpoint for --model")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("runs/officeqa") / args.split
    if args.offset < 0 or args.limit is not None and args.limit < 1:
        parser.error("offset must be >= 0 and limit must be >= 1")
    if args.concurrency < 1 or args.max_steps < 1 or args.token_budget < 1 or args.max_cost_usd <= 0:
        parser.error("Concurrency and budgets must be positive")
    status = preflight(args.data_dir, args.docs_dir)
    if args.preflight:
        print(json.dumps(status, indent=2))
        if not status["ready"]:
            raise SystemExit(1)
        return
    if not status["ready"]:
        parser.error("OfficeQA preflight failed; run --preflight and python -m benchmarks.officeqa.prepare_corpus")
    questions = load_officeqa_questions(args.split, args.data_dir)[args.offset:]
    if args.limit is not None:
        questions = questions[:args.limit]
    if not questions:
        parser.error("Selected question range is empty")
    config = make_officeqa_runtime(args.docs_dir, logs_dir=args.output / "traces", skills_dir=args.skills_dir,
                                   max_cost_usd=args.max_cost_usd, web_tools=not args.no_web)
    if args.dry_run:
        restored = RuntimeConfig.from_yaml(config.to_yaml())
        from layerevo.core.runtime import _instantiate_runtime

        tools = _instantiate_runtime(restored).tool_registry.list_names()
        print(json.dumps({"ready": True, "split": args.split, "selected": len(questions),
                          "uids": [q.uid for q in questions], "tools": tools,
                          "sample_task": dataclasses.asdict(questions[0].agent_task()),
                          "model_called": False}, ensure_ascii=False, indent=2))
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
    summary = asyncio.run(run_batch(
        questions, model_config, config, args.output, resume=args.resume, concurrency=args.concurrency,
        max_steps=args.max_steps, token_budget=args.token_budget, max_cost_usd=args.max_cost_usd,
        model_identity=identity))
    print(json.dumps(summary, indent=2))
    if summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
