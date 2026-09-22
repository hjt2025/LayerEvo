"""TaskEvaluator adapter for running pinned AIME tasks through evolution."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace

from layerevo.evolution.ledger import BudgetItem
from layerevo.evolution.trace import EpisodeTrace, episode_trace_from_result

from .evaluator import AIMEEvaluator
from .task import AIMETask


class AIMEBatchEvaluator:
    name = "aime:2026"

    def __init__(self, host, *, timeout_seconds: float = 120, max_cost_usd: float = 0.08,
                 reservation_usd: float | None = None, strict_errors: bool = True,
                 max_concurrency: int = 1):
        self.host = host
        self.timeout_seconds = timeout_seconds
        self.max_cost_usd = max_cost_usd
        self.reservation_usd = reservation_usd or max_cost_usd
        self.strict_errors = strict_errors
        self.max_concurrency = max(1, max_concurrency)
        self.scorer = AIMEEvaluator()

    def cost_upper_bound(self, tasks: list[AIMETask]) -> BudgetItem:
        return BudgetItem(usd=len(tasks) * self.reservation_usd,
                          wall_seconds=len(tasks) * self.timeout_seconds)

    async def evaluate(
        self,
        bundle,
        tasks: list[AIMETask],
        *,
        split: str = "evolve",
        seeds: list[int] | None = None,
    ) -> list[EpisodeTrace]:
        config, model = self.host.materialize(bundle)
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def run_one(index: int, task: AIMETask) -> EpisodeTrace:
            async with semaphore:
                runtime = model.agentic(config)
                started = time.monotonic()
                run_task = replace(task, max_cost_usd=self.max_cost_usd)
                if seeds is not None:
                    run_task.metadata = {**run_task.metadata, "seed": seeds[index]}
                try:
                    result = await asyncio.wait_for(runtime.run(run_task), timeout=self.timeout_seconds)
                except Exception as exc:
                    if self.strict_errors:
                        raise
                    return EpisodeTrace(
                        trace_id=f"{bundle.version[:8]}-{split}-{task.task_id}-{index}",
                        task_id=task.task_id,
                        task_source="aime:2026",
                        split=split,
                        parent_version=bundle.version,
                        exit_reason="error",
                        error=type(exc).__name__,
                        seed=seeds[index] if seeds is not None else None,
                        cost=BudgetItem(usd=self.max_cost_usd,
                                        wall_seconds=time.monotonic() - started),
                    )
                finally:
                    await runtime.cleanup()
                if self.strict_errors and result.exit_reason == "error":
                    raise RuntimeError(f"AIME model run failed for {task.task_id}")
                prediction = self.scorer.extract_answer([result.final_output])
                grade = self.scorer.evaluate_answer(prediction, task.answer)
                trace = episode_trace_from_result(
                    result,
                    trace_id=f"{bundle.version[:8]}-{split}-{task.task_id}-{index}",
                    task_id=task.task_id,
                    task_source="aime:2026",
                    split=split,
                    parent_version=bundle.version,
                    model_versions=dict(bundle.model_binding),
                    seed=seeds[index] if seeds is not None else None,
                )
                trace.score = grade.score
                trace.passed = grade.passed
                trace.cost = trace.cost + BudgetItem(wall_seconds=time.monotonic() - started)
                trace.extras["prediction"] = prediction
                return trace

        return list(await asyncio.gather(*(run_one(i, task) for i, task in enumerate(tasks))))
