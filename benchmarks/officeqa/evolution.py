"""Bridge OfficeQA into LayerEvo's versioned skill/runtime evaluation interface."""

import asyncio
import time
from pathlib import Path

from layerevo.evolution.ledger import BudgetItem
from layerevo.evolution.trace import episode_trace_from_result

from benchmarks.officeqa.run import run_question


class OfficeQABatchEvaluator:
    name = "officeqa:full"

    def __init__(self, host, *, output_dir: Path = Path("runs/officeqa/evolution"),
                 max_concurrency: int = 1, max_steps: int = 60, token_budget: int = 120_000,
                 max_cost_usd: float = 5.0):
        self.host = host
        self.output_dir = Path(output_dir)
        self.max_concurrency = max(1, max_concurrency)
        self.max_steps = max_steps
        self.token_budget = token_budget
        self.max_cost_usd = max_cost_usd

    def cost_upper_bound(self, tasks) -> BudgetItem:
        return BudgetItem(usd=len(tasks) * self.max_cost_usd, wall_seconds=len(tasks) * 900)

    async def evaluate(self, bundle, tasks, *, split: str = "evolve", seeds: list[int] | None = None):
        if split not in ("train", "evolve", "test"):
            raise ValueError("OfficeQA has no separate validation/gate split; use train/evolve or test")
        expected = "test" if split == "test" else "train"
        if any(task.split != expected for task in tasks):
            raise ValueError("Task partition does not match the requested evaluation split")
        if seeds is not None and len(seeds) != len(tasks):
            raise ValueError("seeds must have one entry per task")
        if len({task.uid for task in tasks}) != len(tasks):
            raise ValueError("Duplicate OfficeQA tasks")
        config, model = self.host.materialize(bundle)
        semaphore = asyncio.Semaphore(self.max_concurrency)
        # Keep repeated candidate evaluations as distinct artifacts.
        output = self.output_dir / bundle.version / expected / str(time.time_ns())

        async def run_one(index, question):
            async with semaphore:
                started = time.monotonic()
                record, result = await run_question(question, model, config, output, max_steps=self.max_steps,
                                                     token_budget=self.token_budget, max_cost_usd=self.max_cost_usd)
                trace = episode_trace_from_result(
                    result, trace_id=result.run_id, task_id=question.uid, task_source=self.name,
                    split="test" if expected == "test" else "evolve", parent_version=bundle.version,
                    model_versions=dict(bundle.model_binding), seed=seeds[index] if seeds else None,
                    trajectory_ref=record["trace_dir"],
                )
                trace.cost = trace.cost + BudgetItem(wall_seconds=time.monotonic() - started)
                trace.extras = {"prediction": record["prediction"], "partition": expected}
                return trace

        return list(await asyncio.gather(*(run_one(index, question) for index, question in enumerate(tasks))))
