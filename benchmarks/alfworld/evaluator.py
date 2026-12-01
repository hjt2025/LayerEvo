"""ALFWorld evaluators.

Two layers, mirroring the other benchmark adapters:

- :class:`AlfWorldEvaluator` — maps a finished episode to an
  :class:`EvalResult` (success rate metric, paper §7).
- :class:`AlfWorldEvolutionEvaluator` — implements the evolution
  :class:`~layerevo.evolution.evaluator.TaskEvaluator` protocol: runs a
  bundle over tasks through the host, binding a fresh isolated session per
  episode so paired comparisons between versions are fair (§4.3).
"""

from __future__ import annotations

import logging
import asyncio
import time
from pathlib import Path

from layerevo.core.events import EvalResult
from layerevo.evolution.evaluator import register_evaluator

logger = logging.getLogger(__name__)


class AlfWorldEvaluator:
    """Post-run scorer: reads the episode outcome from the bound session."""

    async def evaluate(self, task, state) -> EvalResult:  # noqa: ARG002
        from .tools import get_active_session

        session = get_active_session()
        if session is None:
            session = task.metadata.get("session")
        if session is None:
            return EvalResult(
                passed=False,
                score=0.0,
                reason="no active ALFWorld session; wrap the run in bind_session()",
                reward=0.0,
            )

        outcome = session.outcome()
        passed = bool(outcome["won"])
        return EvalResult(
            passed=passed,
            score=outcome["score"],
            reason=(
                f"{'success' if passed else 'failure'}: "
                f"steps={outcome['n_steps']} type={outcome['task_type']}"
            ),
            reward=outcome["score"],
        )


@register_evaluator("alfworld")
class AlfWorldEvolutionEvaluator:
    """TaskEvaluator over ALFWorld for the evolution driver.

    Each call runs every task under ``bundle`` through the host's run loop
    with a fresh single-game session, then overrides the trace score with
    the environment's success signal (the runtime's own EvalResult is not
    wired in — the environment is the ground truth).
    """

    def __init__(self, host, max_episode_steps: int = 50, *, output_dir: str | Path = "runs/alfworld/evolution",
                 max_concurrency: int = 1, max_cost_usd: float = 5.0):
        """
        Args:
            host: A :class:`~layerevo.evolution.host.HostProtocol` instance
                (e.g. ``LocalHost``) that executes bundles.
            max_episode_steps: Environment-step cap per episode.
        """
        self.host = host
        self.max_episode_steps = max_episode_steps
        self.output_dir = Path(output_dir)
        self.max_concurrency = max(1, max_concurrency)
        self.max_cost_usd = max_cost_usd

    def cost_upper_bound(self, tasks):
        from layerevo.evolution.ledger import BudgetItem

        return BudgetItem(usd=len(tasks) * self.max_cost_usd, wall_seconds=len(tasks) * 900)

    async def evaluate(self, bundle, tasks, *, split: str = "evolve", seeds=None):
        from layerevo.evolution.trace import EpisodeTrace, episode_trace_from_result
        from .run import run_episode

        if split not in ("train", "evolve", "test"):
            raise ValueError("ALFWorld has no separate validation/gate split")
        partition = "test" if split == "test" else "train"
        if any(task.split != partition for task in tasks):
            raise ValueError("ALFWorld task partition does not match the requested evaluation split")
        if seeds is not None and len(seeds) != len(tasks):
            raise ValueError("seeds must have one entry per task")
        if len({task.task_id for task in tasks}) != len(tasks):
            raise ValueError("Duplicate ALFWorld task IDs")
        config, model = self.host.materialize(bundle)
        semaphore = asyncio.Semaphore(self.max_concurrency)
        output = self.output_dir / bundle.version / partition / str(time.time_ns())

        async def run_one(index, task):
            async with semaphore:
                try:
                    record, result = await run_episode(task, model, config, output,
                                                       max_env_steps=self.max_episode_steps,
                                                       max_cost_usd=self.max_cost_usd)
                except Exception as exc:
                    return EpisodeTrace(trace_id=f"{bundle.version[:8]}-{index}-{time.time_ns()}",
                                        task_id=task.task_id, task_source="alfworld:39-18-134", split=split,
                                        parent_version=bundle.version, exit_reason="error",
                                        error=f"{type(exc).__name__}: {exc}")
                trace = episode_trace_from_result(
                    result, trace_id=result.run_id, task_id=task.task_id, task_source="alfworld:39-18-134",
                    split="test" if partition == "test" else "evolve", parent_version=bundle.version,
                    model_versions=dict(bundle.model_binding), seed=seeds[index] if seeds else None,
                    trajectory_ref=record["trace_dir"],
                )
                trace.extras.update(env_steps=record["env_steps"], task_type=task.task_type, partition=partition)
                return trace

        return list(await asyncio.gather(*(run_one(index, task) for index, task in enumerate(tasks))))
