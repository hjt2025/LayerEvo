# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Task evaluators — the measurement seam of LayerEvo.

A TaskEvaluator runs a bundle (or the live runtime it materializes into)
against a batch of benchmark tasks and returns EpisodeTraces with scores
and itemized costs.  Benchmark adapters (τ², ALFWorld, WebShop, GAIA, …)
implement this protocol; the profiler, prober, and driver never talk to a
benchmark directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .trace import EpisodeTrace

if TYPE_CHECKING:
    from layerevo.core.runtime import BaseTask

    from .bundle import AgentBundle


@runtime_checkable
class TaskEvaluator(Protocol):
    """Execute tasks under a bundle and produce evidence."""

    name: str

    async def evaluate(
        self,
        bundle: "AgentBundle",
        tasks: "list[BaseTask]",
        *,
        split: str = "evolve",
        seeds: "list[int] | None" = None,
    ) -> list[EpisodeTrace]:
        """Run ``tasks`` under ``bundle``; one EpisodeTrace per task.

        ``seeds`` (same length as tasks, or None) pins environment/task
        initial states so paired comparisons between bundles are fair (§4.3).
        """
        ...


@dataclass(slots=True)
class TaskGroup:
    """A stratum of the task pool for stratified sampling (§4.2)."""

    group_id: str
    tasks: "list" = field(default_factory=list)  # BaseTask instances
    #: Sampling weight when the pool mix differs from the target distribution.
    weight: float = 1.0
    meta: dict = field(default_factory=dict)


def make_task_groups(tasks: list, key_fn, weights: dict[str, float] | None = None) -> list[TaskGroup]:
    """Partition a task pool into groups by ``key_fn(task) -> group_id``."""
    weights = weights or {}
    buckets: dict[str, list] = {}
    for t in tasks:
        buckets.setdefault(key_fn(t), []).append(t)
    return [
        TaskGroup(group_id=g, tasks=ts, weight=weights.get(g, 1.0))
        for g, ts in sorted(buckets.items())
    ]


# ── registry ─────────────────────────────────────────────────────────────────

_EVALUATOR_REGISTRY: dict[str, type] = {}


def register_evaluator(name: str):
    """Class decorator: register a TaskEvaluator implementation."""

    def _wrap(cls):
        cls.name = name
        _EVALUATOR_REGISTRY[name] = cls
        return cls

    return _wrap


def get_evaluator(name: str) -> type:
    if name not in _EVALUATOR_REGISTRY:
        raise KeyError(
            f"unknown evaluator '{name}'; registered: {sorted(_EVALUATOR_REGISTRY)}"
        )
    return _EVALUATOR_REGISTRY[name]


def registered_evaluators() -> list[str]:
    return sorted(_EVALUATOR_REGISTRY)
