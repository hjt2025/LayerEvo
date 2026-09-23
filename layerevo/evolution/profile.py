# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Cold-start profiling from a small representative batch (paper §4.2).

A newly connected agent has no usable planning data.  The profiler runs a
small stratified sample of the evolution pool on the *unmodified* agent,
repeats part of the batch to separate stable failures from sampling noise,
and produces an InitialProfile: per-group quality intervals, failure
evidence, execution cost, and coverage gaps — the initial belief B₀(ω)
of Eq. (3) in its lightweight (grouped statistics) form.

All actual costs are charged to the ledger (Algorithm 1, lines 2–3); the
cold-start sample never touches the final test split.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .evaluator import TaskEvaluator, TaskGroup
from .ledger import BudgetItem
from .trace import EpisodeTrace, SPLIT_EVOLVE

if TYPE_CHECKING:
    from .bundle import AgentBundle
    from .ledger import BudgetLedger


@dataclass(slots=True)
class GroupProfile:
    """Group-level statistics: quality interval + failure evidence (§4.2)."""

    group_id: str
    n_tasks: int = 0
    n_runs: int = 0
    mean_score: float = 0.0
    variance: float = 0.0
    ci_half_width: float = 0.0        # normal-approx 95% half-width
    stable_failures: tuple[str, ...] = ()   # task ids failing every repeat
    flaky: tuple[str, ...] = ()             # mixed outcomes across repeats
    mean_steps: float = 0.0
    mean_cost: BudgetItem = field(default_factory=BudgetItem)
    failure_tags: tuple[str, ...] = ()

    @property
    def quality_interval(self) -> tuple[float, float]:
        return (
            max(0.0, self.mean_score - self.ci_half_width),
            min(1.0, self.mean_score + self.ci_half_width),
        )

    @property
    def relative_uncertainty(self) -> float:
        """CI half-width normalized by mean — drives probe prioritization."""
        if self.n_runs == 0 or self.mean_score <= 0:
            return 1.0
        return min(1.0, self.ci_half_width / self.mean_score)


@dataclass(slots=True)
class InitialProfile:
    """The belief B₀ produced by cold start (Eq. 3, lightweight form)."""

    root_version: str
    groups: dict[str, GroupProfile] = field(default_factory=dict)
    overall_mean: float = 0.0
    coverage_gaps: tuple[str, ...] = ()   # group ids / task types never sampled
    traces: tuple[EpisodeTrace, ...] = ()
    cold_start_cost: BudgetItem = field(default_factory=BudgetItem)

    def group(self, group_id: str) -> GroupProfile | None:
        return self.groups.get(group_id)

    def worst_groups(self, k: int = 3) -> list[GroupProfile]:
        ranked = sorted(self.groups.values(), key=lambda g: (g.mean_score, -g.relative_uncertainty))
        return ranked[:k]

    def summary(self) -> str:
        lines = [f"cold-start profile of {self.root_version}:"]
        for g in sorted(self.groups.values(), key=lambda g: g.mean_score):
            lo, hi = g.quality_interval
            lines.append(
                f"  {g.group_id:<24} mean={g.mean_score:.3f} ci=[{lo:.3f},{hi:.3f}] "
                f"stable_fail={len(g.stable_failures)} flaky={len(g.flaky)}"
            )
        if self.coverage_gaps:
            lines.append(f"  coverage gaps: {', '.join(self.coverage_gaps)}")
        return "\n".join(lines)


def _mean_var_ci(values: list[float]) -> tuple[float, float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    se = math.sqrt(var / n)
    # normal-approx 95% (1.96); small samples keep conservative width via se.
    return mean, var, 1.96 * se


class InitialProfileBuilder:
    """Run the cold-start batch and fold results into an InitialProfile.

    Args:
        evaluator: benchmark adapter used for all cold-start runs.
        repeats: how many times to re-run each sampled task.  Repeats
            distinguish stable failures from sampling fluctuation (§4.2);
            repeat cost is charged like any other run.
        max_tasks_per_group: cap on the per-group sample size.
        seed: base seed; task i in repeat r gets ``seed + 1000*i + r``.
    """

    def __init__(
        self,
        evaluator: TaskEvaluator,
        *,
        repeats: int = 2,
        max_tasks_per_group: int = 8,
        seed: int = 42,
    ):
        self.evaluator = evaluator
        self.repeats = max(1, int(repeats))
        self.max_tasks_per_group = max(1, int(max_tasks_per_group))
        self.seed = seed

    def sample_groups(self, groups: list[TaskGroup]) -> list[TaskGroup]:
        """Stratified subsample honoring per-group caps."""
        sampled = []
        for g in groups:
            tasks = g.tasks[: self.max_tasks_per_group]
            sampled.append(
                TaskGroup(group_id=g.group_id, tasks=list(tasks), weight=g.weight, meta=dict(g.meta))
            )
        return sampled

    async def build(
        self,
        bundle: "AgentBundle",
        groups: list[TaskGroup],
        ledger: "BudgetLedger | None" = None,
    ) -> InitialProfile:
        """Execute the cold-start batch on the unmodified agent."""
        sampled = self.sample_groups(groups)
        out_groups: dict[str, GroupProfile] = {}
        all_traces: list[EpisodeTrace] = []
        total_cost = BudgetItem()

        for g in sampled:
            if not g.tasks:
                out_groups[g.group_id] = GroupProfile(group_id=g.group_id)
                continue
            per_task_runs: dict[str, list[EpisodeTrace]] = {}
            group_cost = BudgetItem()
            for rep in range(self.repeats):
                bound = getattr(self.evaluator, "cost_upper_bound", None)
                if ledger is not None and callable(bound):
                    ledger.require_capacity(bound(g.tasks))
                seeds = [self.seed + 1000 * i + rep for i in range(len(g.tasks))]
                traces = await self.evaluator.evaluate(
                    bundle, list(g.tasks), split=SPLIT_EVOLVE, seeds=seeds
                )
                batch_cost = BudgetItem()
                for t, tr in zip(g.tasks, traces):
                    per_task_runs.setdefault(t.metadata.get("task_id", tr.task_id), []).append(tr)
                    batch_cost = batch_cost + tr.cost
                group_cost = group_cost + batch_cost
                total_cost = total_cost + batch_cost
                all_traces.extend(traces)
                if ledger is not None and not batch_cost.is_zero:
                    ledger.record_actual(f"cold_start/{g.group_id}/rep{rep}", batch_cost)

            scores = [tr.score for runs in per_task_runs.values() for tr in runs]
            mean, var, ci = _mean_var_ci(scores)
            stable, flaky = [], []
            for tid, runs in per_task_runs.items():
                outcomes = {r.passed for r in runs}
                if outcomes == {False}:
                    stable.append(tid)
                elif len(outcomes) > 1:
                    flaky.append(tid)
            steps = [tr.steps for runs in per_task_runs.values() for tr in runs]
            n_runs = len(scores)
            out_groups[g.group_id] = GroupProfile(
                group_id=g.group_id,
                n_tasks=len(per_task_runs),
                n_runs=n_runs,
                mean_score=mean,
                variance=var,
                ci_half_width=ci,
                stable_failures=tuple(sorted(stable)),
                flaky=tuple(sorted(flaky)),
                mean_steps=(sum(steps) / n_runs) if n_runs else 0.0,
                mean_cost=_mean_cost(group_cost, n_runs),
                failure_tags=_collect_failure_tags(per_task_runs),
            )

        weight_sum = 0.0
        score_sum = 0.0
        for g in sampled:
            gp = out_groups.get(g.group_id)
            if gp is not None and gp.n_runs:
                score_sum += gp.mean_score * g.weight
                weight_sum += g.weight
        overall = score_sum / weight_sum if weight_sum else 0.0

        gaps = tuple(g.group_id for g in sampled if not g.tasks)
        return InitialProfile(
            root_version=bundle.version,
            groups=out_groups,
            overall_mean=overall,
            coverage_gaps=gaps,
            traces=tuple(all_traces),
            cold_start_cost=total_cost,
        )


def _mean_cost(total: BudgetItem, n: int) -> BudgetItem:
    if n <= 0:
        return BudgetItem()
    return BudgetItem(
        input_tokens=total.input_tokens // n,
        output_tokens=total.output_tokens // n,
        gpu_seconds=total.gpu_seconds / n,
        tool_calls=total.tool_calls // n,
        env_steps=total.env_steps // n,
        usd=total.usd / n,
        wall_seconds=total.wall_seconds / n,
    )


def _collect_failure_tags(per_task_runs: dict[str, list[EpisodeTrace]]) -> tuple[str, ...]:
    tags: set[str] = set()
    for runs in per_task_runs.values():
        for tr in runs:
            if not tr.passed:
                tags.update(tr.failure_tags)
    return tuple(sorted(tags))
