# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Low-budget active probing with decision-value selection (paper §4.3–§4.4).

A probe verifies a critical hypothesis about a modification *before* the
search commits serious resources to it.  Probes are paired: candidate and
parent run the same tasks under the same environment seeds, and only the
difference (and its uncertainty) is recorded.

Fidelity comes in two kinds (§4.3):

- ``LIGHT`` reduces the number of evaluation tasks — affects measurement
  error only;
- ``REDUCED_TRAIN`` reduces training data or steps — changes the candidate
  itself, so its relation to the full-budget candidate must be modelled,
  never assumed.

Probe selection uses the lightweight VOI heuristic of §4.4: prefer probes
whose branch ranking might flip, whose score intervals overlap widely, and
whose test cost is low.  Exact VOI computation (Eq. 4) is available through
:func:`voi_net` when a lookahead estimator is supplied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .ledger import BudgetItem
from .trace import EpisodeTrace

if TYPE_CHECKING:
    from .bundle import AgentBundle
    from .evaluator import TaskEvaluator
    from .ledger import BudgetLedger
    from .patch import EvolutionPatch


class Fidelity(str, Enum):
    LIGHT = "light"            # fewer eval tasks — measurement error only
    REDUCED_TRAIN = "reduced_train"  # less training — changes the candidate
    FULL = "full"


@dataclass(slots=True)
class ProbeSpec:
    """One probe as executed: what, on which tasks, at what fidelity (§4.3)."""

    probe_id: str
    patch: "EvolutionPatch"
    parent_version: str
    task_ids: tuple[str, ...] = ()
    fidelity: Fidelity = Fidelity.LIGHT
    resource_cap_usd: float | None = None
    seed: int = 42


@dataclass(slots=True)
class ProbeResult:
    """Outcome of one probe (§6.2)."""

    probe_id: str
    parent_version: str
    candidate_version: str = ""
    fidelity: Fidelity = Fidelity.LIGHT
    sampling: str = "paired"           # paired | cross_fit
    delta_mean: float = 0.0            # mean(candidate − parent) on probe tasks
    delta_half_width: float = 0.0      # uncertainty of the delta
    n_tasks: int = 0
    cost: BudgetItem = field(default_factory=BudgetItem)
    traces: tuple[EpisodeTrace, ...] = ()
    notes: dict = field(default_factory=dict)

    @property
    def intervals_overlap_zero(self) -> bool:
        """True when the improvement is not yet distinguishable from noise."""
        return abs(self.delta_mean) <= self.delta_half_width

    @property
    def rank_could_flip(self) -> bool:
        return self.intervals_overlap_zero


@runtime_checkable
class LookaheadEstimator(Protocol):
    """W(X, b) — estimated best terminal utility achievable from state X
    with remaining budget b, without further dedicated probes (§4.4)."""

    def estimate(self, state: dict) -> float: ...


def voi_net(
    probe: ProbeSpec,
    *,
    estimator: LookaheadEstimator,
    state_after: dict,
    state_now: dict,
    cost_usd: float,
    n_samples: int = 8,
) -> float:
    """Net value of information, Eq. (4): E_y[W(X^{q,y}, b−c_q)] − W(X, b).

    The expectation over outcomes y is taken over ``n_samples`` posterior
    draws supplied by the caller via ``state_after["samples"]`` (a list of
    possible updated states).  With no sampler, the heuristic midpoint is
    used once. The estimator receives the remaining budget after the probe.
    """
    samples = state_after.get("samples") or [state_after]
    if "remaining_usd" not in state_now:
        raise ValueError("VOI requires remaining_usd in the search state")
    remaining = state_now["remaining_usd"] - cost_usd
    if remaining < 0:
        return float("-inf")
    w_now = estimator.estimate(state_now)
    total = 0.0
    for s in samples[:n_samples]:
        total += estimator.estimate({**s, "remaining_usd": remaining})
    expected = total / min(len(samples), n_samples)
    return expected - w_now


def probe_priority(
    *,
    delta_mean: float,
    delta_half_width: float,
    baseline_half_width: float,
    probe_cost_usd: float,
) -> float:
    """Lightweight probe-ranking heuristic (§4.4, ablatable).

    Ranks probes by: ranking could flip (overlapping intervals), wide
    baseline uncertainty, and low cost.  Higher is more valuable.
    """
    overlap = min(1.0, delta_half_width / max(1e-9, abs(delta_mean) + delta_half_width))
    uncertainty = min(1.0, baseline_half_width)
    cost_factor = 1.0 / (1.0 + probe_cost_usd)
    return overlap * (0.5 + 0.5 * uncertainty) * cost_factor


class ActiveProber:
    """Run paired candidate-vs-parent comparisons at controlled fidelity."""

    def __init__(self, evaluator: "TaskEvaluator", *, seed: int = 42):
        self.evaluator = evaluator
        self.seed = seed

    async def paired_runs(
        self,
        parent: "AgentBundle",
        candidate: "AgentBundle",
        tasks: list,
        *,
        fidelity: Fidelity = Fidelity.LIGHT,
        ledger: "BudgetLedger | None" = None,
        probe_id: str = "",
        split: str = "select",
    ) -> ProbeResult:
        """Run both bundles on the same tasks with pinned seeds (§4.3).

        Reusable parent runs may be passed via ``parent._cached_traces``-style
        metadata by callers; actual re-runs are charged as usual.
        """
        n = len(tasks)
        seeds = [self.seed + 17 * i for i in range(n)]
        if fidelity is Fidelity.LIGHT:
            # fewer eval tasks — measurement error only (keep order stable)
            tasks = tasks[: max(1, n // 2)] if n > 1 else tasks
            seeds = seeds[: len(tasks)]

        bound = getattr(self.evaluator, "cost_upper_bound", None)
        if ledger is not None and callable(bound):
            ledger.require_capacity(bound(tasks) + bound(tasks))

        parent_traces = await self.evaluator.evaluate(
            parent, list(tasks), split=split, seeds=seeds
        )
        cand_traces = await self.evaluator.evaluate(
            candidate, list(tasks), split=split, seeds=seeds
        )

        cost = BudgetItem()
        for a, b in zip(parent_traces, cand_traces):
            cost = cost + a.cost + b.cost
        if ledger is not None and not cost.is_zero:
            ledger.record_actual(f"probe/{probe_id or 'paired'}", cost)

        deltas = [b.score - a.score for a, b in zip(parent_traces, cand_traces)]
        mean, half = _mean_ci(deltas)
        return ProbeResult(
            probe_id=probe_id or f"probe-{candidate.version[:8]}",
            parent_version=parent.version,
            candidate_version=candidate.version,
            fidelity=fidelity,
            delta_mean=mean,
            delta_half_width=half,
            n_tasks=len(tasks),
            cost=cost,
            traces=tuple(parent_traces) + tuple(cand_traces),
        )


def _mean_ci(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n < 2:
        return mean, abs(mean)
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, 1.96 * math.sqrt(var / n)
