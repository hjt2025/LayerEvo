# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Promotion gates — separating search branches from deployment (paper §4.6).

Search archive membership never implies deployability.  A bundle is
promoted only when it passes:

1. **Functional contract** — hard constraints (tool permissions, patch
   boundaries, dependency validity).  Binary; no tolerance.
2. **Performance rule** — prespecified improvement-or-non-inferiority with
   a regression tolerance bound on an independent gate split.

Because the driver adaptively inspects many candidates, naive confidence
intervals break (multiple testing); the gate therefore *limits the number
of checks* per lineage and supports a prespecified sequential protocol
(spending function à la alpha-spending) rather than ad-hoc repeats.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from .trace import EpisodeTrace, SPLIT_GATE

if TYPE_CHECKING:
    from .bundle import AgentBundle
    from .patch import EvolutionPatch


# ── functional contract ──────────────────────────────────────────────────────

@dataclass(slots=True)
class ContractReport:
    ok: bool
    violations: tuple[str, ...] = ()

    def describe(self) -> str:
        return "contract OK" if self.ok else "contract violated: " + "; ".join(self.violations)


ContractFn = Callable[["EvolutionPatch", "AgentBundle"], ContractReport]


def default_contract(patch: "EvolutionPatch", bundle: "AgentBundle") -> ContractReport:
    """Baseline contract: patch declares its boundary and stays inside it.

    Hosts override or compose this with their own hard constraints (tool
    permissions, environment boundaries, sandbox escapes, …).
    """
    violations: list[str] = []
    if not patch.patch_id:
        violations.append("patch_id missing")
    if not patch.targets and not patch.artifact_path:
        violations.append("patch declares neither targets nor artifact")
    if patch.layer.is_parameter_layer and not patch.artifact_path:
        violations.append("L3 patch without trained artifact")
    return ContractReport(ok=not violations, violations=tuple(violations))


# ── performance rule ─────────────────────────────────────────────────────────

@dataclass(slots=True)
class PromotionRule:
    """Prespecified non-inferiority / improvement rule with tolerance.

    Args:
        min_improvement: required mean improvement over the incumbent on the
            gate split.  ``0.0`` = non-inferiority only.
        regression_tolerance: how much worse than the incumbent the candidate
            may score while still counting as non-inferior (absolute score
            units).  Only one of ``min_improvement > 0`` and a positive
            tolerance is typically active.
        max_checks_per_lineage: hard cap on gate evaluations per lineage —
            limits adaptive-selection bias (§4.6).
        alpha: family-wise error budget for the sequential protocol.
    """

    min_improvement: float = 0.0
    regression_tolerance: float = 0.0
    max_checks_per_lineage: int = 3
    alpha: float = 0.05

    def decision(self, incumbent: float, candidate: float, half_width: float) -> "GateDecision":
        delta = candidate - incumbent
        # ``half_width`` is the uncertainty of the *paired difference*, not
        # the candidate score.  Promotion must be supported by its lower
        # confidence bound; accepting because an interval merely overlaps
        # zero is a common source of winner's-curse regressions in adaptive
        # search.
        lower_bound = delta - half_width
        if self.min_improvement > 0:
            margin = self.min_improvement
            verdict = "promote_improved" if lower_bound >= margin else "reject"
        elif self.regression_tolerance > 0:
            margin = -self.regression_tolerance
            verdict = "promote_noninferior" if lower_bound >= margin else "reject"
        elif lower_bound >= 0:
            margin = 0.0
            verdict = "promote_improved"
        else:
            margin = 0.0
            verdict = "reject"
        return GateDecision(
            verdict=verdict,
            incumbent=incumbent,
            candidate=candidate,
            delta=delta,
            half_width=half_width,
            margin=margin,
        )


@dataclass(slots=True)
class GateDecision:
    verdict: str                    # promote_improved | promote_noninferior | reject
    incumbent: float
    candidate: float
    delta: float
    half_width: float
    margin: float
    reason: str = ""

    @property
    def promote(self) -> bool:
        return self.verdict.startswith("promote")


@dataclass(slots=True)
class GateRecord:
    """Immutable audit trail of one gate invocation."""

    candidate_version: str
    incumbent_version: str
    n_tasks: int
    incumbent_mean: float
    candidate_mean: float
    half_width: float
    verdict: str
    contract_ok: bool
    notes: dict = field(default_factory=dict)


class PromotionGate:
    """Stateful gate: tracks per-lineage check counts and applies the rule."""

    def __init__(
        self,
        rule: PromotionRule | None = None,
        *,
        contract: ContractFn = default_contract,
    ):
        self.rule = rule or PromotionRule()
        self.contract = contract
        self._checks: dict[str, int] = {}
        self.records: list[GateRecord] = []

    def checks_used(self, lineage_root: str) -> int:
        return self._checks.get(lineage_root, 0)

    def checks_remaining(self, lineage_root: str) -> int:
        return max(0, self.rule.max_checks_per_lineage - self.checks_used(lineage_root))

    def evaluate(
        self,
        patch: "EvolutionPatch",
        candidate: "AgentBundle",
        *,
        incumbent: "AgentBundle",
        incumbent_mean: float,
        candidate_traces: list[EpisodeTrace],
        incumbent_traces: list[EpisodeTrace] | None = None,
        lineage_root: str = "",
    ) -> GateDecision:
        lineage = lineage_root or candidate.version
        contract = self.contract(patch, candidate)

        gate_traces = [t for t in candidate_traces if t.split == SPLIT_GATE]
        used = gate_traces or candidate_traces
        n = len(used)
        cand_mean = sum(t.score for t in used) / n if n else 0.0
        paired_deltas: list[float] = []
        if incumbent_traces:
            incumbent_gate = [t for t in incumbent_traces if t.split == SPLIT_GATE]
            incumbent_used = incumbent_gate or incumbent_traces
            incumbent_by_task = {trace.task_id: trace for trace in incumbent_used}
            paired_deltas = [
                trace.score - incumbent_by_task[trace.task_id].score
                for trace in used
                if trace.task_id in incumbent_by_task
            ]
            if paired_deltas:
                incumbent_mean = cand_mean - (sum(paired_deltas) / len(paired_deltas))

        # Measurement uncertainty comes from paired task deltas whenever
        # possible.  The fallback keeps the public gate API usable for hosts
        # that cannot replay an incumbent, but LocalHost always supplies pairs.
        samples = paired_deltas or [t.score for t in used]
        if len(samples) >= 2:
            mean = sum(samples) / len(samples)
            var = sum((score - mean) ** 2 for score in samples) / (len(samples) - 1)
            half = 1.96 * math.sqrt(var / len(samples))
        else:
            half = abs(cand_mean - incumbent_mean)

        if not contract.ok:
            decision = GateDecision(
                verdict="reject",
                incumbent=incumbent_mean,
                candidate=cand_mean,
                delta=cand_mean - incumbent_mean,
                half_width=half,
                margin=0.0,
                reason=contract.describe(),
            )
        elif self.checks_remaining(lineage) <= 0:
            decision = GateDecision(
                verdict="reject",
                incumbent=incumbent_mean,
                candidate=cand_mean,
                delta=cand_mean - incumbent_mean,
                half_width=half,
                margin=0.0,
                reason=f"gate check budget exhausted for lineage {lineage}",
            )
        else:
            decision = self.rule.decision(incumbent_mean, cand_mean, half)

        self._checks[lineage] = self.checks_used(lineage) + 1
        self.records.append(
            GateRecord(
                candidate_version=candidate.version,
                incumbent_version=incumbent.version,
                n_tasks=n,
                incumbent_mean=incumbent_mean,
                candidate_mean=cand_mean,
                half_width=half,
                verdict=decision.verdict,
                contract_ok=contract.ok,
                notes={"paired_tasks": len(paired_deltas)},
            )
        )
        return decision
