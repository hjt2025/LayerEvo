# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Promotion gates — separating search branches from deployment (paper §4.6).

Search archive membership never implies deployability.  A bundle is
promoted only when it passes:

1. **Functional contract** — hard constraints (tool permissions, patch
   boundaries, dependency validity).  Binary; no tolerance.
2. **Performance rule** — prespecified improvement-or-non-inferiority with
   a regression tolerance bound on an independent gate split.

The driver limits checks per lineage and gives each check a disjoint gate
batch. Normal-approximation bounds use a Bonferroni allocation across the
maximum number of checks. Tiny batches still require cautious interpretation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist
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
        alpha: error budget divided across the maximum gate checks.
    """

    min_improvement: float = 0.0
    regression_tolerance: float = 0.0
    max_checks_per_lineage: int = 3
    alpha: float = 0.05

    def decision(self, incumbent: float, candidate: float, half_width: float) -> "GateDecision":
        delta = candidate - incumbent
        lower_bound = delta - half_width
        margin = self.regression_tolerance
        if self.min_improvement > 0:
            verdict = "promote_improved" if lower_bound >= self.min_improvement else "reject"
        elif lower_bound >= -self.regression_tolerance:
            verdict = "promote_noninferior"
        else:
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
        checks = max(1, self.rule.max_checks_per_lineage)
        z = NormalDist().inv_cdf(1 - self.rule.alpha / checks)
        if incumbent_traces is not None:
            incumbents = {t.task_id: t for t in incumbent_traces if t.split == SPLIT_GATE}
            pairs = [(t.score, incumbents[t.task_id].score) for t in used if t.task_id in incumbents]
            if len(pairs) != n:
                raise ValueError("candidate and incumbent gate traces must cover the same tasks")
            incumbent_mean = sum(base for _, base in pairs) / n if n else 0.0
            deltas = [candidate - base for candidate, base in pairs]
            delta_mean = sum(deltas) / n if n else 0.0
            if n >= 2:
                var = sum((d - delta_mean) ** 2 for d in deltas) / (n - 1)
                half = z * math.sqrt(var / n)
            else:
                half = float("inf")
        elif n >= 2:
            var = sum((t.score - cand_mean) ** 2 for t in used) / (n - 1)
            half = z * math.sqrt(var / n)
        else:
            half = float("inf")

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
            )
        )
        return decision
