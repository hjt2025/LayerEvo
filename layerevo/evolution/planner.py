# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Budget-aware cross-layer path search (paper §4.5).

Tree nodes hold the *search state* (version archive + evidence + remaining
budget), not merely a layer label; edges are macro-actions (candidate
generation, probe, extra evaluation, promotion check, stop).  Skipping and
revisiting layers are legal moves — walking all three layers is never
required.  The low-layer prior influences only initialization order.

Two planners are provided:

- :class:`BeamPlanner` — the first implementation and the baseline: keep
  the ``beam_width`` most promising partial paths, expand one macro-action
  per round, prune by estimated terminal value under remaining budget.
- :class:`MCTSPlanner` — the main-algorithm candidate: UCT selection
  (Eq. 5) over per-(state, action) visit counts with a budget-aware
  Q̂.  Simulation counts are *planning* explorations only; real
  measurements live in the evidence store and are counted separately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from .types import EvolutionLayer, LAYER_PRIOR_WEIGHTS

if TYPE_CHECKING:
    from .bundle import AgentBundle
    from .ledger import BudgetItem, BudgetLedger
    from .patch import EvolutionPatch
    from .profile import InitialProfile


# ── macro-actions ────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class MacroAction:
    """A durative action option at a search node (§3.3)."""

    kind: str                       # "evolve" | "probe" | "extra_eval" | "gate" | "stop"
    layer: EvolutionLayer | None = None
    operator_family: str = ""
    patch: "EvolutionPatch | None" = None
    resource_cap_usd: float | None = None
    label: str = ""

    def describe(self) -> str:
        if self.kind == "stop":
            return "stop"
        parts = [self.kind]
        if self.layer is not None:
            parts.append(self.layer.value)
        if self.operator_family:
            parts.append(self.operator_family)
        return "/".join(parts)


@runtime_checkable
class CandidateProposer(Protocol):
    """Generates a finite list of executable EvolutionPatches for a node."""

    async def propose(
        self,
        bundle: "AgentBundle",
        layers: "tuple[EvolutionLayer, ...]",
        *,
        max_candidates: int = 4,
    ) -> "list[EvolutionPatch]": ...


@runtime_checkable
class ValueEstimator(Protocol):
    """A calibrated planning-value proxy for action ``a`` at state ``X``.

    The default LLM estimator predicts immediate paired score delta, not an
    unobservable terminal return.  Planners replace it with measured returns
    after execution; richer learned terminal estimators may implement this
    protocol later.
    """

    def estimate(
        self,
        node: "SearchNode",
        action: MacroAction,
    ) -> float: ...


# ── search nodes ─────────────────────────────────────────────────────────────

@dataclass(slots=True)
class SearchNode:
    """A search state: current bundle + archive context + budget (§3.3)."""

    bundle: "AgentBundle"
    depth: int = 0
    remaining_usd: float | None = None
    best_score: float | None = None       # best validated score so far
    profile: "InitialProfile | None" = None
    #: Observable features for surrogate estimation: failure distribution,
    #: available training data, applied patches, layer history.
    features: dict[str, Any] = field(default_factory=dict)
    #: Layer visit history — enables revisit/sequence effects (§3.2).
    layer_history: tuple[EvolutionLayer, ...] = ()

    def child(self, bundle: "AgentBundle", layer: EvolutionLayer | None = None) -> "SearchNode":
        history = self.layer_history + ((layer,) if layer else ())
        return SearchNode(
            bundle=bundle,
            depth=self.depth + 1,
            remaining_usd=self.remaining_usd,
            best_score=self.best_score,
            profile=self.profile,
            features=dict(self.features),
            layer_history=history,
        )


def legal_layers(node: SearchNode, capabilities: "tuple[EvolutionLayer, ...]") -> tuple[EvolutionLayer, ...]:
    """All feasible layers remain legal from every node — skipping and
    revisiting are allowed; the low-layer prior only biases priors."""
    return tuple(l for l in EvolutionLayer if l in capabilities)


# ── beam search ──────────────────────────────────────────────────────────────

@dataclass(slots=True)
class BeamPlanner:
    """Breadth-limited best-first search over macro-action sequences.

    Args:
        beam_width: number of partial paths retained per round.
        max_depth: maximum evolution path length (paper ablation: 1–3).
        low_layer_first: initialization prior only (ablatable).
    """

    beam_width: int = 3
    max_depth: int = 2
    low_layer_first: bool = True
    estimator: ValueEstimator | None = None

    def order_layers(self, layers: tuple[EvolutionLayer, ...]) -> list[EvolutionLayer]:
        ranked = sorted(
            layers,
            key=lambda l: -LAYER_PRIOR_WEIGHTS[l] if self.low_layer_first else 0,
        )
        return list(ranked)

    def select(
        self,
        root: SearchNode,
        candidates: "dict[str, list[MacroAction]]",  # version -> actions
    ) -> list[tuple[SearchNode, MacroAction, float]]:
        """Rank (node, action) pairs by estimated value; keep beam width."""
        scored: list[tuple[SearchNode, MacroAction, float]] = []
        for version, actions in candidates.items():
            for node in self._nodes_for(root, version):
                if node.depth >= self.max_depth:
                    continue
                for a in actions:
                    if a.kind == "stop":
                        continue
                    v = self._value(node, a)
                    scored.append((node, a, v))
        scored.sort(key=lambda t: -t[2])
        return scored[: self.beam_width]

    def _nodes_for(self, root: SearchNode, version: str) -> list[SearchNode]:
        # In the beam, the frontier is tracked by the driver via root.features
        frontier = root.features.get("frontier") or {root.bundle.version: root}
        node = frontier.get(version)
        return [node] if node is not None and node is not root else ([root] if version == root.bundle.version else [])

    def _value(self, node: SearchNode, action: MacroAction) -> float:
        if self.estimator is not None:
            return self.estimator.estimate(node, action)
        # cheap default: layer prior − depth penalty (proxy until a surrogate
        # is trained; the planner asks for probes when intervals are wide)
        prior = LAYER_PRIOR_WEIGHTS.get(action.layer or EvolutionLayer.L1_COMPONENT, 0.5)
        return prior * (1.0 / (1.0 + node.depth))


# ── MCTS with UCT (Eq. 5) ────────────────────────────────────────────────────

@dataclass(slots=True)
class _ActionStat:
    visits: int = 0
    value_sum: float = 0.0
    last_outcome: float | None = None

    @property
    def mean(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


def uct_score(
    q_hat: float,
    *,
    n_state: int,
    n_action: int,
    kappa: float,
) -> float:
    """Eq. (5): a* = argmax [ Q̂(X,a,b) + κ·sqrt(log(N(X)+1) / (N(X,a)+1)) ]."""
    return q_hat + kappa * math.sqrt(math.log(n_state + 1) / (n_action + 1))


@dataclass(slots=True)
class MCTSPlanner:
    """UCT over per-(state, action) statistics; κ controls exploration.

    ``state_key`` collapses a search state to a hashable key (version +
    search depth).  Remaining budget is deliberately *not* part of the key:
    budget drains monotonically, so bucketing by it fragments (state, action)
    statistics across rounds before they accumulate.  Budget still enters
    the search through action feasibility.  Visit counts count
    *simulations/selections* for planning only — they are never evidence
    (§4.5).
    """

    kappa: float = 1.41
    max_depth: int = 3
    estimator: ValueEstimator | None = None
    _stats: dict[tuple, dict[str, _ActionStat]] = field(default_factory=dict)

    def state_key(self, node: SearchNode) -> tuple:
        return (node.bundle.version, node.depth)

    def stats(self, node: SearchNode) -> dict[str, _ActionStat]:
        return self._stats.setdefault(self.state_key(node), {})

    def record(self, node: SearchNode, action: MacroAction, outcome: float) -> None:
        st = self.stats(node).setdefault(action.describe(), _ActionStat())
        st.visits += 1
        st.value_sum += outcome
        st.last_outcome = outcome

    def select(
        self,
        node: SearchNode,
        actions: "list[MacroAction]",
    ) -> tuple[MacroAction, float] | None:
        """Pick a* by Eq. (5); returns None when only 'stop' remains."""
        real = [a for a in actions if a.kind != "stop"]
        if not real:
            return None
        table = self.stats(node)
        n_state = sum(st.visits for st in table.values())
        best: tuple[MacroAction, float] | None = None
        for a in real:
            label = a.describe()
            st = table.get(label)
            q = self._q(node, a) if st is None or st.visits == 0 else st.mean
            score = uct_score(q, n_state=n_state, n_action=st.visits if st else 0, kappa=self.kappa)
            if best is None or score > best[1]:
                best = (a, score)
        return best

    def _q(self, node: SearchNode, action: MacroAction) -> float:
        if self.estimator is not None:
            return self.estimator.estimate(node, action)
        prior = LAYER_PRIOR_WEIGHTS.get(action.layer or EvolutionLayer.L1_COMPONENT, 0.5)
        return prior * (1.0 / (1.0 + node.depth))


# ── stopping rule ────────────────────────────────────────────────────────────

def should_stop(
    ledger: "BudgetLedger",
    *,
    last_gain_per_usd: float | None = None,
    min_gain_per_usd: float = 0.0,
    planner_has_actions: bool = True,
) -> tuple[bool, str]:
    """Stop when budget is exhausted, no actions remain, or marginal gains
    have fallen below the opportunity cost (Algorithm 1, line 6–7).

    ``last_gain_per_usd`` is the realized score gain per dollar of the most
    recent applied action; ``min_gain_per_usd`` > 0 enables the marginal-gain
    stop (score units per USD).  ``None`` means "no measured action yet" and
    never triggers the stop.
    """
    if not ledger.has_budget():
        return True, "budget_exhausted"
    if not planner_has_actions:
        return True, "no_feasible_actions"
    if (
        last_gain_per_usd is not None
        and min_gain_per_usd > 0
        and last_gain_per_usd < min_gain_per_usd
    ):
        return True, "marginal_gain_below_floor"
    return False, ""
