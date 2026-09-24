"""Planner tests (paper §4.5): beam, MCTS/UCT, stopping rule."""

from __future__ import annotations

import math

import pytest

from layerevo.evolution.bundle import AgentBundle
from layerevo.evolution.ledger import BudgetItem, BudgetLedger, BudgetQuota
from layerevo.evolution.planner import (
    BeamPlanner,
    MCTSPlanner,
    MacroAction,
    SearchNode,
    legal_layers,
    should_stop,
    uct_score,
)
from layerevo.evolution.types import EvolutionLayer


def _node(version="v0", depth=0, remaining=10.0):
    return SearchNode(
        bundle=AgentBundle(version=version, runtime_config_yaml="x: 1\n"),
        depth=depth,
        remaining_usd=remaining,
    )


def _action(layer=EvolutionLayer.L1_COMPONENT, kind="evolve", label=""):
    return MacroAction(kind=kind, layer=layer, label=label or f"{kind}/{layer.value}")


class TestUctScore:
    def test_unvisited_action_gets_infinite_exploration(self):
        # n_action=0 -> sqrt(log(n+1)/1); with n_state=0 -> sqrt(log(1)/1)=0
        assert uct_score(0.5, n_state=0, n_action=0, kappa=1.41) == pytest.approx(0.5)

    def test_visited_action_exploration_shrinks(self):
        fresh = uct_score(0.5, n_state=10, n_action=0, kappa=1.0)
        visited = uct_score(0.5, n_state=10, n_action=9, kappa=1.0)
        assert fresh > visited

    def test_kappa_scales_exploration_term(self):
        base = uct_score(0.0, n_state=100, n_action=1, kappa=1.0)
        doubled = uct_score(0.0, n_state=100, n_action=1, kappa=2.0)
        assert doubled == pytest.approx(2.0 * base)

    def test_matches_paper_equation(self):
        q, n_state, n_action, kappa = 0.3, 50, 5, 1.41
        expected = q + kappa * math.sqrt(math.log(n_state + 1) / (n_action + 1))
        assert uct_score(q, n_state=n_state, n_action=n_action, kappa=kappa) == pytest.approx(expected)


class TestMCTSPlanner:
    def test_select_prefers_unvisited_actions(self):
        planner = MCTSPlanner(kappa=1.41)
        node = _node()
        a1, a2 = _action(label="evolve/L1"), _action(layer=EvolutionLayer.L2_ORGANIZATION, label="evolve/L2")
        # visit a1 a few times with mediocre outcomes
        for _ in range(5):
            planner.record(node, a1, 0.1)
        picked = planner.select(node, [a1, a2])
        assert picked is not None
        assert picked[0] is a2  # unvisited -> maximal exploration bonus

    def test_record_updates_mean(self):
        planner = MCTSPlanner()
        node = _node()
        a = _action()
        planner.record(node, a, 0.2)
        planner.record(node, a, 0.4)
        stats = planner.stats(node)[a.describe()]
        assert stats.visits == 2
        assert stats.mean == pytest.approx(0.3)

    def test_select_returns_none_when_only_stop(self):
        planner = MCTSPlanner()
        assert planner.select(_node(), [MacroAction(kind="stop")]) is None

    def test_state_key_ignores_budget_and_uses_depth(self):
        planner = MCTSPlanner()
        # budget drain must not fragment (state, action) statistics
        n1 = _node("v0", depth=0, remaining=10.4)
        n2 = _node("v0", depth=0, remaining=0.2)
        n3 = _node("v0", depth=1, remaining=10.4)
        assert planner.state_key(n1) == planner.state_key(n2)
        assert planner.state_key(n1) != planner.state_key(n3)


class TestBeamPlanner:
    def test_layer_order_low_first(self):
        planner = BeamPlanner(low_layer_first=True)
        ordered = planner.order_layers(
            (EvolutionLayer.L3_MODEL, EvolutionLayer.L1_COMPONENT, EvolutionLayer.L2_ORGANIZATION)
        )
        assert ordered[0] is EvolutionLayer.L1_COMPONENT
        assert ordered[-1] is EvolutionLayer.L3_MODEL

    def test_layer_order_ablatable(self):
        planner = BeamPlanner(low_layer_first=False)
        layers = (EvolutionLayer.L3_MODEL, EvolutionLayer.L1_COMPONENT)
        assert set(planner.order_layers(layers)) == set(layers)

    def test_select_respects_beam_width(self):
        planner = BeamPlanner(beam_width=2)
        node = _node()
        actions = [_action(layer=l) for l in EvolutionLayer]
        ranked = planner.select(node, {node.bundle.version: actions})
        assert len(ranked) == 2
        # L1 has the highest prior -> ranks first
        assert ranked[0][1].layer is EvolutionLayer.L1_COMPONENT

    def test_select_skips_stop_and_deep_nodes(self):
        planner = BeamPlanner(beam_width=3)
        node = _node(depth=2)
        node = SearchNode(
            bundle=node.bundle, depth=2, remaining_usd=1.0,
        )
        actions = [_action(), MacroAction(kind="stop")]
        assert planner.select(node, {node.bundle.version: actions}) == []


class TestLegalLayers:
    def test_all_capability_layers_legal_from_any_node(self):
        caps = (EvolutionLayer.L1_COMPONENT, EvolutionLayer.L2_ORGANIZATION)
        assert legal_layers(_node(), caps) == caps

    def test_skipping_and_revisiting_allowed(self):
        # no state in the node forbids revisiting L1 after L3
        node = _node()
        node.layer_history = (EvolutionLayer.L3_MODEL, EvolutionLayer.L2_ORGANIZATION)
        caps = (EvolutionLayer.L1_COMPONENT,)
        assert legal_layers(node, caps) == caps


class TestShouldStop:
    def test_stops_when_budget_exhausted(self):
        ledger = BudgetLedger(quota=BudgetQuota(total_usd=1.0, max_actions=1))
        ledger.charge("a", BudgetItem(usd=0.5))
        stop, reason = should_stop(ledger)
        assert stop and reason == "budget_exhausted"

    def test_stops_when_no_actions(self):
        ledger = BudgetLedger()
        stop, reason = should_stop(ledger, planner_has_actions=False)
        assert stop and reason == "no_feasible_actions"

    def test_stops_on_marginal_gain(self):
        ledger = BudgetLedger()
        stop, reason = should_stop(
            ledger, last_gain_per_usd=0.01, min_gain_per_usd=0.05
        )
        assert stop and reason == "marginal_gain_below_floor"

    def test_no_measurement_never_stops_on_gain(self):
        ledger = BudgetLedger()
        stop, reason = should_stop(ledger, min_gain_per_usd=0.05)
        assert not stop and reason == ""

    def test_continues_when_progressing(self):
        ledger = BudgetLedger()
        stop, reason = should_stop(
            ledger, last_gain_per_usd=0.2, min_gain_per_usd=0.05
        )
        assert not stop and reason == ""