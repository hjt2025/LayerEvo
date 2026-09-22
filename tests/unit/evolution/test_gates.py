"""Promotion gate tests (paper §4.6)."""

from __future__ import annotations

from statistics import NormalDist

import pytest

from layerevo.evolution.bundle import AgentBundle
from layerevo.evolution.gates import (
    ContractReport,
    GateDecision,
    PromotionGate,
    PromotionRule,
    default_contract,
)
from layerevo.evolution.patch import EvolutionPatch
from layerevo.evolution.trace import EpisodeTrace, SPLIT_EVOLVE, SPLIT_GATE


def _bundle(version: str) -> AgentBundle:
    return AgentBundle(version=version, runtime_config_yaml="x: 1\n")


def _patch() -> EvolutionPatch:
    from layerevo.evolution.types import EvolutionLayer

    return EvolutionPatch(
        layer=EvolutionLayer.L1_COMPONENT,
        targets=(),
        artifact_path="artifact.bin",  # passes default_contract via artifact
    )


def _traces(scores, split=SPLIT_GATE):
    return [
        EpisodeTrace(trace_id=f"t{i}", task_id=str(i), task_source="fake", split=split, score=s)
        for i, s in enumerate(scores)
    ]


class TestPromotionRule:
    def test_promote_improved(self):
        rule = PromotionRule(min_improvement=0.05)
        d = rule.decision(incumbent=0.5, candidate=0.7, half_width=0.05)
        assert d.verdict == "promote_improved"
        assert d.promote

    def test_promote_noninferior_within_tolerance(self):
        rule = PromotionRule(regression_tolerance=0.02)
        d = rule.decision(incumbent=0.5, candidate=0.49, half_width=0.0)
        # delta=-0.01 >= -0.02 → within tolerance band
        assert d.verdict in ("promote_improved", "promote_noninferior")
        assert d.promote

    def test_uncertainty_does_not_establish_noninferiority(self):
        rule = PromotionRule()
        d = rule.decision(incumbent=0.5, candidate=0.45, half_width=0.1)
        assert d.verdict == "reject"

    def test_reject_clear_regression(self):
        rule = PromotionRule(regression_tolerance=0.02)
        d = rule.decision(incumbent=0.5, candidate=0.2, half_width=0.01)
        assert d.verdict == "reject"
        assert not d.promote


class TestPromotionGate:
    def test_promotes_improved_candidate(self):
        gate = PromotionGate(PromotionRule(min_improvement=0.05))
        patch = EvolutionPatch(targets=(), artifact_path="a.bin")
        decision = gate.evaluate(
            patch,
            _bundle("child"),
            incumbent=_bundle("root"),
            incumbent_mean=0.4,
            candidate_traces=_traces([0.7, 0.7, 0.7, 0.7]),
        )
        assert decision.promote
        assert len(gate.records) == 1

    def test_contract_failure_rejects(self):
        gate = PromotionGate(contract=lambda p, b: ContractReport(ok=False, violations=("bad",)))
        decision = gate.evaluate(
            EvolutionPatch(),
            _bundle("child"),
            incumbent=_bundle("root"),
            incumbent_mean=0.5,
            candidate_traces=_traces([0.9, 0.9]),
        )
        assert decision.verdict == "reject"
        assert "bad" in decision.reason

    def test_check_budget_exhaustion(self):
        rule = PromotionRule(max_checks_per_lineage=2)
        gate = PromotionGate(rule)
        patch = EvolutionPatch(targets=(), artifact_path="a.bin")
        kwargs = dict(
            incumbent=_bundle("root"),
            incumbent_mean=0.4,
            candidate_traces=_traces([0.5, 0.5]),
            lineage_root="root",
        )
        gate.evaluate(patch, _bundle("c1"), **kwargs)
        gate.evaluate(patch, _bundle("c2"), **kwargs)
        assert gate.checks_remaining("root") == 0
        d3 = gate.evaluate(patch, _bundle("c3"), **kwargs)
        assert d3.verdict == "reject"
        assert "exhausted" in d3.reason

    def test_prefers_gate_split_traces(self):
        gate = PromotionGate(PromotionRule())
        patch = EvolutionPatch(targets=(), artifact_path="a.bin")
        mixed = _traces([0.1, 0.1], split=SPLIT_EVOLVE) + _traces([0.8, 0.8], split=SPLIT_GATE)
        d = gate.evaluate(
            patch, _bundle("child"), incumbent=_bundle("root"), incumbent_mean=0.2, candidate_traces=mixed
        )
        # gate-split scores (0.8) dominate the decision, evolve-split ignored
        assert d.candidate == pytest.approx(0.8)

    def test_half_width_from_spread(self):
        gate = PromotionGate(PromotionRule())
        patch = EvolutionPatch(targets=(), artifact_path="a.bin")
        d = gate.evaluate(
            patch,
            _bundle("child"),
            incumbent=_bundle("root"),
            incumbent_mean=0.5,
            candidate_traces=_traces([0.0, 1.0]),  # wide spread
        )
        assert d.half_width == pytest.approx(NormalDist().inv_cdf(1 - 0.05 / 3) * 0.5)

    def test_paired_gate_uses_incumbent_on_same_tasks(self):
        gate = PromotionGate(PromotionRule())
        patch = EvolutionPatch(artifact_path="a.bin")
        candidate = _traces([0.4, 0.4])
        incumbent = _traces([0.8, 0.8])
        decision = gate.evaluate(
            patch, _bundle("child"), incumbent=_bundle("root"),
            incumbent_mean=0.1, candidate_traces=candidate,
            incumbent_traces=incumbent,
        )
        assert decision.incumbent == pytest.approx(0.8)
        assert decision.verdict == "reject"

    def test_one_gate_task_cannot_establish_improvement(self):
        gate = PromotionGate(PromotionRule(min_improvement=0.01))
        decision = gate.evaluate(
            EvolutionPatch(artifact_path="a.bin"), _bundle("child"),
            incumbent=_bundle("root"), incumbent_mean=0.0,
            candidate_traces=_traces([1.0]), incumbent_traces=_traces([0.0]),
        )
        assert decision.verdict == "reject"
