"""Active probing tests (paper §4.3–§4.4)."""

from __future__ import annotations

import pytest

from layerevo.evolution.bundle import AgentBundle
from layerevo.evolution.ledger import BudgetItem, BudgetLedger, BudgetQuota
from layerevo.evolution.probe import (
    ActiveProber,
    Fidelity,
    ProbeResult,
    ProbeSpec,
    probe_priority,
    voi_net,
)
from layerevo.evolution.patch import EvolutionPatch
from layerevo.evolution.trace import EpisodeTrace


class _ScriptedEvaluator:
    """Deterministic evaluator: score is a function of the bundle version."""

    name = "scripted"

    def __init__(self, scores: dict[str, float], cost_usd: float = 0.01):
        self.scores = scores
        self.cost_usd = cost_usd
        self.calls: list[tuple[str, list]] = []

    async def evaluate(self, bundle, tasks, *, split="evolve", seeds=None):
        self.calls.append((bundle.version, list(tasks)))
        score = self.scores.get(bundle.version, 0.0)
        return [
            EpisodeTrace(
                trace_id=f"{bundle.version}-{i}",
                task_id=str(i),
                task_source="fake",
                split=split,
                parent_version=bundle.version,
                score=score,
                cost=BudgetItem(usd=self.cost_usd),
                seed=seeds[i] if seeds else None,
            )
            for i in range(len(tasks))
        ]


def _bundle(version: str) -> AgentBundle:
    return AgentBundle(version=version, runtime_config_yaml="x: 1\n")


class TestVoiNet:
    def test_positive_when_probe_reveals_value(self):
        class _Est:
            def estimate(self, state):
                return state.get("w", 0.0) + state["remaining_usd"]

        patch = EvolutionPatch()
        spec = ProbeSpec(probe_id="p1", patch=patch, parent_version="v0")
        # after the probe, expected terminal value rises by 0.5 on average
        value = voi_net(
            spec,
            estimator=_Est(),
            state_after={"samples": [{"w": 1.0}, {"w": 0.0}]},
            state_now={"w": 0.25, "remaining_usd": 1.0},
            cost_usd=0.1,
        )
        assert value == pytest.approx(0.5 - 0.25 - 0.1)

    def test_negative_when_cost_exceeds_gain(self):
        class _Est:
            def estimate(self, state):
                return state["remaining_usd"]

        value = voi_net(
            ProbeSpec(probe_id="p", patch=EvolutionPatch(), parent_version="v0"),
            estimator=_Est(),
            state_after={},
            state_now={"remaining_usd": 1.0},
            cost_usd=0.5,
        )
        assert value == pytest.approx(-0.5)

    def test_caps_sample_count(self):
        class _Est:
            def __init__(self):
                self.n = 0

            def estimate(self, state):
                self.n += 1
                return state["remaining_usd"]

        est = _Est()
        voi_net(
            ProbeSpec(probe_id="p", patch=EvolutionPatch(), parent_version="v0"),
            estimator=est,
            state_after={"samples": [{}] * 50},
            state_now={"remaining_usd": 1.0},
            cost_usd=0.0,
            n_samples=8,
        )
        assert est.n == 9  # 8 samples + the baseline


class TestProbePriority:
    def test_overlap_beats_no_overlap(self):
        overlapping = probe_priority(
            delta_mean=0.0, delta_half_width=0.2, baseline_half_width=0.2, probe_cost_usd=0.1
        )
        decided = probe_priority(
            delta_mean=0.5, delta_half_width=0.01, baseline_half_width=0.2, probe_cost_usd=0.1
        )
        assert overlapping > decided

    def test_cheaper_probe_ranks_higher(self):
        cheap = probe_priority(
            delta_mean=0.0, delta_half_width=0.2, baseline_half_width=0.2, probe_cost_usd=0.0
        )
        expensive = probe_priority(
            delta_mean=0.0, delta_half_width=0.2, baseline_half_width=0.2, probe_cost_usd=5.0
        )
        assert cheap > expensive


class TestProbeResult:
    def test_overlap_zero(self):
        result = ProbeResult(probe_id="p", parent_version="v0", delta_mean=0.05, delta_half_width=0.1)
        assert result.intervals_overlap_zero
        assert result.rank_could_flip

    def test_no_overlap_when_decisive(self):
        result = ProbeResult(probe_id="p", parent_version="v0", delta_mean=0.3, delta_half_width=0.1)
        assert not result.intervals_overlap_zero


class TestActiveProber:
    async def test_paired_runs_share_seeds(self):
        evaluator = _ScriptedEvaluator({"parent": 0.4, "child": 0.6})
        prober = ActiveProber(evaluator, seed=100)
        tasks = [object() for _ in range(4)]
        result = await prober.paired_runs(
            _bundle("parent"), _bundle("child"), tasks, fidelity=Fidelity.FULL
        )

        assert result.delta_mean == pytest.approx(0.2)
        assert result.n_tasks == 4
        assert len(result.traces) == 8
        # both runs saw the same task objects, in the same order
        parent_call, child_call = evaluator.calls[0], evaluator.calls[1]
        assert parent_call[0] == "parent" and child_call[0] == "child"
        assert [id(t) for t in parent_call[1]] == [id(t) for t in child_call[1]]

    async def test_light_fidelity_halves_tasks(self):
        evaluator = _ScriptedEvaluator({"parent": 0.0, "child": 1.0})
        prober = ActiveProber(evaluator)
        tasks = [object() for _ in range(6)]
        full = await prober.paired_runs(_bundle("parent"), _bundle("child"), tasks, fidelity=Fidelity.FULL)
        light = await prober.paired_runs(_bundle("parent"), _bundle("child"), tasks, fidelity=Fidelity.LIGHT)
        assert full.n_tasks == 6
        assert light.n_tasks == 3

    async def test_cost_charged_to_ledger(self):
        evaluator = _ScriptedEvaluator({"parent": 0.0, "child": 0.0}, cost_usd=0.05)
        ledger = BudgetLedger(quota=BudgetQuota(total_usd=10.0))
        prober = ActiveProber(evaluator)
        tasks = [object() for _ in range(2)]
        await prober.paired_runs(
            _bundle("parent"), _bundle("child"), tasks,
            fidelity=Fidelity.FULL, ledger=ledger, probe_id="p9",
        )
        # 2 tasks × 2 bundles × $0.05
        assert ledger.spent.usd == pytest.approx(0.2)
        assert "probe/p9" in ledger.by_label()

    async def test_delta_sign_follows_scores(self):
        evaluator = _ScriptedEvaluator({"parent": 0.8, "child": 0.2})
        prober = ActiveProber(evaluator)
        result = await prober.paired_runs(_bundle("parent"), _bundle("child"), [object()])
        assert result.delta_mean == pytest.approx(-0.6)
