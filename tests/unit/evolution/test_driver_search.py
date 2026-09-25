"""Driver search mechanics — frontier ordering, depth control, probe CI,
L3 probing, gate caching, and the marginal-gain stop."""

from __future__ import annotations

from layerevo.core.model_config import ModelConfig
from layerevo.core.runtime import BaseTask, RuntimeConfig
from layerevo.evolution.driver import (
    EvolutionConfig,
    EvolutionDriver,
    _FrontierEntry,
    _pop_best_frontier,
)
from layerevo.evolution.evaluator import make_task_groups
from layerevo.evolution.host import LocalHost
from layerevo.evolution.ledger import BudgetItem, BudgetQuota
from layerevo.evolution.patch import EvolutionPatch
from layerevo.evolution.probe import Fidelity
from layerevo.evolution.trace import SPLIT_EVOLVE, SPLIT_GATE, EpisodeTrace
from layerevo.evolution.training import TrainingResult
from layerevo.evolution.types import ComponentRef, EvolutionLayer
from tests.fixtures.mock_provider import MockProvider

MARKER_A = "tests.markers.MarkerAProcessor"
MARKER_B = "tests.markers.MarkerBProcessor"


# ── frontier ordering ────────────────────────────────────────────────────────

def test_pop_best_frontier_prefers_score_then_fifo():
    entries = [
        _FrontierEntry("v1", score=0.5, seq=1),
        _FrontierEntry("v2", score=0.9, seq=2),
        _FrontierEntry("v3", score=0.9, seq=3),
        _FrontierEntry("v4", score=0.1, seq=4),
    ]
    assert _pop_best_frontier(entries).version == "v2"   # best score
    assert _pop_best_frontier(entries).version == "v3"   # tie → FIFO (seq)
    assert _pop_best_frontier(entries).version == "v1"
    assert [e.version for e in entries] == ["v4"]


# ── scripted benchmark ───────────────────────────────────────────────────────

class MarkerEvaluator:
    """Score = base + per-marker bumps (scaled by ``gate_factor`` on the gate
    split) + deterministic per-version jitter for CI spread."""

    name = "marker"

    def __init__(self, bumps: dict[str, float], gate_factor: float = 0.2):
        self.bumps = bumps
        self.gate_factor = gate_factor
        self.calls: list[tuple[str, str]] = []

    async def evaluate(self, bundle, tasks, *, split="evolve", seeds=None):
        self.calls.append((bundle.version, split))
        score = 0.25
        for marker, bump in self.bumps.items():
            if marker in bundle.runtime_config_yaml:
                score += bump * (self.gate_factor if split == SPLIT_GATE else 1.0)
        return [
            EpisodeTrace(
                trace_id=f"{bundle.version[:8]}-{split}-{i}",
                task_id=str(i),
                task_source="marker",
                split=split,
                parent_version=bundle.version,
                score=min(1.0, score + 0.02 * ((i + len(bundle.version)) % 3)),
                passed=True,
                exit_reason="done",
                cost=BudgetItem(input_tokens=100, output_tokens=50, usd=0.01),
                seed=seeds[i] if seeds else None,
            )
            for i in range(len(tasks))
        ]

    def gate_calls(self, version: str) -> int:
        return sum(1 for v, split in self.calls if v == version and split == SPLIT_GATE)


class SequenceProposer:
    """Proposes one patch per distinct marker, in order, until exhausted."""

    def __init__(self, markers: tuple[str, ...]):
        self.markers = markers

    async def propose(self, bundle, layers, *, max_candidates=4):
        pending = [m for m in self.markers if m not in bundle.runtime_config_yaml]
        if not pending:
            return []
        marker = pending[0]
        return [
            EvolutionPatch(
                layer=EvolutionLayer.L2_ORGANIZATION,
                operator_family="processor_pipeline",
                targets=(ComponentRef(kind="processor_pipeline", key=marker),),
                diff={"processors": [{"action": "add", "_target_": marker}]},
                hypothesis=f"add {marker.rsplit('.', 1)[-1]}",
            )
        ]


def _driver(tmp_path, evaluator, proposer, **config_overrides):
    host = LocalHost(
        ModelConfig(main=MockProvider(["ok"])),
        RuntimeConfig(),
        archive_root=tmp_path / "archive",
    )
    tasks = [BaseTask(description=f"t{i}", max_steps=2, metadata={"task_id": f"t{i}"})
             for i in range(8)]
    defaults = dict(max_rounds=4, planner="beam", beam_width=2)
    defaults.update(config_overrides)
    return EvolutionDriver(
        host,
        evaluator,
        groups=make_task_groups(tasks[:4], key_fn=lambda t: "all"),
        evolve_tasks=tasks[4:7],
        gate_tasks=tasks[7:],
        quota=BudgetQuota(total_usd=5.0, max_actions=200),
        config=EvolutionConfig(**defaults),
        proposer=proposer,
    ), host


# ── probe mechanics ──────────────────────────────────────────────────────────

async def test_probe_records_delta_with_uncertainty_on_evolve_pool(tmp_path):
    evaluator = MarkerEvaluator({MARKER_A: 0.3})
    driver, _ = _driver(tmp_path, evaluator, SequenceProposer((MARKER_A,)),
                        probe_fidelity=Fidelity.FULL, probe_tasks=3)
    await driver.evolve(cold_start=True)
    outcome = driver.outcomes[0]
    assert outcome.applied
    assert abs(outcome.score_delta - 0.3) < 0.05
    assert outcome.score_half_width is not None and outcome.score_half_width > 0
    # paired probe ran on the evolution pool (§4.3)
    assert any(split == SPLIT_EVOLVE for _, split in evaluator.calls)


# ── depth control ────────────────────────────────────────────────────────────

async def test_search_depth_limits_expansion_of_deep_branches(tmp_path):
    evaluator = MarkerEvaluator({MARKER_A: 0.3, MARKER_B: 0.2})
    driver, _ = _driver(tmp_path, evaluator, SequenceProposer((MARKER_A, MARKER_B)),
                        search_depth=1)
    report = await driver.evolve(cold_start=True)
    # round 1 applied at depth 0; the child sits at depth 1 where the beam
    # refuses to expand — before the depth fix every round restarted at 0
    assert report.rounds == 2
    assert report.exit_reason == "no_feasible_actions"
    assert len(driver.outcomes) == 1


# ── gate mechanics ───────────────────────────────────────────────────────────

async def test_gate_incumbent_runs_are_cached_and_checks_count_from_root(tmp_path):
    # candidates look good on the evolution pool but *lose* on the gate split,
    # so both rounds gate against the same root incumbent
    evaluator = MarkerEvaluator({MARKER_A: 0.3, MARKER_B: 0.3}, gate_factor=-1.0)
    driver, _ = _driver(tmp_path, evaluator, SequenceProposer((MARKER_A, MARKER_B)),
                        max_rounds=3, probe_fidelity=Fidelity.FULL)
    report = await driver.evolve(cold_start=True)
    root = report.root_version
    # two gate checks happened, both charged to the root lineage
    assert driver.gate.checks_used(root) == 2
    # ... but the incumbent's gate split was measured only once (§4.3 reuse)
    assert evaluator.gate_calls(root) == 1
    assert report.returned_version == root  # both candidates were rejected


# ── L3 probing ───────────────────────────────────────────────────────────────

class StubBridge:
    def __init__(self):
        self.training_traces = ()

    async def fit(self, spec, parent, ledger=None):
        self.training_traces = spec.traces
        return TrainingResult(artifact_path=str(parent.version[:8]) + "-lora", cost_usd=0.05)


async def test_l3_candidate_is_probed_like_any_other(tmp_path):
    evaluator = MarkerEvaluator({})
    host = LocalHost(
        ModelConfig(main=MockProvider(["ok"])),
        RuntimeConfig(),
        archive_root=tmp_path / "archive",
        adapter_binder=lambda model_config, bundle: model_config,
    )
    tasks = [BaseTask(description=f"t{i}", max_steps=2, metadata={"task_id": f"t{i}"})
             for i in range(6)]
    bridge = StubBridge()
    driver = EvolutionDriver(
        host,
        evaluator,
        groups=make_task_groups(tasks[:3], key_fn=lambda t: "all"),
        evolve_tasks=tasks[3:5],
        gate_tasks=tasks[5:],
        quota=BudgetQuota(total_usd=5.0, max_actions=100),
        config=EvolutionConfig(max_rounds=1, planner="beam", probe_fidelity=Fidelity.FULL),
        training_bridge=bridge,
        proposer=None,  # the L3 action is the only candidate
    )
    report = await driver.evolve(cold_start=True)
    outcome = report.outcomes[0]
    assert outcome.applied and outcome.reason == "trained+probed"
    # the planner now sees a measured L3 value instead of a structural 0.0
    assert outcome.score_delta is not None
    assert outcome.score_half_width is not None
    assert any(split == SPLIT_EVOLVE for _, split in evaluator.calls)
    assert bridge.training_traces
    assert all(trace.split == SPLIT_EVOLVE for trace in bridge.training_traces)
    assert driver.gate_evidence
    assert all(trace.split == SPLIT_GATE for trace in driver.gate_evidence)
    assert all(trace.split == SPLIT_EVOLVE for trace in driver.evidence)


async def test_training_bridge_never_receives_gate_traces(tmp_path):
    evaluator = MarkerEvaluator({})
    bridge = StubBridge()
    driver, host = _driver(tmp_path, evaluator, None, max_rounds=1)
    host.adapter_binder = lambda model_config, bundle: model_config
    driver.training_bridge = bridge
    driver.evidence.append(EpisodeTrace(
        trace_id="held-out", task_id="gate-task", task_source="marker",
        split=SPLIT_GATE, score=1.0,
    ))
    await driver.evolve(cold_start=True)
    assert bridge.training_traces
    assert all(trace.split == SPLIT_EVOLVE for trace in bridge.training_traces)


# ── marginal-gain stop ───────────────────────────────────────────────────────

async def test_marginal_gain_stop_ends_search_cleanly(tmp_path):
    evaluator = MarkerEvaluator({MARKER_A: 0.3, MARKER_B: 0.2})
    # gain per usd: probe cost > 0 and delta positive → gain > 0; set the
    # floor above the best achievable rate to force the stop after round 1
    driver, _ = _driver(tmp_path, evaluator, SequenceProposer((MARKER_A, MARKER_B)),
                        max_rounds=4, probe_fidelity=Fidelity.FULL,
                        min_gain_per_usd=1e9)
    report = await driver.evolve(cold_start=True)
    assert report.exit_reason == "marginal_gain_below_floor"
    # round 1 executed; round 2 entered and stopped at the marginal-gain rule
    assert report.rounds == 2
    assert len(driver.outcomes) == 1
