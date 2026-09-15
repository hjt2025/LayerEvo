"""End-to-end mini evolution loop (Algorithm 1) with a scripted benchmark.

No model calls and no real benchmark: the evaluator fabricates EpisodeTraces
from the *content* of each bundle, so the test exercises the real driver,
planner, prober, gate, archive, and ledger wiring — including promotion of a
child whose config actually differs from the parent.
"""

from __future__ import annotations

import pytest

from layerevo.core.model_config import ModelConfig
from layerevo.core.runtime import BaseTask, RuntimeConfig
from layerevo.evolution.bundle import AgentBundle
from layerevo.evolution.driver import EvolutionConfig, EvolutionDriver
from layerevo.evolution.evaluator import TaskGroup, make_task_groups
from layerevo.evolution.host import LocalHost
from layerevo.evolution.ledger import BudgetItem, BudgetQuota
from layerevo.evolution.patch import EvolutionPatch
from layerevo.evolution.trace import EpisodeTrace
from layerevo.evolution.types import ComponentRef, EvolutionLayer
from tests.fixtures.mock_provider import MockProvider

#: Marker the fake evaluator rewards: a processor added by the scripted patch.
MARKER = "layerevo.processors.control.loop_detection.LoopDetectionProcessor"


class ScriptedEvaluator:
    """Score = 0.25 for the base config, 0.75 once the marker processor is present."""

    name = "scripted"

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    async def evaluate(self, bundle, tasks, *, split="evolve", seeds=None):
        self.calls.append((bundle.version, split))
        improved = MARKER in bundle.runtime_config_yaml
        base = 0.75 if improved else 0.25
        return [
            EpisodeTrace(
                trace_id=f"{bundle.version[:8]}-{split}-{i}",
                task_id=str(i),
                task_source="mini",
                split=split,
                parent_version=bundle.version,
                score=min(1.0, base + 0.02 * (i % 2)),
                passed=False,
                exit_reason="done",
                cost=BudgetItem(input_tokens=100, output_tokens=50, usd=0.01),
                seed=seeds[i] if seeds else None,
            )
            for i in range(len(tasks))
        ]


class ScriptedProposer:
    """Always proposes one L2 patch: add the marker processor."""

    def __init__(self):
        self.calls = 0

    async def propose(self, bundle, layers, *, max_candidates=4):
        self.calls += 1
        if MARKER in bundle.runtime_config_yaml:
            return []  # nothing more to propose once improved
        return [
            EvolutionPatch(
                layer=EvolutionLayer.L2_ORGANIZATION,
                operator_family="processor_pipeline",
                targets=(ComponentRef(kind="processor_pipeline", key="loop_detection"),),
                diff={"processors": [{"action": "add", "_target_": MARKER}]},
                hypothesis="loop detection should cut wasted steps",
            )
        ]


def _tasks(n: int) -> list[BaseTask]:
    return [BaseTask(description=f"t{i}", max_steps=2, metadata={"task_id": f"t{i}"}) for i in range(n)]


async def test_mini_loop_promotes_improved_child(tmp_path):
    evaluator = ScriptedEvaluator()
    host = LocalHost(
        ModelConfig(main=MockProvider(["ok"])),
        RuntimeConfig(),
        archive_root=tmp_path / "archive",
    )
    tasks = _tasks(6)
    groups = make_task_groups(tasks, key_fn=lambda t: "all")
    driver = EvolutionDriver(
        host,
        evaluator,
        groups=groups,
        select_tasks=tasks[:3],
        gate_tasks=tasks[3:],
        quota=BudgetQuota(total_usd=5.0, max_actions=40),
        config=EvolutionConfig(max_rounds=4, planner="beam", beam_width=2),
        proposer=ScriptedProposer(),
    )

    report = await driver.evolve(cold_start=True)

    # the improved child was created, gated, and promoted
    assert report.exit_reason in ("done", "no_feasible_actions", "budget_exceeded")
    assert report.returned_version != report.root_version, "improved child should win"
    assert MARKER in host.archive.get(report.returned_version).runtime_config_yaml
    # promotion was recorded in the archive
    assert report.returned_version in host.archive.deployable_versions()
    # every evaluation was paid for through the ledger
    assert report.ledger_snapshot["spent"]["usd"] > 0
    assert report.ledger_snapshot["spent"]["usd"] <= 5.0
    # the lineage chain reaches back to the root snapshot
    chain_versions = [n["version"] for n in report.lineage["chain"]]
    assert report.root_version in chain_versions


async def test_mini_loop_respects_budget(tmp_path):
    evaluator = ScriptedEvaluator()
    host = LocalHost(
        ModelConfig(main=MockProvider(["ok"])),
        RuntimeConfig(),
        archive_root=tmp_path / "archive",
    )
    tasks = _tasks(4)
    groups = make_task_groups(tasks, key_fn=lambda t: "all")
    # a budget that cannot even cover the cold start
    driver = EvolutionDriver(
        host,
        evaluator,
        groups=groups,
        select_tasks=tasks[:2],
        gate_tasks=tasks[2:],
        quota=BudgetQuota(total_usd=0.005, max_actions=1),
        config=EvolutionConfig(max_rounds=3),
        proposer=ScriptedProposer(),
    )
    report = await driver.evolve(cold_start=True)
    assert report.ledger_snapshot["spent"]["usd"] <= 0.005 + 1e-9
    # nothing was promoted; the root stays deployable
    assert report.returned_version == report.root_version


async def test_mini_loop_without_proposer_stops_cleanly(tmp_path):
    evaluator = ScriptedEvaluator()
    host = LocalHost(
        ModelConfig(main=MockProvider(["ok"])),
        RuntimeConfig(),
        archive_root=tmp_path / "archive",
    )
    tasks = _tasks(2)
    groups = make_task_groups(tasks, key_fn=lambda t: "all")
    driver = EvolutionDriver(
        host,
        evaluator,
        groups=groups,
        select_tasks=tasks,
        gate_tasks=tasks,
        quota=BudgetQuota(total_usd=1.0),
        config=EvolutionConfig(max_rounds=2),
        proposer=None,  # no candidate source → no feasible actions
    )
    report = await driver.evolve(cold_start=True)
    assert report.exit_reason == "no_feasible_actions"
    assert report.rounds <= 2
    assert report.returned_version == report.root_version