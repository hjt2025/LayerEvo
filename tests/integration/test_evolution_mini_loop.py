"""End-to-end mini evolution loop (Algorithm 1) with a scripted benchmark.

No model calls and no real benchmark: the evaluator fabricates EpisodeTraces
from the *content* of each bundle, so the test exercises the real driver,
planner, prober, gate, archive, and ledger wiring — including promotion of a
child whose config actually differs from the parent.
"""

from __future__ import annotations

import json

import pytest

from layerevo.core.model_config import ModelConfig
from layerevo.core.runtime import BaseTask, RuntimeConfig
from layerevo.evolution.bundle import AgentBundle
from layerevo.evolution.driver import EvolutionConfig, EvolutionDriver, MetaAgentProposer
from layerevo.evolution.evaluator import TaskGroup, make_task_groups
from layerevo.evolution.host import LocalHost
from layerevo.evolution.ledger import BudgetItem, BudgetQuota
from layerevo.evolution.patch import EvolutionPatch, PatchOutcome
from layerevo.evolution.profile import InitialProfile
from layerevo.evolution.trace import EpisodeTrace
from layerevo.evolution.types import ComponentRef, EvolutionLayer
from tests.fixtures.mock_provider import MockProvider

#: Marker the fake evaluator rewards: a processor added by the scripted patch.
MARKER = "layerevo.processors.control.loop_detection.LoopDetectionProcessor"
SECOND_MARKER = "layerevo.processors.control.token_budget.TokenBudgetProcessor"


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
        evolve_tasks=tasks[:3],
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
        evolve_tasks=tasks[:2],
        gate_tasks=tasks[2:],
        quota=BudgetQuota(total_usd=0.005, max_actions=1),
        config=EvolutionConfig(max_rounds=3),
        proposer=ScriptedProposer(),
    )
    report = await driver.evolve(cold_start=True)
    assert report.exit_reason == "budget_exceeded"
    assert report.ledger_snapshot["spent"]["usd"] > 0.005
    # nothing was promoted; the root stays deployable
    assert report.returned_version == report.root_version


async def test_mini_loop_reuses_historical_profile_without_rerunning_cold_start(tmp_path):
    evaluator = ScriptedEvaluator()
    host = LocalHost(ModelConfig(main=MockProvider(["ok"])), RuntimeConfig(),
                     archive_root=tmp_path / "archive")
    tasks = _tasks(6)
    profile = InitialProfile(
        root_version=host.snapshot().version,
        overall_mean=0.4,
        traces=(EpisodeTrace(
            trace_id="historical", task_id="webshop:0", task_source="mini",
            split="evolve", parent_version=host.snapshot().version, score=0.4,
        ),),
    )
    driver = EvolutionDriver(
        host, evaluator, groups=make_task_groups(tasks[:2], key_fn=lambda t: "all"),
        evolve_tasks=tasks[2:4], gate_tasks=tasks[4:],
        config=EvolutionConfig(max_rounds=1), proposer=ScriptedProposer(),
    )
    report = await driver.evolve(initial_profile=profile)
    assert report.profile is profile
    assert profile.traces[0] in driver.evidence
    assert len([call for call in evaluator.calls if call[1] == "evolve"]) == 2
    assert driver._version_scores[report.root_version] == 0.4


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
        evolve_tasks=tasks,
        gate_tasks=tasks,
        quota=BudgetQuota(total_usd=1.0),
        config=EvolutionConfig(max_rounds=2),
        proposer=None,  # no candidate source → no feasible actions
    )
    report = await driver.evolve(cold_start=True)
    assert report.exit_reason == "no_feasible_actions"
    assert report.rounds <= 2
    assert report.returned_version == report.root_version


async def test_meta_agent_proposal_applies_generated_runtime(tmp_path):
    class FakeMetaAgent:
        async def evolve(self, *, current_config, trajectories_dir, output_dir):
            output_dir.mkdir(parents=True, exist_ok=True)
            candidate = current_config.copy(
                processors=current_config.processors + [{"_target_": MARKER}]
            )
            path = output_dir / "candidate.yaml"
            candidate.to_yaml_file(path)
            return path

    host = LocalHost(
        ModelConfig(main=MockProvider(["ok"])), RuntimeConfig(),
        archive_root=tmp_path / "archive",
    )
    proposer = MetaAgentProposer(
        FakeMetaAgent(), trajectories_dir=tmp_path / "traces",
        scratch_root=tmp_path / "scratch",
    )
    parent = host.snapshot()
    patches = await proposer.propose(parent, host.capabilities().layers)
    assert len(patches) == 1
    assert patches[0].layer is EvolutionLayer.L2_ORGANIZATION
    assert host.validate_patch(patches[0], parent).ok
    child = host.apply_to_snapshot(parent, patches[0])
    assert child.version != parent.version
    assert MARKER in child.runtime_config_yaml


async def test_meta_agent_receives_new_evolve_feedback_without_gate_data(tmp_path):
    class FakeMetaAgent:
        def __init__(self):
            self.feedback = []

        async def evolve(self, *, current_config, trajectories_dir, output_dir):
            self.feedback.append(json.loads(
                (trajectories_dir / "EVOLUTION_FEEDBACK.json").read_text(encoding="utf-8")
            ))
            path = output_dir / "config.yaml"
            current_config.copy(
                processors=current_config.processors + [{"_target_": MARKER}]
            ).to_yaml_file(path)
            return path

    meta_agent = FakeMetaAgent()
    proposer = MetaAgentProposer(
        meta_agent, trajectories_dir=tmp_path / "original",
        scratch_root=tmp_path / "scratch",
    )
    host = LocalHost(ModelConfig(main=MockProvider(["ok"])), RuntimeConfig(),
                     archive_root=tmp_path / "archive")
    parent = host.snapshot()
    proposer.set_evolution_feedback([], [])
    await proposer.propose(parent, host.capabilities().layers)
    probe_trace = EpisodeTrace(
        trace_id="probe", task_id="evolve-task", task_source="mini",
        split="evolve", score=0.8, parent_version=parent.version,
    )
    gate_trace = EpisodeTrace(
        trace_id="gate", task_id="secret-gate-task", task_source="mini",
        split="gate", score=0.2,
    )
    outcome = PatchOutcome(
        patch=EvolutionPatch(hypothesis="fix tool choice"),
        score_delta=0.3, score_half_width=0.1, accepted=True,
    )
    proposer.set_evolution_feedback([probe_trace, gate_trace], [outcome])
    await proposer.propose(parent, host.capabilities().layers)
    assert meta_agent.feedback[0]["evolve_traces"] == []
    assert meta_agent.feedback[1]["evolve_traces"][0]["task_id"] == "evolve-task"
    assert len(meta_agent.feedback[1]["evolve_traces"]) == 1
    assert meta_agent.feedback[1]["candidate_outcomes"][0]["probe_delta"] == 0.3
    assert "accepted" not in meta_agent.feedback[1]["candidate_outcomes"][0]
    trace_file = tmp_path / "scratch" / "round2" / "trajectories" / "trace_0000.md"
    assert "evolve-task" in trace_file.read_text(encoding="utf-8")
    assert "secret-gate-task" not in trace_file.read_text(encoding="utf-8")


async def test_retained_lower_scoring_branch_can_improve_later(tmp_path):
    class DelayedEvaluator(ScriptedEvaluator):
        def __init__(self):
            super().__init__()
            self.gate_batches = []

        async def evaluate(self, bundle, tasks, *, split="evolve", seeds=None):
            if split == "gate":
                self.gate_batches.append(tuple(task.metadata["task_id"] for task in tasks))
            traces = await super().evaluate(bundle, tasks, split=split, seeds=seeds)
            first = MARKER in bundle.runtime_config_yaml
            second = SECOND_MARKER in bundle.runtime_config_yaml
            score = 0.9 if first and second else (0.3 if first else 0.6)
            for trace in traces:
                trace.score = score
            return traces

    class DelayedProposer:
        def __init__(self):
            self.feedback = []

        def set_evolution_feedback(self, traces, outcomes):
            self.feedback.append((list(traces), list(outcomes)))

        async def propose(self, bundle, layers, *, max_candidates=4):
            if SECOND_MARKER in bundle.runtime_config_yaml:
                return []
            marker = SECOND_MARKER if MARKER in bundle.runtime_config_yaml else MARKER
            return [EvolutionPatch(
                layer=EvolutionLayer.L2_ORGANIZATION,
                operator_family="processor_pipeline",
                targets=(ComponentRef(kind="processor_pipeline", key=marker),),
                diff={"processors": [{"action": "add", "_target_": marker}]},
            )]

    host = LocalHost(ModelConfig(main=MockProvider(["ok"])), RuntimeConfig(),
                     archive_root=tmp_path / "archive")
    tasks = _tasks(10)
    evaluator = DelayedEvaluator()
    proposer = DelayedProposer()
    driver = EvolutionDriver(
        host, evaluator,
        groups=[TaskGroup(group_id="all", tasks=tasks[:4])],
        evolve_tasks=tasks[4:6], gate_tasks=tasks[6:10],
        quota=BudgetQuota(total_usd=5.0, max_actions=40),
        config=EvolutionConfig(max_rounds=2, search_depth=2, gate_tasks=2,
                               max_gate_checks=2),
        proposer=proposer,
    )
    report = await driver.evolve()
    assert len(report.outcomes) == 2
    assert report.outcomes[0].accepted is False
    assert report.outcomes[1].accepted is True
    assert MARKER in host.archive.get(report.returned_version).runtime_config_yaml
    assert SECOND_MARKER in host.archive.get(report.returned_version).runtime_config_yaml
    assert len(report.lineage["chain"]) == 3
    assert driver._version_scores[report.root_version] == 0.6
    assert driver._version_scores[report.outcomes[0].child_version] == 0.3
    assert driver._version_scores[report.outcomes[1].child_version] == pytest.approx(0.9)
    assert len(proposer.feedback) == 2
    assert len(proposer.feedback[1][1]) == 1
    assert all(trace.split == "evolve" for trace in proposer.feedback[1][0])
    assert evaluator.gate_batches == [("t6", "t7"), ("t6", "t7"),
                                      ("t8", "t9"), ("t8", "t9")]
