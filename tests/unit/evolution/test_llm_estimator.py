"""LLMValueEstimator — prompt content, parsing, fallback, cache, wiring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from layerevo.core.model_config import ModelConfig
from layerevo.core.runtime import BaseTask, RuntimeConfig
from layerevo.evolution.bundle import AgentBundle
from layerevo.evolution.driver import EvolutionConfig, EvolutionDriver
from layerevo.evolution.evaluator import make_task_groups
from layerevo.evolution.host import LocalHost
from layerevo.evolution.ledger import BudgetItem, BudgetQuota
from layerevo.evolution.llm_estimator import LLMValueEstimator, _parse_delta
from layerevo.evolution.patch import EvolutionPatch
from layerevo.evolution.planner import BeamPlanner, MacroAction, SearchNode
from layerevo.evolution.profile import GroupProfile, InitialProfile
from layerevo.evolution.trace import EpisodeTrace
from layerevo.evolution.types import ComponentRef, EvolutionLayer
from tests.fixtures.mock_provider import MockProvider

MARKER = "layerevo.processors.control.loop_detection.LoopDetectionProcessor"


def _fake_client(replies):
    """OpenAI-shaped client returning canned message contents in order."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        text = replies.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def _node(features=None):
    profile = InitialProfile(
        root_version="v0",
        groups={
            "cheap": GroupProfile(group_id="cheap", n_runs=4, mean_score=0.8, ci_half_width=0.05),
            "hard": GroupProfile(group_id="hard", n_runs=4, mean_score=0.2, ci_half_width=0.1,
                                 stable_failures=("t1", "t2")),
        },
        overall_mean=0.5,
    )
    return SearchNode(
        bundle=SimpleNamespace(version="v0"),
        remaining_usd=3.5,
        best_score=0.5,
        profile=profile,
        features=features or {},
    )


def _action(layer=EvolutionLayer.L2_ORGANIZATION, family="processor_pipeline", hypothesis="h"):
    patch = EvolutionPatch(
        layer=layer,
        operator_family=family,
        hypothesis=hypothesis,
        diff={"changeset": {"processors_added": [{"x": 1}], "hypothesis": hypothesis}},
    )
    return MacroAction(kind="evolve", layer=layer, operator_family=family, patch=patch)


# ── parsing ──────────────────────────────────────────────────────────────────

def test_parse_plain_and_fenced_json():
    assert _parse_delta('{"expected_delta": 0.12, "confidence": 0.5}') == 0.12
    assert _parse_delta('```json\n{"expected_delta": -0.05}\n```') == -0.05
    assert _parse_delta('noise {"expected_delta": 0.2} more noise') == 0.2


def test_parse_rejects_garbage_and_clamps():
    assert _parse_delta("") is None
    assert _parse_delta("I think it is good") is None
    assert _parse_delta('{"expected_delta": "high"}') is None
    assert _parse_delta('{"expected_delta": 9.0}') is None
    assert _parse_delta('{"expected_delta": -9.0}') is None
    assert _parse_delta('{"expected_delta": 0.1, "confidence": 1.1}') is None


# ── estimate: happy path, prompt, fallback, cache ────────────────────────────

def test_estimate_parses_reply_and_builds_informative_prompt():
    client, calls = _fake_client(['{"expected_delta": 0.12, "confidence": 0.6}'])
    est = LLMValueEstimator(client=client)
    value = est.estimate(_node(), _action(hypothesis="relax the loop guard"))
    # confidence shrinks the judge's raw 0.12 estimate toward the small
    # paired-delta prior (0.024 for L2): .6*.12 + .4*.024 = .0816.
    assert value == pytest.approx(0.0816)
    assert len(calls) == 1
    prompt = calls[0]["messages"][1]["content"]
    assert "relax the loop guard" in prompt
    assert "processor_pipeline" in prompt
    assert "hard: 0.200 ±0.100" in prompt       # weakest group with CI
    assert "stable failures: 2" in prompt
    assert "remaining budget (USD): 3.50" in prompt
    # thinking disabled for local Qwen3.5 vLLM
    assert calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert est.stats["prompt_tokens"] == 100


def test_estimate_renders_evidence_summary():
    client, calls = _fake_client(['{"expected_delta": 0.0}'])
    est = LLMValueEstimator(client=client)
    features = {"evidence_summary": {"L2/processor_pipeline": {"n": 2, "mean_delta": -0.03}}}
    est.estimate(_node(features=features), _action())
    prompt = calls[0]["messages"][1]["content"]
    assert "L2/processor_pipeline: n=2, mean paired delta=-0.030" in prompt


def test_estimate_falls_back_to_prior_on_garbage_and_errors():
    client, calls = _fake_client(["not json at all"])
    est = LLMValueEstimator(client=client)
    node = _node()
    # fallback uses the same paired-delta scale as the LLM and Probe scores.
    expected = 0.03 * 0.8 * (1.0 / (1.0 + node.depth))
    assert est.estimate(node, _action()) == expected
    assert est.stats["errors"] == 1

    def boom(**kwargs):
        raise TimeoutError("endpoint down")

    est2 = LLMValueEstimator(client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=boom))))
    assert est2.estimate(node, _action()) == expected
    assert est2.stats["errors"] == 1


def test_estimate_uses_cache_for_identical_state_and_action():
    client, calls = _fake_client(['{"expected_delta": 0.1}'])
    est = LLMValueEstimator(client=client)
    node, action = _node(), _action()
    # omitted confidence defaults to 0.5 and is shrunk toward the L2 prior.
    assert est.estimate(node, action) == 0.062
    assert est.estimate(node, action) == 0.062
    assert len(calls) == 1
    assert est.stats["cache_hits"] == 1


def test_new_state_or_action_bypasses_cache():
    client, calls = _fake_client(['{"expected_delta": 0.1}', '{"expected_delta": 0.2}'])
    est = LLMValueEstimator(client=client)
    assert est.estimate(_node(), _action()) == 0.062
    # different evidence summary → different prompt → fresh call
    features = {"evidence_summary": {"L2/processor_pipeline": {"n": 1, "mean_delta": -0.03}}}
    # Matching empirical evidence is the fallback target: .5*.2 + .5*.(-.03).
    assert est.estimate(_node(features=features), _action()) == pytest.approx(0.085)
    assert len(calls) == 2


def test_charges_ledger_tokens():
    from layerevo.evolution.ledger import BudgetLedger

    client, _ = _fake_client(['{"expected_delta": 0.1}'])
    ledger = BudgetLedger(quota=BudgetQuota())
    est = LLMValueEstimator(client=client, ledger=ledger)
    est.estimate(_node(), _action())
    assert ledger.spent.input_tokens == 100
    assert ledger.spent.output_tokens == 20


# ── planner + driver wiring ──────────────────────────────────────────────────

async def test_awarm_populates_cache_used_by_beam_ranking():
    client, calls = _fake_client([
        '{"expected_delta": 0.01, "confidence": 1.0}',
        '{"expected_delta": 0.2, "confidence": 1.0}',
    ])
    est = LLMValueEstimator(client=client)
    node = _node()
    weak = _action(layer=EvolutionLayer.L1_COMPONENT, family="prompt_revision", hypothesis="weak")
    strong = _action(layer=EvolutionLayer.L2_ORGANIZATION, hypothesis="strong")
    await est.awarm(node, [weak, strong])
    assert len(calls) == 2
    ranked = BeamPlanner(beam_width=2, estimator=est).select(node, {node.bundle.version: [weak, strong]})
    assert ranked[0][1] is strong        # 0.2 beats 0.01 despite the L1 layer prior
    assert est.stats["cache_hits"] >= 1  # ranking hit the warmed cache, no new calls


class _StubEvaluator:
    name = "stub"

    async def evaluate(self, bundle, tasks, *, split="evolve", seeds=None):
        return [
            EpisodeTrace(
                trace_id=f"{bundle.version[:8]}-{split}-{i}",
                task_id=str(i),
                task_source="stub",
                split=split,
                parent_version=bundle.version,
                score=0.5,
                passed=True,
                exit_reason="done",
                cost=BudgetItem(usd=0.01),
                seed=seeds[i] if seeds else None,
            )
            for i in range(len(tasks))
        ]


class _StubProposer:
    async def propose(self, bundle, layers, *, max_candidates=4):
        if MARKER in bundle.runtime_config_yaml:
            return []
        return [
            EvolutionPatch(
                layer=EvolutionLayer.L2_ORGANIZATION,
                operator_family="processor_pipeline",
                targets=(ComponentRef(kind="processor_pipeline", key="loop_detection"),),
                diff={"processors": [{"action": "add", "_target_": MARKER}]},
                hypothesis="loop detection should cut wasted steps",
            )
        ]


async def test_driver_wires_estimator_into_planner_and_feeds_evidence(tmp_path):
    client, calls = _fake_client(['{"expected_delta": 0.15}'] * 8)
    est = LLMValueEstimator(client=client)
    host = LocalHost(
        ModelConfig(main=MockProvider(["ok"])),
        RuntimeConfig(),
        archive_root=tmp_path / "archive",
    )
    tasks = [BaseTask(description=f"t{i}", max_steps=2, metadata={"task_id": f"t{i}"}) for i in range(6)]
    driver = EvolutionDriver(
        host,
        _StubEvaluator(),
        groups=make_task_groups(tasks, key_fn=lambda t: "all"),
        evolve_tasks=tasks[:3],
        gate_tasks=tasks[3:],
        quota=BudgetQuota(total_usd=5.0, max_actions=60),
        config=EvolutionConfig(max_rounds=2, planner="beam", beam_width=2),
        proposer=_StubProposer(),
        value_estimator=est,
    )
    await driver.evolve(cold_start=True)
    # the estimator was actually consulted during selection
    assert len(calls) >= 1
    prompt = calls[0]["messages"][1]["content"]
    assert "hypothesis: loop detection should cut wasted steps" in prompt
    # after round 1 the driver feeds measured deltas back into the Q̂ prompt
    if len(calls) >= 2:
        assert "L2/processor_pipeline: n=1" in calls[1]["messages"][1]["content"]
    # The driver owns the authoritative ledger, including judge-model calls.
    assert driver.ledger.spent.input_tokens == 100 * len(calls)
    assert driver.ledger.spent.output_tokens == 20 * len(calls)
