"""Focused tests for the lightweight AIME 2026 adapter."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from .evaluator import AIMEEvaluator
from .evolution import AIMEBatchEvaluator
from .run_evolution_smoke import CheckedPromptProposer
from .runtime import make_aime_runtime
from .task import AIMETask, load_aime_tasks


def test_load_aime_tasks_from_pinned_jsonl(tmp_path):
    data_path = tmp_path / "aime-2026.jsonl"
    data_path.write_text(
        json.dumps(
            {
                "prompt": [{"role": "user", "content": "What is 2 + 2?"}],
                "label": "4",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    tasks = load_aime_tasks(data_path)

    assert len(tasks) == 1
    assert tasks[0].task_id == "aime:2026:01"
    assert tasks[0].answer == "4"
    assert tasks[0].metadata["task_source"] == "aime:2026"


def test_exact_integer_evaluation_and_extraction():
    evaluator = AIMEEvaluator()

    assert evaluator.extract_answer(["Work...\nFINAL ANSWER: \\boxed{042}"]) == "042"
    assert evaluator.evaluate_answer("042", "42").passed
    assert not evaluator.evaluate_answer("41", "42").passed


async def test_checked_prompt_is_a_valid_l1_candidate(tmp_path):
    from layerevo.core.model_config import ModelConfig
    from layerevo.evolution.host import LocalHost
    from tests.fixtures.mock_provider import MockProvider

    host = LocalHost(
        ModelConfig(main=MockProvider(["ok"])),
        make_aime_runtime(logs_dir=str(tmp_path)),
        archive_root=tmp_path / "archive",
    )
    root = host.snapshot()
    patch = (await CheckedPromptProposer().propose(root, host.capabilities().layers))[0]
    assert host.validate_patch(patch, root).ok
    child = host.apply_to_snapshot(root, patch)
    assert child.version != root.version


async def test_batch_evaluator_fails_fast_on_model_error():
    class FailedRuntime:
        async def run(self, task):
            return SimpleNamespace(exit_reason="error", error="bad request")

        async def cleanup(self):
            pass

    class FailedHost:
        def materialize(self, bundle):
            return None, SimpleNamespace(agentic=lambda config: FailedRuntime())

    evaluator = AIMEBatchEvaluator(FailedHost())
    task = AIMETask(problem_id=1, problem="What is 2+2?", answer="4")
    with pytest.raises(RuntimeError, match="AIME model run failed"):
        await evaluator.evaluate(SimpleNamespace(version="v", model_binding={}), [task])
