"""Focused tests for the lightweight AIME 2026 adapter."""

from __future__ import annotations

import json

from .evaluator import AIMEEvaluator
from .task import load_aime_tasks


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
