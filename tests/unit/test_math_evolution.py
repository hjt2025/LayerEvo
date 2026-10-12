import json
from types import SimpleNamespace

import pytest

from recipe.math_evolution.tasks import IntegerMathEvaluator, load_tasks, output_token_budget


def test_output_budget_reserves_room_for_the_prompt():
    assert output_token_budget(32768, 32768, 247) == 32489
    assert output_token_budget(8192, 32768, 247) == 8192
    assert output_token_budget(64000, 64000, 247) == 32489
    with pytest.raises(ValueError, match="context window"):
        output_token_budget(32768, 32768, 32768)


def test_training_and_test_loading_keep_labels_out_of_description(tmp_path):
    for dataset, filename, prompt, split in (
        ("dapo", "dapo-math-17k.jsonl", "Solve the training problem", "evolve"),
        ("aime2025", "aime-2025.jsonl", [{"role": "user", "content": "Solve the test problem"}], "test"),
    ):
        (tmp_path / filename).write_text(json.dumps({"prompt": prompt, "label": 731}) + "\n")
        task, = load_tasks(dataset, tmp_path)
        assert task.label == "731"
        assert "731" not in task.description
        assert task.metadata["split"] == split
        assert task.metadata["task_id"].startswith(dataset + ":")


@pytest.mark.parametrize("output, expected", [
    ("An intermediate calculation gives 42", ""),
    ("FINAL ANSWER: 0042", "0042"),
    ("FINAL ANSWER: 42.", "42"),
    (r"Answer: 7 then \boxed{1234}", "1234"),
    ("FINAL ANSWER: -2", "-2"),
    ("FINAL ANSWER: 42.5", ""),
    ("FINAL ANSWER: 42/7", ""),
])
def test_only_declared_integer_answers_are_scored(output, expected):
    assert IntegerMathEvaluator.extract_answer(output) == expected


async def test_truncated_correct_answer_is_not_a_success():
    evaluator = IntegerMathEvaluator("42")
    result = await evaluator.evaluate(SimpleNamespace(
        final_output="FINAL ANSWER: 42", exit_reason="budget_exceeded"))
    assert not result.passed
    result = await evaluator.evaluate(SimpleNamespace(
        final_output="FINAL ANSWER: 042", exit_reason="done"))
    assert result.passed
