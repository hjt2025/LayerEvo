import json

import pytest

from benchmarks.spreadsheetbench.build_sft import (
    load_evolution_roll,
    repaired_example,
    successful_example,
    successful_turn_examples,
)
from benchmarks.spreadsheetbench.train_lora import tokenize_record
from benchmarks.spreadsheetbench.merge_sft import merge_examples
from benchmarks.spreadsheetbench.normalize_sft import normalize_example, normalize_examples


def _conversation(task_id):
    return {"id": task_id, "conversation": [
        "Task and output_path", "```python\nprint('explore')\n```", "observed cells",
        "```python\nprint('finish')\n```", "workbook written",
    ]}


def test_only_complete_evolution_roll_is_accepted(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"evolve": ["a", "b"], "test": ["c"], "test_cases": 1}))
    conversations = tmp_path / "conversations.jsonl"
    conversations.write_text("\n".join(json.dumps(_conversation(task_id)) for task_id in ("a", "b")) + "\n")
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_text(json.dumps([
        {"id": "a", "hard_restriction": 1, "test_case_results": [1]},
        {"id": "b", "hard_restriction": 0, "test_case_results": [0]},
    ]))
    rows, scores = load_evolution_roll(conversations, evaluation, split)
    assert [row["id"] for row in rows] == ["a", "b"]
    assert successful_example(rows[0], scores["a"], source_run="roll")["completion"].startswith("```python")
    assert successful_example(rows[1], scores["b"], source_run="roll") is None
    conversations.write_text(conversations.read_text() + json.dumps(_conversation("c")) + "\n")
    with pytest.raises(ValueError, match="outside evolution split"):
        load_evolution_roll(conversations, evaluation, split)


def test_only_declared_unusable_tasks_may_be_missing(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"evolve": ["a", "b"], "test": ["c"], "test_cases": 1}))
    conversations = tmp_path / "conversations.jsonl"
    conversations.write_text(json.dumps(_conversation("a")) + "\n")
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_text(json.dumps([
        {"id": "a", "hard_restriction": 1, "test_case_results": [1]},
    ]))
    with pytest.raises(ValueError, match="incomplete"):
        load_evolution_roll(conversations, evaluation, split)
    rows, scores = load_evolution_roll(conversations, evaluation, split,
                                       allowed_missing={"b"})
    assert [row["id"] for row in rows] == ["a"]
    assert set(scores) == {"a"}
    evaluation.write_text(json.dumps([
        {"id": "a", "hard_restriction": 1, "test_case_results": [1]},
        {"id": "b", "hard_restriction": 0, "test_case_results": [0]},
    ]))
    _, scores = load_evolution_roll(conversations, evaluation, split,
                                    allowed_missing={"b"})
    assert set(scores) == {"a"}


def test_only_verified_reflection_enters_training():
    row = _conversation("a")
    assert repaired_example(row, "print('fixed')", {"passed": False}, model="reflector", attempt=1) is None
    example = repaired_example(row, "print('fixed')", {"passed": True, "feedback": "passed"},
                               model="reflector", attempt=2)
    assert example["source"] == "reflected_environment_pass"
    assert example["prompt_messages"] == [{"role": "user", "content": "Task and output_path"}]
    assert example["completion"] == "```python\nprint('fixed')\n```"


def test_trainer_masks_prompt_and_rejects_unverified_records():
    class TemplateTokenizer:
        def apply_chat_template(self, messages, *, add_generation_prompt, **_):
            prefix = [1, 2, 3]
            return prefix if add_generation_prompt else prefix + [4, 5]

    row = repaired_example(_conversation("a"), "print('fixed')",
                           {"passed": True, "feedback": "passed"},
                           model="reflector", attempt=1)
    record = tokenize_record(TemplateTokenizer(), row, 5)
    assert record["labels"] == [-100, -100, -100, 4, 5]
    assert tokenize_record(TemplateTokenizer(), row, 4) is None
    row["verification"]["test_case_results"] = [0]
    with pytest.raises(ValueError, match="unverified"):
        tokenize_record(TemplateTokenizer(), row, 5)


def test_successful_trajectory_supervises_only_executable_nonerror_actions():
    row = {"id": "a", "conversation": [
        "Task", "```python\nprint('inspect')\n```", "cells found",
        "```python\nraise ValueError('failed')\n```", "Traceback: ValueError: failed",
        "```python\nprint('save')\n```", "workbook written",
    ]}
    score = {"hard_restriction": 1, "test_case_results": [1]}
    examples = successful_turn_examples(row, score, source_run="roll")
    assert [item["example_id"] for item in examples] == ["a:turn_1", "a:turn_3"]
    assert examples[0]["source"] == "environment_pass_intermediate"
    assert examples[0]["prompt_messages"] == [{"role": "user", "content": "Task"}]
    assert examples[-1]["source"] == "environment_pass"
    assert len(examples[-1]["prompt_messages"]) == 5


@pytest.mark.parametrize("run_prefix", ["q-exp11b-l3-e", "q-l3only-cumulative-e"])
def test_merge_deduplicates_rollout_paths_and_keeps_distinct_targets(tmp_path, run_prefix):
    rows = []
    for epoch, code in ((1, "print(1)"), (2, "print(1)"), (2, "print(2)")):
        row = repaired_example(_conversation("a"), code,
                               {"passed": True, "feedback": "passed"}, model="qwen", attempt=1)
        row["prompt_messages"][0]["content"] = f"output: multi_react_exec_{run_prefix}{epoch}-evolve"
        rows.append(row)
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    merged, total = merge_examples([path], {"a"}, {"b"})
    assert total == 3 and len(merged) == 2
    assert len(merged[0]["merged_from"]) == 2
    assert merged[0]["prompt_messages"] == rows[0]["prompt_messages"]
    assert merged[0]["example_id"] != merged[1]["example_id"]
    with pytest.raises(ValueError, match="outside evolution split"):
        merge_examples([path], {"a"}, {"a"})


def test_teacher_protocol_normalization_preserves_code_and_feedback():
    dsml = '<｜｜DSML｜｜ parameter name="code" string="true">print(1)</｜｜DSML｜｜ parameter>'
    row = {"task_id": "a", "example_id": "a:turn_2", "completion": dsml,
           "prompt_messages": [{"role": "user", "content": "Task"},
                               {"role": "assistant", "content": dsml},
                               {"role": "user", "content": "1"}],
           "verification": {"hard_restriction": 1, "test_case_results": [1]}}
    normalized = normalize_example(row)
    assert normalized['completion'] == '```python\nprint(1)\n```'
    assert normalized['prompt_messages'][1]['content'] == normalized['completion']
    assert normalized['prompt_messages'][2] == row['prompt_messages'][2]
    assert row['completion'] == dsml


def test_invalid_final_target_excludes_its_whole_trajectory():
    valid = repaired_example(_conversation('a'), 'print(1)', {'passed': True, 'feedback': 'ok'},
                             model='qwen', attempt=1)
    intermediate = {**valid, 'source': 'environment_pass_intermediate'}
    invalid = {**valid, 'source': 'environment_pass', 'completion': 'This is prose, not Python.'}
    other = {**valid, 'task_id': 'b'}
    rows, errors, excluded = normalize_examples([intermediate, invalid, other], skip_invalid=True)
    assert [row['task_id'] for row in rows] == ['b']
    assert len(errors) == 1 and excluded == ['a']
    with pytest.raises(SyntaxError):
        normalize_examples([invalid])
