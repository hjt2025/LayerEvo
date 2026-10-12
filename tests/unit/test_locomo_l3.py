import json

import pytest

from benchmarks.locomo.train_lora import make_examples, tokenize_example
from benchmarks.locomo.evolve import _analyse, _edit, _route


def test_l3_examples_reject_questions_outside_evolution_split(tmp_path):
    roll = tmp_path / "roll.jsonl"
    row = {"question_id": "conv-1:0", "question": "Where?", "gold": "Paris",
           "memory_excerpt": "They visited Paris."}
    roll.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside the evolution split"):
        make_examples(roll, allowed_question_ids={"conv-2:0"})
    examples = make_examples(roll, allowed_question_ids={"conv-1:0"})
    assert examples[0]["answer"] == "Paris"
    assert "Where?" in examples[0]["user"]


def test_l3_loss_masks_prompt_and_retains_answer():
    class Tokens:
        def __init__(self, ids):
            self.input_ids = ids

    class Tokenizer:
        def apply_chat_template(self, messages, **_kwargs):
            ids = [ord(char) for message in messages for char in message["content"]]
            return Tokens(ids)

    example = {"system": "S", "memory": "a" * 100, "question": "Q?", "answer": "A"}
    record = tokenize_example(Tokenizer(), example, max_length=80)
    assert record is not None
    assert record["labels"][-1] == ord("A")
    assert all(token == -100 for token in record["labels"][:-1])
    assert len(record["input_ids"]) <= 80


def test_l3_is_available_only_when_trainer_is_configured(tmp_path):
    class Reflector:
        def _ask_json(self, _prompt):
            class Response:
                usage = None
            return {"layer": "L3", "rationale": "answerer needs adaptation"}, "{}", Response()

    assert _route(Reflector(), [], [], tmp_path / "enabled.json", l3_enabled=True) == "L3"
    with pytest.raises(RuntimeError, match="no valid layer"):
        _route(Reflector(), [], [], tmp_path / "disabled.json", l3_enabled=False)


def test_l1_edit_retries_invalid_model_patch(tmp_path):
    class Reflector:
        calls = 0

        def _ask_json(self, _prompt):
            self.calls += 1
            payload = ({"patch": {}, "evidence_task_ids": ["sample:1"]} if self.calls == 1
                       else {"patch": {"instruction": "Check speaker and date."},
                             "hypothesis": "reduce attribution errors",
                             "evidence_task_ids": ["sample:1"]})

            class Response:
                usage = None
            return payload, json.dumps(payload), Response()

    reflector = Reflector()
    output = tmp_path / "edit.json"
    rules = _edit(reflector, [{"task_id": "sample:1", "score": 0.0}], [], "L1", output)
    assert reflector.calls == 2
    assert rules[0]["patch"]["instruction"] == "Check speaker and date."
    assert output.with_suffix(".attempts.json").exists()


def test_trajectory_analysis_retries_malformed_json(tmp_path):
    class Reflector:
        calls = 0

        def _ask_json(self, _prompt):
            self.calls += 1
            if self.calls == 1:
                raise ValueError("malformed JSON")

            class Response:
                usage = None
            return {"outcome": "fail", "failure_cause": "missed fact"}, "{}", Response()

    row = {"question_id": "sample:2", "sample_id": "sample", "question": "Where?",
           "gold": "Paris", "prediction": "London", "score": 0.0, "memory_excerpt": "Paris"}
    reflector = Reflector()
    result = _analyse(reflector, row, tmp_path)
    assert result["failure_cause"] == "missed fact"
    assert reflector.calls == 2
    assert (tmp_path / "analysis/sample:2.attempts.json").exists()
