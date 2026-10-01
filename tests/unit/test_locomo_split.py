from benchmarks.locomo.split_questions import split_questions
from benchmarks.locomo.task import LoCoMoSample


def test_question_split_keeps_duplicate_wording_together():
    questions = [
        {"question": f"Question {i // 2}" if i < 24 else f"Question {i}",
         "answer": str(i), "category": (i % 4) + 1}
        for i in range(1540)
    ]
    rows = [{"sample_id": "conv-test", "conversation": {}, "qa": questions}]
    train, heldout, manifest = split_questions(rows, seed=2026)
    assert manifest["train_count"] == 154
    assert sum(len(row["qa"]) for row in train) == 154
    assert sum(len(row["qa"]) for row in heldout) == 1386
    assert not {q["question"] for row in train for q in row["qa"]} & {
        q["question"] for row in heldout for q in row["qa"]
    }
    assert len({q["_source_index"] for row in train + heldout for q in row["qa"]}) == 1540


def test_official_category_mapping():
    row = {"sample_id": "conv-test", "conversation": {},
           "qa": [{"question": str(i), "answer": "x", "category": i} for i in range(1, 6)]}
    sample = LoCoMoSample.from_json_row(row)
    assert [qa.category for qa in sample.qa_pairs] == [
        "multi_hop_qa", "temporal_reasoning", "open_domain_qa",
        "single_hop_qa", "adversarial_qa",
    ]
    assert [qa.question_id for qa in sample.qa_pairs] == [f"conv-test:{i}" for i in range(5)]
