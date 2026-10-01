from benchmarks.locomo.score_official import official_qa_f1


def test_multi_hop_scores_each_gold_subanswer():
    row = {"category": "multi_hop_qa", "gold": "Paris, Rome",
           "prediction": "Rome, Paris"}
    assert official_qa_f1(row) == 1.0


def test_open_domain_uses_first_semicolon_answer():
    row = {"category": "open_domain_qa", "gold": "New York; NYC",
           "prediction": "New York"}
    assert official_qa_f1(row) == 1.0
