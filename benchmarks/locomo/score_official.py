"""Apply the official LoCoMo QA F1 convention to saved category 1-4 predictions."""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter, defaultdict
from pathlib import Path

from nltk.stem import PorterStemmer


_STEMMER = PorterStemmer()


def _tokens(value: str) -> list[str]:
    text = str(value).lower().translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the|and)\b", " ", text)
    return [_STEMMER.stem(word) for word in text.split()]


def _f1(prediction: str, gold: str) -> float:
    a, b = _tokens(prediction), _tokens(gold)
    common = sum((Counter(a) & Counter(b)).values())
    if not common:
        return 0.0
    precision, recall = common / len(a), common / len(b)
    return 2 * precision * recall / (precision + recall)


def official_qa_f1(row: dict) -> float:
    category = row["category"]
    gold, prediction = str(row["gold"]), str(row["prediction"])
    if category == "multi_hop_qa":
        parts = [part.strip() for part in prediction.split(",")]
        answers = [part.strip() for part in gold.split(",")]
        return sum(max(_f1(part, answer) for part in parts) for answer in answers) / len(answers)
    if category == "open_domain_qa":
        gold = gold.split(";")[0].strip()
    if category not in ("single_hop_qa", "temporal_reasoning", "open_domain_qa"):
        raise ValueError(f"category {category!r} is outside the 1,540-question protocol")
    return _f1(prediction, gold)


def _summarize(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 1386 or len({row["question_id"] for row in rows}) != 1386:
        raise ValueError(f"expected 1,386 unique predictions in {path}")
    scores: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        scores[row["category"]].append(official_qa_f1(row))
    return {"questions": len(rows),
            "official_qa_f1": sum(sum(values) for values in scores.values()) / len(rows),
            "by_category": {cat: {"questions": len(values), "official_qa_f1": sum(values) / len(values)}
                            for cat, values in sorted(scores.items())}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    result = {name: _summarize(args.result_dir / f"{name}.jsonl") for name in ("baseline", "evolved")}
    result["delta"] = result["evolved"]["official_qa_f1"] - result["baseline"]["official_qa_f1"]
    target = args.result_dir / "official_score.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
