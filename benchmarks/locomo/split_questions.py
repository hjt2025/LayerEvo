"""Create a fixed question-level LoCoMo evolution/test split.

The 1,540-question protocol uses categories 1-4 of the official locomo10.json.
Conversation histories are shared inputs, but QA annotations are written to
disjoint files so the evolution process never opens held-out answers.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


def split_questions(rows: list[dict], seed: int = 2026) -> tuple[list[dict], list[dict], dict]:
    eligible = [
        (str(row["sample_id"]), index)
        for row in rows
        for index, qa in enumerate(row["qa"])
        if qa.get("category") in (1, 2, 3, 4)
    ]
    if len(eligible) != 1540 or len(set(eligible)) != 1540:
        raise ValueError(f"expected 1,540 unique category 1-4 questions, found {len(eligible)}")
    groups: dict[tuple[str, str], list[tuple[str, int]]] = {}
    for row in rows:
        for index, qa in enumerate(row["qa"]):
            if qa.get("category") in (1, 2, 3, 4):
                groups.setdefault((str(row["sample_id"]), qa["question"]), []).append(
                    (str(row["sample_id"]), index)
                )
    shuffled = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    selected: set[tuple[str, int]] = set()
    for group in shuffled:
        if len(selected) + len(group) <= 154:
            selected.update(group)
        if len(selected) == 154:
            break
    if len(selected) != 154:
        raise ValueError("could not make a 154-question split without separating duplicate questions")
    train, test = [], []
    counts = {"train": Counter(), "test": Counter()}
    for row in rows:
        for name, target in (("train", train), ("test", test)):
            retained = []
            for index, qa in enumerate(row["qa"]):
                if qa.get("category") not in (1, 2, 3, 4):
                    continue
                if ((str(row["sample_id"]), index) in selected) == (name == "train"):
                    item = copy.deepcopy(qa)
                    item["_source_index"] = index
                    retained.append(item)
            if retained:
                out = copy.deepcopy(row)
                out["qa"] = retained
                target.append(out)
                counts[name].update(qa["category"] for qa in retained)
    manifest = {
        "seed": seed,
        "eligible_categories": [1, 2, 3, 4],
        "train_count": 154,
        "test_count": 1386,
        "train_categories": dict(sorted(counts["train"].items())),
        "test_categories": dict(sorted(counts["test"].items())),
        "train_ids": [f"{sample_id}:{index}" for sample_id, index in sorted(selected)],
        "test_ids_sha256": hashlib.sha256(
            "\n".join(f"{sid}:{index}" for sid, index in sorted(set(eligible) - selected)).encode()
        ).hexdigest(),
    }
    assert sum(map(len, (train, test))) <= 20
    assert sum(len(row["qa"]) for row in train) == 154
    assert sum(len(row["qa"]) for row in test) == 1386
    return train, test, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    raw = args.data.read_bytes()
    rows = json.loads(raw)
    train, test, manifest = split_questions(rows, args.seed)
    manifest["source_sha256"] = hashlib.sha256(raw).hexdigest()
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, value in (("evolution.json", train), ("heldout.json", test), ("split.json", manifest)):
        (args.outdir / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items() if key != "train_ids"}, indent=2))


if __name__ == "__main__":
    main()
