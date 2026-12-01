import csv
import json

import pytest

from benchmarks.officeqa.prepare_data import load_split, prepare_data, split_questions


def make_rows():
    split = load_split()
    return [{"uid": uid, "question": f"Question {uid}", "answer": uid}
            for uid in reversed(split["train"] + split["test"])]


def test_pinned_partition():
    split = load_split()
    assert len(split["train"]) == 74
    assert len(split["test"]) == 172
    assert not set(split["train"]) & set(split["test"])
    assert len(set(split["train"] + split["test"])) == 246
    assert "val" not in split and "validation" not in split
    assert split["merge"]["train"] == {"original_train_count": 50, "original_validation_count": 24}


def test_materialize_by_uid_independent_of_csv_order(tmp_path):
    rows = make_rows()
    source = tmp_path / "officeqa_full.csv"
    with source.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["uid", "question", "answer"])
        writer.writeheader()
        writer.writerows(rows)
    out = tmp_path / "prepared"
    result = prepare_data(source, out)
    split = load_split()
    assert result["counts"] == {"train": 74, "test": 172}
    for name in ("train", "test"):
        saved = json.loads((out / f"{name}.json").read_text())
        assert [row["uid"] for row in saved] == split[name]
        assert all(row["answer"] == row["uid"] for row in saved)
    assert {p.name for p in out.iterdir()} == {"train.json", "test.json", "split.json"}
    assert "source_sha256" in json.loads((out / "split.json").read_text())


@pytest.mark.parametrize("problem", ["duplicate", "missing", "extra"])
def test_reject_invalid_dataset(problem):
    rows = make_rows()
    if problem == "duplicate":
        rows[-1] = rows[0]
    elif problem == "missing":
        rows.pop()
    else:
        rows.append({"uid": "unexpected"})
    with pytest.raises(ValueError):
        split_questions(rows)


def test_reject_overlapping_manifest(tmp_path):
    split = load_split()
    split["test"][0] = split["train"][0]
    path = tmp_path / "split.json"
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="overlap"):
        load_split(path)
