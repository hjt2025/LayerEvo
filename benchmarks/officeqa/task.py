"""Load the pinned OfficeQA partition and keep scoring labels outside agent tasks."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from layerevo import BaseTask

from benchmarks.officeqa.prepare_data import DEFAULT_OUTDIR, load_split


def source_files(row: dict) -> list[str]:
    value = row.get("source_files", [])
    if isinstance(value, str):
        value = json.loads(value) if value.strip().startswith("[") else value.splitlines()
    if not isinstance(value, list) or not value:
        raise ValueError(f"Invalid source_files for {row.get('uid')}")
    files = [name.strip() for name in value]
    if any(Path(name).name != name or not name.startswith("treasury_bulletin_") or not name.endswith(".txt")
           for name in files):
        raise ValueError("Source filenames must be Treasury Bulletin text basenames")
    return files


@dataclass(frozen=True)
class OfficeQAQuestion:
    uid: str
    question: str
    answer: str = field(repr=False)
    split: str = "train"
    difficulty: str = ""
    files: tuple[str, ...] = ()
    tolerance: float = 0.01
    file_hashes: dict = field(default_factory=dict, repr=False)

    def agent_task(self, *, max_steps: int = 60, token_budget: int = 120_000,
                   max_cost_usd: float = 5.0) -> BaseTask:
        return BaseTask(
            description=self.question,
            success_criteria="Search the document corpus and compute as needed. End with a concise "
                             "<FINAL_ANSWER>answer only</FINAL_ANSWER>, using the units and precision requested.",
            max_steps=max_steps,
            token_budget=token_budget,
            max_cost_usd=max_cost_usd,
            metadata={"task_id": self.uid, "task_source": "officeqa:full", "split": self.split},
        )


def load_officeqa_questions(split: str = "train", data_dir: Path = DEFAULT_OUTDIR) -> list[OfficeQAQuestion]:
    if split not in ("train", "test"):
        raise ValueError("OfficeQA supports only train and test")
    rows = json.loads((Path(data_dir) / f"{split}.json").read_text(encoding="utf-8"))
    expected = load_split()[split]
    ids = [row["uid"] for row in rows]
    if len(ids) != len(expected) or set(ids) != set(expected):
        raise ValueError(f"{split}.json does not match the pinned {len(expected)} question UIDs")
    by_id = {row["uid"]: row for row in rows}
    questions = []
    for uid in expected:
        row = by_id[uid]
        if not str(row.get("question", "")).strip() or not str(row.get("answer", "")).strip():
            raise ValueError(f"Missing question/answer for {uid}")
        tolerance = float(row["tolerance"]) if row.get("tolerance") not in (None, "") else 0.01
        if not math.isfinite(tolerance) or not 0 <= tolerance <= 1:
            raise ValueError(f"Invalid numeric tolerance for {uid}")
        hashes = row.get("source_file_sha256") or {}
        if isinstance(hashes, str):
            hashes = json.loads(hashes)
        files = source_files(row)
        if hashes and set(hashes) != set(files):
            raise ValueError(f"Document hash coverage mismatch for {uid}")
        questions.append(OfficeQAQuestion(
            uid=uid, question=str(row["question"]), answer=str(row["answer"]), split=split,
            difficulty=row.get("difficulty", ""), files=tuple(files), tolerance=tolerance, file_hashes=hashes,
        ))
    return questions
