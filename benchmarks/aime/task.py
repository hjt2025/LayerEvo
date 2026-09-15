"""Task loading for the AIME 2026 mathematical-reasoning benchmark."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from layerevo.core.runtime import BaseTask

DEFAULT_DATA_PATH = Path("data/slime/retool/aime-2026.jsonl")

_SUCCESS_CRITERIA = (
    "Solve the problem and place the integer from 000 through 999 in the final "
    "line as `FINAL ANSWER: <integer>`."
)


@dataclass
class AIMETask(BaseTask):
    """One AIME problem with its hidden-at-prompt-time integer answer."""

    description: str = ""
    problem_id: int = 0
    problem: str = ""
    answer: str = ""

    def __post_init__(self) -> None:
        if not self.problem and not self.description:
            raise ValueError("AIMETask requires a problem statement")
        if not self.description:
            self.description = self.problem
        if not self.problem:
            self.problem = self.description
        if not self.success_criteria:
            self.success_criteria = _SUCCESS_CRITERIA
        if self.max_steps == 50:
            self.max_steps = 8
        self.metadata.setdefault("task_id", self.task_id)
        self.metadata.setdefault("task_source", "aime:2026")

    @property
    def task_id(self) -> str:
        return f"aime:2026:{self.problem_id:02d}"


def load_aime_tasks(
    data_path: str | Path = DEFAULT_DATA_PATH,
    *,
    max_tasks: int | None = None,
) -> list[AIMETask]:
    """Load locally installed AIME 2026 JSONL data.

    The downloader at ``recipe.slime.math.data_prep --aime-2026`` writes
    ``prompt``/``label`` records. This loader intentionally has no network
    dependency, so evolution runs use a pinned local dataset snapshot.
    """
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"AIME 2026 data not found at {path}. "
            "Run: python -m recipe.slime.math.data_prep --aime-2026"
        )

    tasks: list[AIMETask] = []
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, start=1):
            record = json.loads(line)
            prompt = record["prompt"]
            problem = next(message["content"] for message in prompt if message["role"] == "user")
            task = AIMETask(
                problem_id=index,
                problem=problem,
                answer=str(record["label"]),
                metadata={"dataset_path": str(path)},
            )
            tasks.append(task)
            if max_tasks is not None and len(tasks) >= max_tasks:
                break
    return tasks
