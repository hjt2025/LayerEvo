"""AlfWorldTask — wraps one ALFWorld game as a LayerEvo task.

ALFWorld [1] tests text-based interactive planning and state management:
household tasks (pick & place, examine under light, heat/cool, clean)
expressed as TextWorld games.  Metrics: success rate and environment
step count (paper §7).

[1] ALFWorld: Aligning Text and Embodied Environments for Interactive
    Learning. https://arxiv.org/abs/2010.03768
"""

from __future__ import annotations

import logging
import os
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from layerevo.core.runtime import BaseTask

from .env import list_game_files, task_type_of

logger = logging.getLogger(__name__)

_TASK_INSTRUCTIONS = (
    "Interact with the household environment to complete the task. "
    "Call the Act tool with one action at a time. "
    "When the task is complete, call Act with the action 'done'."
)


@dataclass
class AlfWorldTask(BaseTask):
    """A single ALFWorld episode.

    Fields:
        game_file: Path to ``traj_data.json`` for this game.
        task_type: ALFWorld task type (pick_and_place_simple, …).
        split: Source split (valid_seen / valid_unseen / …).
    """

    # BaseTask.description has no default; make it optional for this task type
    # (the description is rewritten from the reset observation at run time).
    description: str | list = ""
    game_file: str = ""
    task_type: str = ""
    split: str = "valid_unseen"

    def __post_init__(self) -> None:
        if not self.game_file:
            raise ValueError("AlfWorldTask requires a game_file")
        if not self.task_type:
            self.task_type = task_type_of(self.game_file)
        if not self.description:
            self.description = (
                f"ALFWorld {self.task_type} task ({os.path.basename(os.path.dirname(self.game_file))}).\n"
                f"{_TASK_INSTRUCTIONS}"
            )
        if not self.success_criteria:
            self.success_criteria = "The environment reports the goal condition as satisfied (reward 1.0)."
        self.metadata.setdefault("task_id", self.task_id)
        if self.max_steps == 50:  # BaseTask default — tighten for ALFWorld
            self.max_steps = 40

    @property
    def task_id(self) -> str:
        parts = os.path.normpath(self.game_file).split(os.sep)
        key = hashlib.sha256("/".join(parts[-3:]).encode()).hexdigest()[:16]
        return f"alfworld:{self.split}:{self.task_type}:{key}"

    def is_done(self, state) -> bool:
        from .tools import get_active_session

        session = get_active_session()
        return bool(session is not None and session.done)


def load_alfworld_tasks(
    split: str = "valid_unseen",
    max_tasks: int | None = None,
    task_types: list[str] | None = None,
    *,
    data_dir: str | Path | None = None,
) -> list[AlfWorldTask]:
    """Load ALFWorld tasks for a split.

    Args:
        split: One of valid_seen / valid_unseen / train (or the ALFWorld
            evaluation aliases eval_in_distribution / eval_out_of_distribution).
        max_tasks: Cap on the number of tasks returned.
        task_types: Optional filter on ALFWorld task types.

    Returns:
        List of AlfWorldTask, one per game file, sorted deterministically.
    """
    if max_tasks is not None and max_tasks < 0:
        raise ValueError("max_tasks must be >= 0")
    if split in ("train", "val", "test"):
        tasks = load_benchmark_tasks(split, data_dir)
        if task_types:
            tasks = [task for task in tasks if task.task_type in set(task_types)]
        return tasks if max_tasks is None else tasks[:max_tasks]
    if data_dir is not None:
        raise ValueError("data_dir is supported for the fixed train/test partition")
    game_files = list_game_files(split)
    if task_types:
        wanted = set(task_types)
        game_files = [g for g in game_files if task_type_of(g) in wanted]

    tasks: list[AlfWorldTask] = [
        AlfWorldTask(
            game_file=gf,
            split=split,
            metadata={"task_source": f"alfworld:{split}", "game_file": gf},
        )
        for gf in game_files
    ]

    if max_tasks is not None:
        tasks = tasks[:max_tasks]

    logger.info("Loaded %d ALFWorld tasks (split=%s)", len(tasks), split)
    return tasks


def load_benchmark_tasks(split: str = "train", data_dir: str | Path | None = None) -> list[AlfWorldTask]:
    from .prepare_data import DEFAULT_DATA, load_split

    if split not in ("train", "val", "test"):
        raise ValueError("The fixed ALFWorld benchmark supports train, val and test")
    root = Path(data_dir or DEFAULT_DATA).resolve()
    manifest = load_split()
    tasks = []
    for row in manifest[split]:
        path = root / row["gamefile"]
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise FileNotFoundError(f"Missing ALFWorld game: {path}. Run python -m benchmarks.alfworld.prepare_data")
        task = AlfWorldTask(game_file=str(path), task_type=row["task_type"], split=split,
                            metadata={"task_source": "alfworld:39-18-134", "source_id": row["id"],
                                      "gamefile": row["gamefile"], "partition": split})
        tasks.append(task)
    return tasks


def make_task_groups_by_type(tasks: list[AlfWorldTask]) -> dict[str, list[Any]]:
    """Group tasks by ALFWorld task type — the strata for cold-start profiling (§4.2)."""
    groups: dict[str, list[AlfWorldTask]] = {}
    for t in tasks:
        groups.setdefault(t.task_type, []).append(t)
    return groups
