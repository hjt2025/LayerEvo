"""ALFWorld task definitions and deterministic 39 / 18 / 134 split loader."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
from typing import Any

from benchmarks.alfworld.env import task_type_of


@dataclass
class AlfWorldTask:
    game_file: str
    task_type: str = ''
    split: str = 'train'
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.game_file:
            raise ValueError('AlfWorldTask requires a game_file')
        if not self.task_type:
            self.task_type = task_type_of(self.game_file)
        self.metadata.setdefault('task_id', self.task_id)

    @property
    def task_id(self) -> str:
        parts = os.path.normpath(self.game_file).split(os.sep)
        key = hashlib.sha256('/'.join(parts[-3:]).encode()).hexdigest()[:16]
        return f'alfworld:{self.split}:{self.task_type}:{key}'


def load_benchmark_tasks(split: str = 'train', data_dir: str | Path | None = None) -> list[AlfWorldTask]:
    from benchmarks.alfworld.prepare_data import DEFAULT_DATA, load_split

    if split not in ('train', 'val', 'test'):
        raise ValueError('The fixed ALFWorld benchmark supports train, val and test')
    root = Path(data_dir or DEFAULT_DATA).resolve()
    manifest = load_split()
    tasks = []
    for row in manifest[split]:
        path = root / row['gamefile']
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise FileNotFoundError(
                f'Missing ALFWorld game: {path}. Run python -m benchmarks.alfworld.prepare_data'
            )
        tasks.append(
            AlfWorldTask(
                game_file=str(path),
                task_type=row['task_type'],
                split=split,
                metadata={
                    'task_source': 'alfworld:39-18-134',
                    'source_id': row['id'],
                    'gamefile': row['gamefile'],
                    'partition': split,
                },
            )
        )
    return tasks
