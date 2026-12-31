"""AlfWorldSession — isolates one ALFWorld game behind a simple reset/step API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

SPLIT_DIRS = {
    'valid_seen': 'valid_seen',
    'valid_unseen': 'valid_unseen',
    'eval_in_distribution': 'valid_seen',
    'eval_out_of_distribution': 'valid_unseen',
    'train': 'train',
}
_WELCOME_MARKERS = ('-= Welcome to TextWorld, ALFRED! =-',)


def alfworld_data_dir() -> str:
    from benchmarks.alfworld.prepare_data import DEFAULT_DATA

    return os.environ.get('ALFWORLD_DATA', str(DEFAULT_DATA))


def list_game_files(split: str = 'valid_unseen') -> list[str]:
    subdir = SPLIT_DIRS.get(split)
    if subdir is None:
        raise ValueError(f'unknown ALFWorld split {split!r}; expected one of {sorted(SPLIT_DIRS)}')
    root = Path(alfworld_data_dir())
    for directory in (root / 'json_2.1.1' / subdir, root / 'data' / 'json_2.1.0' / subdir):
        games = sorted(str(path) for path in directory.rglob('game.tw-pddl'))
        if games:
            return games
    return []


def task_type_of(game_file: str) -> str:
    parts = os.path.normpath(game_file).split(os.sep)
    if len(parts) >= 3:
        return parts[-3].split('-', 1)[0]
    return 'unknown'


def clean_observation(obs: str) -> str:
    text = obs if isinstance(obs, str) else str(obs)
    for marker in _WELCOME_MARKERS:
        if marker in text:
            text = text.split(marker, 1)[1]
    return text.strip()


class AlfWorldSession:
    def __init__(self, game_file: str, max_episode_steps: int = 50):
        self.game_file = game_file
        self.max_episode_steps = max_episode_steps
        self.n_steps = 0
        self.last_reward = 0.0
        self.won = False
        self.done = False
        self.initial_obs = ''
        self.admissible_commands: list[str] = []
        self._env: Any = None

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    @property
    def score(self) -> float:
        return 1.0 if self.won else 0.0
