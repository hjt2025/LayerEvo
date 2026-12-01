"""AlfWorldSession — isolates one ALFWorld game behind a tiny step API.

The session normalizes alfworld's batched TextWorld interface into the
single-episode shape LayerEvo tooling expects::

    session = AlfWorldSession(game_file)
    obs = session.reset()
    obs, reward, done = session.step("go to drawer 1")
    session.won          # True once the goal condition is satisfied
    session.n_steps      # environment step count (paper §7 metric)

alfworld is imported lazily so that ``import benchmarks.alfworld`` works
without the benchmark installed (only :meth:`reset` requires it).
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# Split name -> sub-directory under json_2.1.0 (mirrors ALFWorld's
# evaluation split naming: valid_seen / valid_unseen / train).
SPLIT_DIRS = {
    "valid_seen": "valid_seen",
    "valid_unseen": "valid_unseen",
    "eval_in_distribution": "valid_seen",
    "eval_out_of_distribution": "valid_unseen",
    "train": "train",
}

# Boilerplate stripped from the reset observation.
_WELCOME_MARKERS = (
    "-= Welcome to TextWorld, ALFRED! =-",
)


def alfworld_data_dir() -> str:
    from .prepare_data import DEFAULT_DATA

    return os.environ.get("ALFWORLD_DATA", str(DEFAULT_DATA))


def list_game_files(split: str = "valid_unseen") -> list[str]:
    """Enumerate traj_data.json game files for a split.

    Follows the standard ALFWorld data layout::

        $ALFWORLD_DATA/data/json_2.1.0/<split>/<task_type>/<scene>/traj_data.json
    """
    subdir = SPLIT_DIRS.get(split)
    if subdir is None:
        raise ValueError(f"unknown ALFWorld split {split!r}; expected one of {sorted(SPLIT_DIRS)}")
    from pathlib import Path

    root = Path(alfworld_data_dir())
    candidates = (root / "json_2.1.1" / subdir, root / "data" / "json_2.1.0" / subdir)
    for directory in candidates:
        games = sorted(str(path) for path in directory.rglob("game.tw-pddl"))
        if games:
            return games
    return []


def task_type_of(game_file: str) -> str:
    """Infer the ALFWorld task type from a game file path.

    Paths look like ``.../<split>/<task_type>/<scene>/traj_data.json`` where
    task_type is one of pick_and_place_simple, look_at_obj_in_light, …
    """
    parts = os.path.normpath(game_file).split(os.sep)
    if len(parts) >= 3:
        return parts[-3].split("-", 1)[0]
    return "unknown"


def clean_observation(obs: str) -> str:
    """Strip TextWorld welcome boilerplate from an observation."""
    text = obs if isinstance(obs, str) else str(obs)
    for marker in _WELCOME_MARKERS:
        if marker in text:
            text = text.split(marker, 1)[1]
    return text.strip()


class AlfWorldSession:
    """One isolated ALFWorld episode.

    The underlying environment is built once per :meth:`reset` by filtering
    an ``AlfredTWEnv`` down to a single game file, so each episode is fully
    reproducible — required for the paired-run comparisons in §4.3.

    Args:
        game_file: Path to ``traj_data.json`` (see :func:`list_game_files`).
        max_episode_steps: Hard cap on environment steps per episode.
    """

    def __init__(self, game_file: str, max_episode_steps: int = 40):
        self.game_file = game_file
        self.max_episode_steps = max_episode_steps
        self.n_steps = 0
        self.last_reward = 0.0
        self.won = False
        self.done = False
        self.initial_obs = ""
        self.admissible_commands: list[str] = []
        self._env: Any = None

    # ── lifecycle ────────────────────────────────────────────────────────────

    def reset(self) -> str:
        """Build the single-game environment and start the episode."""
        from recipe.alfworld.environment import make_environment

        self.close()
        self._env = make_environment(self.game_file)

        self.n_steps = 0
        self.last_reward = 0.0
        self.won = False
        self.done = False

        obs, info = self._reset_env()
        self.initial_obs = clean_observation(_unwrap_obs(obs))
        self.won = bool(_unwrap_scalar(info.get("won", False)))
        self.done = self.won
        self.admissible_commands = list(info.get("admissible_commands", []))
        return self.initial_obs

    def _reset_env(self):
        result = self._env.reset()
        if isinstance(result, (tuple, list)) and len(result) == 2:
            return result
        if isinstance(result, dict):
            return result.get("feedback", ""), result
        return result, {}

    def step(self, action: str) -> tuple[str, float, bool]:
        """Advance one environment action.

        Args:
            action: A single ALFWorld command, e.g. ``"go to drawer 1"``,
                ``"take apple 1 from countertop 1"``, ``"done"``.

        Returns:
            (observation, reward, done) with reward in {0, 1} — 1 once the
            goal condition is satisfied.
        """
        if self._env is None:
            raise RuntimeError("AlfWorldSession.step() called before reset()")
        if self.done:
            return "Episode already ended.", self.last_reward, True
        if not action.strip() or "\n" in action.strip():
            raise ValueError("Act requires one non-empty action")
        if action.strip().lower() == "done":
            self.done = True
            return "Episode ended by the agent.", self.last_reward, True

        self.n_steps += 1
        obs, reward, done, info = self._step_env(action)
        self.last_reward = float(_unwrap_scalar(reward))
        self.done = bool(_unwrap_scalar(done))
        if isinstance(info, dict):
            self.won = bool(_unwrap_scalar(info.get("won", False))) or self.won
            self.admissible_commands = list(info.get("admissible_commands", []))
        if self.last_reward >= 1.0:
            self.won = True
        if self.n_steps >= self.max_episode_steps:
            self.done = True
        return clean_observation(_unwrap_obs(obs)), self.last_reward, self.done

    def _step_env(self, action: str):
        """Adapt batched vs unbatched TextWorld APIs."""
        result = self._env.step(action)
        if len(result) == 3:
            state, reward, done = result
            return state.get("feedback", ""), reward, done, state
        if len(result) == 4:
            obs, reward, done, info = result
        else:  # newer gym: (obs, reward, terminated, truncated, info)
            obs, reward, done, truncated, info = result
            done = bool(_unwrap_scalar(done)) or bool(_unwrap_scalar(truncated))
        return obs, reward, done, info

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    # ── reporting ────────────────────────────────────────────────────────────

    @property
    def score(self) -> float:
        """Episode score in [0, 1] — success indicator (paper: 成功率)."""
        return 1.0 if self.won else 0.0

    def outcome(self) -> dict:
        """Serializable episode outcome for evaluators and traces."""
        return {
            "won": self.won,
            "score": self.score,
            "n_steps": self.n_steps,
            "last_reward": self.last_reward,
            "game_file": self.game_file,
            "task_type": task_type_of(self.game_file),
        }


def _unwrap_obs(obs: Any) -> str:
    """alfworld with batch_size=1 may return a 1-element list."""
    if isinstance(obs, (list, tuple)):
        return str(obs[0]) if obs else ""
    return str(obs)


def _unwrap_scalar(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else False
    return value
