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
    """Locate the ALFWORLD_DATA directory (env var, then ~/alfworld)."""
    return os.environ.get("ALFWORLD_DATA", os.path.expanduser("~/alfworld"))


def list_game_files(split: str = "valid_unseen") -> list[str]:
    """Enumerate traj_data.json game files for a split.

    Follows the standard ALFWorld data layout::

        $ALFWORLD_DATA/data/json_2.1.0/<split>/<task_type>/<scene>/traj_data.json
    """
    subdir = SPLIT_DIRS.get(split)
    if subdir is None:
        raise ValueError(f"unknown ALFWorld split {split!r}; expected one of {sorted(SPLIT_DIRS)}")
    import glob

    pattern = os.path.join(alfworld_data_dir(), "data", "json_2.1.0", subdir, "**", "traj_data.json")
    return sorted(glob.glob(pattern, recursive=True))


def task_type_of(game_file: str) -> str:
    """Infer the ALFWorld task type from a game file path.

    Paths look like ``.../<split>/<task_type>/<scene>/traj_data.json`` where
    task_type is one of pick_and_place_simple, look_at_obj_in_light, …
    """
    parts = os.path.normpath(game_file).split(os.sep)
    if len(parts) >= 3:
        return parts[-3]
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
        self._env: Any = None

    # ── lifecycle ────────────────────────────────────────────────────────────

    def reset(self) -> str:
        """Build the single-game environment and start the episode."""
        try:
            import yaml
            from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
        except ImportError as e:
            raise ImportError(
                "AlfWorldSession requires the alfworld package and ALFWORLD_DATA. "
                "Install: pip install alfworld && alfworld-download "
                "(then export ALFWORLD_DATA=<download dir>)"
            ) from e

        config_path = os.path.join(alfworld_data_dir(), "base_config.yaml")
        if os.path.exists(config_path):
            with open(config_path, encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
        else:
            config = {}
        config.setdefault("dataset", {})["data_path"] = os.path.join(alfworld_data_dir(), "data")

        env = AlfredTWEnv(config, train_eval="valid_unseen")
        matching = [g for g in env.game_files if os.path.normpath(g) == os.path.normpath(self.game_file)]
        if not matching:
            raise FileNotFoundError(
                f"game file {self.game_file!r} not found in AlfredTWEnv game list; "
                "check ALFWORLD_DATA and the split directory"
            )
        env.game_files = matching
        self._env = env.init_env(batch_size=1)

        self.n_steps = 0
        self.last_reward = 0.0
        self.won = False
        self.done = False

        obs, info = self._reset_env()
        self.initial_obs = clean_observation(_unwrap_obs(obs))
        # Some alfworld builds expose the goal/won flag on reset info.
        self.won = bool(info.get("won", False)) if isinstance(info, dict) else False
        return self.initial_obs

    def _reset_env(self):
        result = self._env.reset()
        if isinstance(result, tuple) and len(result) == 2:
            return result
        # gym-style reset returns obs only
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

        self.n_steps += 1
        obs, reward, done, info = self._step_env(action)
        self.last_reward = float(reward)
        self.done = bool(done)
        if isinstance(info, dict):
            self.won = bool(info.get("won", False)) or self.won
        if self.last_reward >= 1.0:
            self.won = True
        if self.n_steps >= self.max_episode_steps:
            self.done = True
        return clean_observation(_unwrap_obs(obs)), self.last_reward, self.done

    def _step_env(self, action: str):
        """Adapt batched vs unbatched TextWorld APIs."""
        try:
            result = self._env.step(action)
        except (TypeError, ValueError):
            result = self._env.step([action])
        if len(result) == 4:
            obs, reward, done, info = result
        else:  # newer gym: (obs, reward, terminated, truncated, info)
            obs, reward, done, truncated, info = result
            done = bool(done) or bool(truncated)
        return obs, reward, done, info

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