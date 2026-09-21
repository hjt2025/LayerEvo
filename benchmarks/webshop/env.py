"""WebShopSession — isolates one WebShop episode behind a tiny step API.

WebShop [1] tests product search under attribute constraints in a simulated
e-commerce site. The agent issues text actions of two forms::

    search[<query>]        run a product search
    click[<button>]        click a button / item / option on the page

The session wraps the ``WebAgentTextEnv-v0`` gym environment from the
official ``web_agent_site`` source tree. The per-episode product session is pinned via ``session_id`` so
paired comparisons between agent versions see the same environment state
(paper §4.3).

[1] WebShop: Towards Scalable Real-World Web Interaction with Grounded
    Language Agents. https://arxiv.org/abs/2207.01206
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class WebShopSession:
    """One isolated WebShop episode.

    Args:
        session_id: WebShop session identifier (product id + instruction
            index, e.g. ``"1_1"``). ``None`` lets the environment choose.
        max_episode_steps: Hard cap on environment steps (clicks/searches).
    """

    def __init__(self, session_id: str | None = None, max_episode_steps: int = 15):
        self.session_id = session_id
        self.max_episode_steps = max_episode_steps
        self.n_steps = 0
        self.last_reward = 0.0
        self.done = False
        self.initial_obs = ""
        self.instruction = ""
        self._env: Any = None

    # ── lifecycle ────────────────────────────────────────────────────────────

    def reset(self) -> str:
        """Start (or restart) the episode; returns the landing observation."""
        self._env = self._make_env()
        self.n_steps = 0
        self.last_reward = 0.0
        self.done = False

        if self.session_id is not None:
            # The upstream environment only pins a goal when ``session`` is
            # an integer.  Benchmark task ids are serialized as strings, so
            # recover numeric ids here; otherwise every episode is sampled
            # randomly and paired evaluation is not reproducible.
            session = int(self.session_id) if str(self.session_id).isdigit() else self.session_id
            obs = self._env.reset(session=session)
        else:
            obs = self._env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        self.initial_obs = str(obs)

        # The instruction is embedded at the top of the observation
        # ("Instruction: ... [SEP] ..."); keep it for task descriptions.
        self.instruction = extract_instruction(self.initial_obs)
        return self.initial_obs

    def _make_env(self):
        try:
            import gym
        except ImportError as e:
            raise ImportError(
                "WebShopSession requires gym and the official WebShop source tree. "
                "Install: git clone https://github.com/princeton-nlp/WebShop && "
                "add its root to PYTHONPATH (see its README for data and the search index)"
            ) from e
        try:
            import web_agent_site.envs  # noqa: F401  (registers WebAgentTextEnv-v0)
        except ImportError as e:
            raise ImportError(
                "WebShopSession requires the official WebShop source tree on PYTHONPATH."
            ) from e

        # WebShop targets an older Gym API and does not declare an action
        # space.  Its text-action interface is validated by WebShop itself,
        # so the Gym 0.26+ passive checker must be disabled.
        return gym.make(
            "WebAgentTextEnv-v0",
            observation_mode="text",
            disable_env_checker=True,
        )

    def step(self, action: str) -> tuple[str, float, bool]:
        """Advance one WebShop action.

        Args:
            action: ``"search[<query>]"`` or ``"click[<button>]"``.

        Returns:
            (observation, reward, done) — reward is WebShop's official
            attribute/option matching score in [0, 1].
        """
        if self._env is None:
            raise RuntimeError("WebShopSession.step() called before reset()")

        self.n_steps += 1
        obs, reward, done, info = self._step_env(action)
        self.last_reward = float(reward)
        self.done = bool(done)
        # WebShop reports the final reward on the buy action; keep the max.
        self.last_reward = max(self.last_reward, 0.0)
        if self.n_steps >= self.max_episode_steps:
            self.done = True
        return str(obs), self.last_reward, self.done

    def _step_env(self, action: str):
        result = self._env.step(action)
        if len(result) == 4:
            return result
        obs, reward, terminated, truncated, info = result
        return obs, reward, bool(terminated) or bool(truncated), info

    # ── reporting ────────────────────────────────────────────────────────────

    @property
    def score(self) -> float:
        """Episode score in [0, 1] — WebShop's official reward."""
        return self.last_reward

    def outcome(self) -> dict:
        """Serializable episode outcome for evaluators and traces."""
        return {
            "won": self.last_reward >= 1.0,
            "score": self.score,
            "reward": self.last_reward,
            "n_steps": self.n_steps,
            "session_id": self.session_id,
            "instruction": self.instruction[:200],
        }


def extract_instruction(observation: str) -> str:
    """Extract the natural-language instruction from a WebShop observation.

    Observations look like::

        Instruction:  <instruction text>  [SEP]  <web page content>
    """
    text = observation if isinstance(observation, str) else str(observation)
    if "Instruction:" not in text:
        return text.strip()

    # Official WebShop currently renders ``Instruction: [SEP] <goal>
    # [SEP] ...`` while older snapshots used ``Instruction: <goal> [SEP]
    # ...``.  Select the first non-empty segment after the marker.
    parts = text.split("Instruction:", 1)[1].split("[SEP]")
    for part in parts:
        if part.strip():
            return part.strip()
    return ""
