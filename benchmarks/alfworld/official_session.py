"""Official ALFWorld 0.4.2 session backed by an isolated TextWorld subprocess."""

from __future__ import annotations

from benchmarks.alfworld.env import AlfWorldSession
from benchmarks.alfworld.process import TextWorldProcess


class OfficialSession(AlfWorldSession):
    def __init__(self, game_file: str, max_episode_steps: int = 50):
        if max_episode_steps != 50:
            raise ValueError('Official default action budget is exactly 50')
        super().__init__(game_file, max_episode_steps=50)

    def reset(self) -> str:
        self.close()
        self._env = TextWorldProcess(self.game_file, worker_module='benchmarks.alfworld.official_worker')
        obs, info = self._env.reset()
        self.n_steps = 0
        self.last_reward = 0.0
        self.won = self.done = bool(info['won'])
        self.admissible_commands = list(info['admissible_commands'])
        self.initial_obs = obs
        return obs

    def step(self, action: str):
        if self.done:
            raise RuntimeError('Cannot step a completed official episode')
        obs, reward, done, info = self._env.step(action)
        self.n_steps += 1
        self.last_reward = reward
        self.won = bool(info['won'])
        self.admissible_commands = list(info['admissible_commands'])
        self.done = done
        return obs, reward, done
