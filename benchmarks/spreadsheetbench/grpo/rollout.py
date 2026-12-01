"""Compatibility adapter for SpreadsheetBench's common GRPO sampler."""

from layerevo.rl.grpo import continuation_ids, environment_reward
from recipe.trl.rollout import TRLGRPORollout
from benchmarks.spreadsheetbench.grpo.environment import SpreadsheetEnvironment


class SpreadsheetRollout(TRLGRPORollout):
    def __init__(self, output, max_context=8192, max_rounds=5, reward_mode='hard', env_factory=None):
        factory = env_factory or SpreadsheetEnvironment

        def create(messages):
            if len(messages) != 1 or messages[0]['role'] != 'user':
                raise ValueError('SpreadsheetBench expects one original task prompt')
            return factory(messages[0]['content'], max_rounds=max_rounds, reward_mode=reward_mode)

        super().__init__(output, env_factory=create, max_context=max_context, max_rounds=max_rounds)


__all__ = ['SpreadsheetRollout', 'continuation_ids', 'environment_reward']
