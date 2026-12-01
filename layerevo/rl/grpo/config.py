# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Backend-independent GRPO/LoRA settings, separate from task adapters."""

from dataclasses import dataclass, fields
import math


@dataclass(frozen=True)
class GRPOTrainingConfig:
    base_model: str
    train: str
    output: str
    max_steps: int = 100
    learning_rate: float = 1e-6
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.0
    num_generations: int = 4
    batch_size: int = 1
    grad_accum: int = 4
    max_action_tokens: int = 4096
    max_context: int = 8192
    max_rounds: int = 5
    temperature: float = 1.0
    beta: float = 0.02
    warmup_ratio: float = 0.05
    seed: int = 2026
    enable_thinking: bool = False
    quantization: str = 'nf4'
    world_size: int = 1
    use_liger_kernel: bool = False
    save_steps: int = 25

    def __post_init__(self):
        positive = ('max_steps', 'rank', 'alpha', 'batch_size', 'grad_accum', 'num_generations', 'world_size', 'save_steps',
                    'max_action_tokens', 'max_context', 'max_rounds')
        if any(isinstance(getattr(self, key), bool) or not isinstance(getattr(self, key), int)
               or getattr(self, key) < 1 for key in positive):
            raise ValueError('Training sizes and budgets must be positive integers')
        if self.num_generations < 2 or self.effective_batch % self.num_generations:
            raise ValueError('Effective batch must be divisible by a group size of at least two')
        if self.max_context <= self.max_action_tokens:
            raise ValueError('Context budget must also accommodate the task prompt')
        if not all(math.isfinite(value) for value in (self.learning_rate, self.temperature, self.beta, self.dropout, self.warmup_ratio)):
            raise ValueError('Training settings must be finite')
        if self.learning_rate <= 0 or self.temperature <= 0 or self.beta < 0:
            raise ValueError('Invalid learning rate, temperature or KL coefficient')
        if not 0 <= self.dropout < 1 or not 0 <= self.warmup_ratio <= 1:
            raise ValueError('Invalid dropout or warmup ratio')
        if not self.base_model or not self.train or not self.output:
            raise ValueError('Model, training data and output paths are required')
        if self.quantization not in ('nf4', 'bf16'):
            raise ValueError('Supported training quantization modes are nf4 and bf16')

    @property
    def effective_batch(self):
        return self.batch_size * self.grad_accum * self.world_size

    @classmethod
    def from_mapping(cls, values):
        names = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in names})
