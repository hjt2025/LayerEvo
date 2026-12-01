"""layerevo.rl — RL training abstractions.

Builds on core primitives (BaseTask, Processor, Trajectory) to provide
RL-specific configuration, task types, reward models, and runtime assembly.

Usage::

    from layerevo.rl.task import RLTask, ProcessRewardModel, NullPRM
    from layerevo.rl.config import RLConfigSpec
    from layerevo.rl.builder import build_rl_runtime_config
"""

from .task import (
    EnhancedToolSuccessPRM,
    NullPRM,
    ProcessRewardModel,
    RLEvaluator,
    RLTask,
    TaskBuilder,
)
from .config import RLConfigSpec
from .builder import build_rl_runtime_config
from .grpo import GRPOEnvironment, GRPOPolicy, GRPOTrainingConfig, MultiTurnGRPORollout
from layerevo.plugins.dimensions.rl import RLControlPlugin

__all__ = [
    "RLTask",
    "TaskBuilder",
    "RLEvaluator",
    "ProcessRewardModel",
    "NullPRM",
    "EnhancedToolSuccessPRM",
    "RLConfigSpec",
    "build_rl_runtime_config",
    "RLControlPlugin",
    "GRPOEnvironment",
    "GRPOPolicy",
    "GRPOTrainingConfig",
    "MultiTurnGRPORollout",
]
