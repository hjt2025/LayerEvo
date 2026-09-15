# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from layerevo.rl.builder import build_rl_runtime_config
from layerevo.core.runtime import RuntimeConfig

if TYPE_CHECKING:
    from recipe.slime.spec import SlimeConfigSpec
    from layerevo.rl.task import RLTask


def make_slime_runtime(
    spec: "SlimeConfigSpec",
    provider: Any,
    task: "RLTask",
) -> RuntimeConfig:
    """
    Build a per-run RuntimeConfig for Slime RL training.

    Delegates to build_rl_runtime_config() (framework-agnostic core),
    which composes via RLControlPlugin + RuntimeBuilder pattern.

    Per-run means: evaluator is freshly instantiated for each Sample,
    closing over task.label.  All processors are also fresh so their
    internal state (fingerprints, counts) starts clean each episode.

    Args:
        spec:     SlimeConfigSpec from RUNTIME_CONFIGS registry.
        provider: SGLangProvider configured with formatter_factory and
                  inter_turn_formatter_factory (wired in runtime_rollout.py).
        task:     RLTask built by spec.task_builder.build(sample).

    Returns:
        RuntimeConfig with step_snapshots=False and standard RL processor pipeline.
    """
    return build_rl_runtime_config(spec, provider, task)
