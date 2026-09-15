# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.runtime import RuntimeConfig, AgentRuntime


class AgenticMixin:
    """Mixin that adds ``agentic(runtime_config) -> AgentRuntime`` to any provider.

    The separation keeps RuntimeConfig as a pure behaviour pipeline while
    the model provider is independently configured and composed at the last
    step::

        agent = LLM + runtime   →   provider.agentic(config)
    """

    def agentic(self, config: "RuntimeConfig") -> "AgentRuntime":
        """Shorthand for ``ModelConfig(main=self).agentic(config)``.

        Args:
            config: A fully built RuntimeConfig (tools, processors, tracer, …).

        Returns:
            A :class:`~layerevo.core.runtime.AgentRuntime` ready for ``await runtime.run(task)``.
        """
        from ..core.model_config import ModelConfig

        return ModelConfig(main=self).agentic(config)
