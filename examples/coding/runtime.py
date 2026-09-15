# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
from __future__ import annotations

from layerevo.core.builder import RuntimeBuilder
from layerevo.bundles.context import make_context
from layerevo.bundles.tools import make_tools
from layerevo.bundles.execution import make_execution
from layerevo.bundles.control import make_control
from layerevo.processors.context.strategies.system_prompt.default import (
    DefaultSystemPromptBuilder,
)
from layerevo.processors.memory.strategies.sliding_window import SlidingWindowMemory
from layerevo.processors.memory.memory_retrieval import MemoryRetrievalProcessor
from layerevo.processors.memory.memory_extraction import MemoryExtractionProcessor
from layerevo.processors.context.env_context_injector import EnvironmentContextInjector


def build_coding(
    *,
    memory_window: int = 40,
    compaction_threshold: int = 80_000,
    skill_loading: bool = True,
    working_dir: str | None = None,
) -> RuntimeBuilder:
    """Return a fully-configured coding agent builder.

    Call ``.slot(workspace=...).build()`` then combine with a ``ModelConfig``
    via ``ModelConfig(main=provider).agentic(config)``.
    """
    memory = SlidingWindowMemory(n=memory_window)

    builder = (
        RuntimeBuilder()
        | make_context(system_builder=DefaultSystemPromptBuilder())
        | make_tools(skill_loading=skill_loading)
        | make_execution()
        | make_control(
            include_reliability=True,
            include_budget=True,
            token_threshold=compaction_threshold,
        )
    )
    builder = builder.add(MemoryExtractionProcessor(memory=memory, threshold=compaction_threshold)).add(
        MemoryRetrievalProcessor(memory=memory, top_k=10)
    )
    if working_dir:
        builder = builder.add(EnvironmentContextInjector(working_dir=working_dir))
    return builder
