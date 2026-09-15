"""RuntimeConfig factory for the WebShop benchmark.

Behavior pipeline only (no model). The environment is bound per episode via
:mod:`benchmarks.webshop.tools`, so one config serves every episode and
snapshots cleanly into an AgentBundle.
"""

from __future__ import annotations

import os

from layerevo.core.builder import RuntimeBuilder
from layerevo.core.config_schema import ToolRegistryConfig
from layerevo.core.runtime import RuntimeConfig
from layerevo.processors.context.system_prompt import SystemPromptProcessor
from layerevo.processors.context.strategies.system_prompt.template import (
    TemplateSystemPromptBuilder,
)
from layerevo.processors.control.cost_guard import CostGuardProcessor
from layerevo.processors.control.loop_detection import LoopDetectionProcessor
from layerevo.processors.control.token_budget import TokenBudgetProcessor
from layerevo.tracing.journal import RunJournal

from .tools import ACT_TOOL_TARGET

_TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "prompts", "webshop_agent.j2")

WEBSHOP_MAX_COST_USD = 0.20
WEBSHOP_LOOP_WINDOW = 5
WEBSHOP_LOOP_THRESHOLD = 3


def make_webshop_builder(
    logs_dir: str | None = None,
    *,
    max_cost_usd: float = WEBSHOP_MAX_COST_USD,
) -> RuntimeBuilder:
    """RuntimeBuilder for WebShop — returns the builder for further composition."""
    tracer_dir = os.path.join(logs_dir or "oh_runs", "webshop_runs")
    return (
        RuntimeBuilder()
        .slot(
            tool_registry=ToolRegistryConfig(custom=[ACT_TOOL_TARGET]),
            tracer=RunJournal(base_dir=tracer_dir, export_jsonl=True),
        )
        .add(SystemPromptProcessor(TemplateSystemPromptBuilder(_TEMPLATE_PATH)))
        .add(TokenBudgetProcessor())
        .add(CostGuardProcessor(max_usd=max_cost_usd))
        .add(
            LoopDetectionProcessor(
                window_size=WEBSHOP_LOOP_WINDOW,
                threshold=WEBSHOP_LOOP_THRESHOLD,
            )
        )
    )


def make_webshop_runtime(
    logs_dir: str | None = None,
    *,
    max_cost_usd: float = WEBSHOP_MAX_COST_USD,
) -> RuntimeConfig:
    """Build the WebShop RuntimeConfig (context assembly + guards + Act tool)."""
    return make_webshop_builder(logs_dir=logs_dir, max_cost_usd=max_cost_usd).build()
