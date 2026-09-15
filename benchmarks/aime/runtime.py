"""Runtime configuration for AIME 2026 problem solving."""

from __future__ import annotations

from pathlib import Path

from layerevo.core.builder import RuntimeBuilder
from layerevo.core.runtime import RuntimeConfig
from layerevo.processors.context.strategies.system_prompt.template import TemplateSystemPromptBuilder
from layerevo.processors.context.system_prompt import SystemPromptProcessor
from layerevo.processors.control.cost_guard import CostGuardProcessor
from layerevo.processors.control.loop_detection import LoopDetectionProcessor
from layerevo.processors.control.token_budget import TokenBudgetProcessor
from layerevo.tracing.journal import RunJournal

_PROMPT_PATH = Path(__file__).parent / "prompts" / "aime_agent.j2"


def make_aime_runtime(
    logs_dir: str | None = None,
    *,
    max_cost_usd: float = 0.20,
) -> RuntimeConfig:
    """Build the reusable AIME runtime without binding a model."""
    return (
        RuntimeBuilder()
        .slot(tracer=RunJournal(base_dir=str(Path(logs_dir or "oh_runs") / "aime_runs"), export_jsonl=True))
        .add(SystemPromptProcessor(TemplateSystemPromptBuilder(str(_PROMPT_PATH))))
        .add(TokenBudgetProcessor())
        .add(CostGuardProcessor(max_usd=max_cost_usd))
        .add(LoopDetectionProcessor(window_size=4, threshold=3))
        .build()
    )
