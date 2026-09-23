# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
from __future__ import annotations

import pytest

from layerevo import BaseTask
from layerevo.core.builder import RuntimeBuilder
from layerevo.core.events import ModelResponseEvent, Usage
from layerevo.core.model_config import ModelConfig
from layerevo.tools.inmemory import InMemoryToolRegistry
from layerevo.tracing.null_tracer import NullTracer


class _EmptyThenAnswerProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.context_window = 32000

    async def complete(self, messages, tools, stream_callback=None):
        self.calls += 1
        content = "" if self.calls == 1 else "Non-empty answer"
        return ModelResponseEvent(
            run_id="provider",
            step_id=0,
            content=content,
            finish_reason="end_turn",
            usage=Usage(input_tokens=1, output_tokens=1),
            tool_calls=(),
        )

    def count_tokens(self, messages):
        return 0

    def annotate_trajectory(self, trajectory) -> None:
        return None


@pytest.mark.asyncio
async def test_first_step_empty_end_turn_retries_once_and_sets_diagnostics():
    cfg = RuntimeBuilder().slot(tool_registry=InMemoryToolRegistry(), tracer=NullTracer()).build()
    runtime = ModelConfig(main=_EmptyThenAnswerProvider()).agentic(cfg)

    result = await runtime.run(BaseTask(description="smoke", max_steps=2))

    assert result.total_steps == 2
    assert (result.final_output or "").strip() == "Non-empty answer"
    slots = (result.task_end.state_snapshot or {}).get("slots") or {}
    assert slots.get("__model_empty_end_turn_seen", {}).get("content") is True
    assert slots.get("__empty_end_turn_recovered", {}).get("content") is True


class _TruncatedThenAnswerProvider(_EmptyThenAnswerProvider):
    async def complete(self, messages, tools, stream_callback=None):
        self.calls += 1
        if self.calls == 2:
            assert messages[-1].role == "user"
            assert "cut off" in messages[-1].content
        return ModelResponseEvent(
            run_id="provider", step_id=0,
            content="partial" if self.calls == 1 else "FINAL ANSWER: 123",
            finish_reason="max_tokens" if self.calls == 1 else "end_turn",
            usage=Usage(input_tokens=1, output_tokens=1), tool_calls=(),
        )


@pytest.mark.asyncio
async def test_anthropic_max_tokens_adds_continuation_before_next_call():
    cfg = RuntimeBuilder().slot(tool_registry=InMemoryToolRegistry(), tracer=NullTracer()).build()
    provider = _TruncatedThenAnswerProvider()
    runtime = ModelConfig(main=provider).agentic(cfg)
    result = await runtime.run(BaseTask(description="smoke", max_steps=3))
    assert result.exit_reason == "done"
    assert result.final_output == "FINAL ANSWER: 123"
    assert provider.calls == 2
