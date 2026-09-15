"""RuntimeBuilder-based configuration for tau2-bench.

Uses LayerEvo's RuntimeBuilder to configure the LLM provider and
context assembly pipeline.

tau2 owns the simulation loop (user simulator, tool execution, evaluation).
The AgentRuntime provides the per-step infrastructure: context assembly via
SystemPromptProcessor + TokenBudgetProcessor and model calls via the
appropriate provider (AnthropicProvider or LiteLLMProvider).

Usage::

    from benchmarks.tau2.runtime import make_tau2_runtime

    # Anthropic format (via AnthropicProvider)
    config = make_tau2_runtime(
        model="anthropic/claude-haiku-4-5-20251001",
        api_base=os.environ.get("ANTHROPIC_API_BASE"),
    )

    # OpenAI-compatible format (via LiteLLMProvider)
    config = make_tau2_runtime(
        model="claude-haiku-4-5-20251001",
        api_base=os.environ.get("OPENAI_API_BASE"),
    )
"""

from __future__ import annotations

from typing import Any

from layerevo.core.builder import RuntimeBuilder
from layerevo.core.runtime import RuntimeConfig
from layerevo.processors.context.system_prompt import SystemPromptProcessor
from layerevo.processors.control.token_budget import TokenBudgetProcessor
from layerevo.processors.context.strategies.system_prompt.null import (
    NullSystemPromptBuilder,
)
from layerevo.tracing.journal import RunJournal
from .policy_hint import PolicyHintProcessor

_ANTHROPIC_PREFIXES = ("anthropic/", "claude-")


def make_tau2_provider(
    model: str,
    api_base: str | None = None,
    api_key: str = "EMPTY",
    extra_headers: dict | None = None,
    extended_thinking: bool = False,
    thinking_budget_tokens: int = 8000,
    timeout: float | None = None,
) -> Any:
    """Build an LayerEvo model provider from a model identifier.

    Args:
        model: Model identifier.
               Anthropic format: ``"anthropic/claude-haiku-4-5-20251001"``
               OpenAI format:    ``"claude-haiku-4-5-20251001"``
        api_base: Optional API endpoint override.
                  Anthropic format: set ``ANTHROPIC_API_BASE`` env var.
                  OpenAI format: set ``OPENAI_API_BASE`` env var.
        api_key: API key (default ``"EMPTY"`` for proxy setups).
        extra_headers: Extra HTTP headers.
        extended_thinking: Enable extended thinking (AnthropicProvider only).
        thinking_budget_tokens: Token budget for thinking (default 8000).

    Returns:
        AnthropicProvider or LiteLLMProvider instance.
    """
    is_anthropic = any(model.startswith(p) for p in _ANTHROPIC_PREFIXES)

    if is_anthropic:
        from layerevo.providers.anthropic_provider import AnthropicProvider

        sdk_model = model[len("anthropic/") :] if model.startswith("anthropic/") else model
        prov_kwargs: dict[str, Any] = {}
        if api_key and api_key != "EMPTY":
            prov_kwargs["api_key"] = api_key
        if api_base:
            prov_kwargs["base_url"] = api_base
        prov_kwargs["default_headers"] = extra_headers or {}
        if timeout is not None:
            prov_kwargs["timeout"] = timeout
        return AnthropicProvider(
            model=sdk_model,
            extended_thinking=extended_thinking,
            thinking_budget_tokens=thinking_budget_tokens,
            **prov_kwargs,
        )
    else:
        from layerevo.providers.litellm_provider import LiteLLMProvider

        prov_kwargs = {}
        if api_key and api_key != "EMPTY":
            prov_kwargs["api_key"] = api_key
        if api_base:
            prov_kwargs["api_base"] = api_base
        if extra_headers:
            prov_kwargs["extra_headers"] = extra_headers
        return LiteLLMProvider(model=model, **prov_kwargs)


def make_tau2_runtime(
    model: str,
    api_base: str | None = None,
    api_key: str = "EMPTY",
    logs_dir: str = "runs",
    tool_registry: Any = None,
    extra_headers: dict | None = None,
    policy_hints: bool = False,
) -> RuntimeConfig:
    """Build a RuntimeConfig for tau2-bench using RuntimeBuilder.

    tau2 manages the simulation loop (user simulator, tool execution,
    evaluation).  The AgentRuntime provides:

    - **SystemPromptProcessor** (NullSystemPromptBuilder) — tau2 owns the system prompt
    - **TokenBudgetProcessor** for hard context-window safety
    - **RunJournal** for writing JSONL logs to ``logs_dir/{run_id}/``

    Note: the model provider is built separately via ``make_tau2_provider``
    and passed to ``ModelConfig(main=provider).agentic(config)`` to create
    the runnable ``AgentRuntime``.

    No cross-session memory is used: ``AgentState.oh_state`` (the LayerEvo
    ``State`` object) is kept alive across all ``AgentRuntime.run()`` resume calls
    and serves as the authoritative conversation history.

    Args:
        model: Model identifier (used only for provider-type detection).
        api_base: Optional API endpoint override.
        api_key: API key (default ``"EMPTY"`` for proxy setups).
        logs_dir: Directory for JSONL trace logs (default: ``"runs"``).
        tool_registry: Pre-built ``InMemoryToolRegistry`` with stub tools.
        extra_headers: Extra HTTP headers.
        policy_hints: If True, insert ``PolicyHintProcessor`` (order=2) into the
                      pipeline.

    Returns:
        RuntimeConfig with context assembly processor and tracer (no model).
    """
    builder = (
        RuntimeBuilder()
        .slot(tracer=RunJournal(base_dir=logs_dir, export_jsonl=True))
        .add(SystemPromptProcessor(NullSystemPromptBuilder()))
        .add(TokenBudgetProcessor())
    )
    if policy_hints:
        builder = builder.add(PolicyHintProcessor())
    if tool_registry is not None:
        builder = builder.slot(tool_registry=tool_registry)
    return builder.build()
