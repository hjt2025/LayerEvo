# LayerEvo — Agent Implementation Guide

This file is for AI coding assistants (Claude Code, Cursor, Copilot, etc.) implementing
features with LayerEvo. Read this before generating any code.

---

## What LayerEvo is

A composable Python runtime for running LLM agents and collecting training trajectories.
Core loop: `AgentRuntime.run(task)` → `run_loop()` → `StatefulTrajectory` + `RunResult`.

```
User request
    │
    ▼
AgentRuntime.run(BaseTask)
    │
    ▼
run_loop()
    ├── Processors assemble context → messages sent to model
    ├── provider.complete() → ModelResponseEvent
    ├── tool_registry.execute() → ToolResultEvent
    └── EvaluationProcessor → backfill trajectory rewards
    │
    ▼
RunResult
    ├── .final_output    (str)
    ├── .exit_reason     ("done" | "budget_exceeded" | "loop_detected" | "error")
    ├── .trajectory      (StatefulTrajectory — all steps with rewards)
    └── .eval_result     (EvalResult — passed, score, reward)
```

---

## Canonical imports

```python
from layerevo import AgentRuntime, BaseTask, RuntimeConfig, MultiHookProcessor
from layerevo.core.model_config import ModelConfig
from layerevo.providers.litellm_provider import LiteLLMProvider
from layerevo.providers.anthropic_provider import AnthropicProvider
from layerevo.tools.inmemory import InMemoryToolRegistry
from layerevo.tools.base import tool
from layerevo.core.builder import RuntimeBuilder
from layerevo.bundles.context import make_context
from layerevo.bundles import context, coding, control
from layerevo.processors.memory.strategies.sliding_window import SlidingWindowMemory
from layerevo.processors.control.cost_guard import CostGuardProcessor
from layerevo.processors.control.loop_detection import LoopDetectionProcessor
from layerevo.tracing.journal import RunJournal
from layerevo.workspace.workspace import Workspace
```

---

## Two composition points

LayerEvo splits configuration into two independent objects:

- **`RuntimeConfig`** — behavior pipeline (tools, workspace, processors). **No model.**
- **`ModelConfig`** — model binding (which provider to call, optional named slots).

```python
# Build the behavior pipeline
runtime_config = (RuntimeBuilder() | context | coding).build()

# Bind a model and get a runnable AgentRuntime
model = ModelConfig(main=LiteLLMProvider("claude-sonnet-4-6"))
runtime = model.agentic(runtime_config)

# Shorthand: provider.agentic(config)
runtime = LiteLLMProvider("claude-sonnet-4-6").agentic(runtime_config)
```

**Never** pass `model_provider` to `RuntimeConfig` — that field does not exist.

---

## Running a task

```python
runtime = ModelConfig(main=LiteLLMProvider("claude-sonnet-4-6")).agentic(runtime_config)

result = await runtime.run(BaseTask(
    description="Write a hello-world Flask app",
    success_criteria="contains app.run()",
    max_steps=20,
    token_budget=80_000,
    max_cost_usd=0.50,
))

result.final_output       # str
result.exit_reason        # "done" | "budget_exceeded" | "loop_detected" | "error"
result.trajectory         # StatefulTrajectory
```

---

## Common implementation patterns

### Pattern 1: Custom tool

```python
from layerevo.tools.base import tool
from layerevo.tools.inmemory import InMemoryToolRegistry

@tool(description="Query the internal knowledge base")
async def kb_search(query: str, top_k: int = 5) -> str:
    results = await my_vector_db.search(query, k=top_k)
    return "\n".join(r.text for r in results)

registry = InMemoryToolRegistry()
registry.register(kb_search)

runtime_config = RuntimeBuilder().slot(tool_registry=registry).build()
runtime = ModelConfig(main=LiteLLMProvider("claude-sonnet-4-6")).agentic(runtime_config)
```

### Pattern 2: Custom processor (single hook)

```python
from layerevo.core.processor import before_tool

@before_tool
async def audit(event):
    await audit_log.write(event.tool_name, event.tool_input)
    yield event

runtime_config = (
    RuntimeBuilder()
    .add(audit)
    | context
).build()
```

### Pattern 3: Multi-hook processor (register under `"*"`)

One object, multiple hooks, one registration:

```python
from layerevo import MultiHookProcessor

class LifecycleLogger(MultiHookProcessor):
    async def on_before_model(self, event):
        print(f"→ model step={event.step_id}")
        yield event

    async def on_step_end(self, event):
        print(f"← step={event.step_id} tokens={event.cumulative_tokens}")
        yield event

    async def on_task_end(self, event):
        print(f"✓ exit={event.exit_reason} total={event.total_tokens}")
        yield event

runtime_config = (
    RuntimeBuilder()
    .add(LifecycleLogger())
    | context
).build()
```

### Pattern 4: Custom memory backend

Implement the `BaseMemory` protocol:

```python
from layerevo.processors.memory.strategies.base import BaseMemory
from layerevo.core.events import Message

class PostgresMemory(BaseMemory):
    async def add(self, messages: list[Message]) -> None: ...
    async def retrieve(self, query: str, k: int = 10) -> list[Message]: ...
    async def compress(self, messages: list[Message], budget: int) -> list[Message]:
        return messages[-budget:]
    async def persist(self) -> None: ...
    async def load(self, run_id: str) -> list[Message]: ...

runtime_config = (
    RuntimeBuilder()
    | make_context(memory=PostgresMemory())
).build()
```

### Pattern 5: Interrupt / resume (human-in-the-loop)

```python
task = BaseTask(
    description="Send a status update to the team Slack",
    interrupt_on=["send_message"],     # pause BEFORE executing this tool
)
result = await runtime.run(task)

if result.is_interrupted:
    tc = result.interrupted_at         # ToolCall
    print(f"About to call: {tc.name}({tc.input})")
    if input("Approve? [y/n] ") == "y":
        result2 = await runtime.run(task, resume_state=result.resume_state)
```

### Pattern 6: Workspace isolation

```python
from layerevo.workspace.workspace import Workspace
from layerevo.tools.builtin import build_default_tools
from pathlib import Path

ws = Workspace(root=Path("/tmp/agent-work"), agent_id="demo", mode="isolated")
runtime_config = (
    RuntimeBuilder()
    .slot(workspace=ws, tool_registry=build_default_tools())
    | context
).build()
runtime = ModelConfig(main=LiteLLMProvider("claude-sonnet-4-6")).agentic(runtime_config)
```

### Pattern 7: Collect training data

```python
result = await runtime.run(task)
if result.eval_result and result.eval_result.passed:
    records = result.trajectory.to_training_records()
    # records: list[dict] — one per step, OpenAI chat format + reward
```

### Pattern 8: Multi-turn chat

```python
model = ModelConfig(main=LiteLLMProvider("openai/gpt-4o"))
runtime = model.agentic((RuntimeBuilder() | context).build())

while True:
    msg = input("> ").strip()
    if not msg:
        break
    result = await runtime.run(BaseTask(description=msg))
    print(result.final_output)
```

### Pattern 9: Custom context assembly

Use `make_context()` to compose context processors:

```python
from layerevo.bundles.context import make_context
from layerevo.processors.context.strategies.system_prompt.null import NullSystemPromptBuilder
from layerevo.processors.memory.strategies.sliding_window import SlidingWindowMemory

runtime_config = (
    RuntimeBuilder()
    | make_context(
        system_builder=NullSystemPromptBuilder(),
        memory=SlidingWindowMemory(n=20),
    )
).build()
```

---

## Benchmark task adapter (recipe/)

Third-party benchmark libraries go in `recipe/`, never in `layerevo/`.
Use absolute imports inside recipe files:

```python
# recipe/my_bench/runtime.py
from layerevo import BaseTask, RuntimeConfig
from layerevo.core.builder import RuntimeBuilder

def make_my_bench_runtime() -> RuntimeConfig:
    from layerevo.bundles import context, coding
    return (RuntimeBuilder() | context | coding).build()
```

```python
# recipe/my_bench/runner.py
from layerevo.core.model_config import ModelConfig
from layerevo.providers.litellm_provider import LiteLLMProvider
from .runtime import make_my_bench_runtime

model = ModelConfig(main=LiteLLMProvider("claude-sonnet-4-6"))
runtime = model.agentic(make_my_bench_runtime())
```

---

## Key files to read when implementing features

| Feature | Read these files |
|---------|-----------------|
| Custom tool | `layerevo/tools/base.py`, `layerevo/tools/inmemory.py` |
| Custom processor (single hook) | `layerevo/core/processor.py` (hook decorators) |
| Multi-hook processor | `layerevo/core/processor.py` (`MultiHookProcessor`) |
| Custom memory | `layerevo/processors/memory/strategies/base.py` |
| Context assembly | `layerevo/bundles/context.py`, `layerevo/processors/context/` |
| ModelConfig | `layerevo/core/model_config.py` |
| RuntimeBuilder | `layerevo/core/builder.py` |
| Training data | `layerevo/core/trajectory.py` (`StatefulTrajectory.to_training_records`) |
| Multi-agent | `layerevo/tools/spawn_subagent.py`, `layerevo/workspace/factory.py` |
| Run loop internals | `layerevo/core/runloop.py` |
| CLI extension | `layerevo/cli.py` |
| RL format integration | `recipe/slime/` |

---

## Constraints and rules

### GPU scheduling preference

Use both the local and remote GPU by default for training and inference, as
requested by the user. Training should use the distributed backend across both
machines. Inference should run identical model replicas on both machines and
distribute tasks between them. Preserve completed experiment results when changing
scheduling and resume pending tasks. Use a single GPU only when the user explicitly
requests it or a concrete resource conflict prevents using both; report the conflict.

1. **Core never imports third-party benchmark libs.** Benchmark adapters belong in
   `recipe/<name>/`. Core (`layerevo/`) may only import from stdlib and its own package.

2. **Model goes in `ModelConfig`, not `RuntimeConfig`.** `RuntimeConfig` has no
   `model_provider` field. Always build with `ModelConfig(main=...).agentic(runtime_config)`.

3. **Tool names are PascalCase** — `Bash`, `Read`, `Write`, `Edit`, `Glob`, `Grep`,
   `WebSearch`, `WebFetch`, `Browser`. Match exactly when referencing in allowlists, prompts,
   or `interrupt_on`.

4. **`finish_reason`** from OpenAI-compatible models is `"stop"`. From Anthropic it is
   `"end_turn"`. The RunLoop handles both — don't add provider-specific checks elsewhere.

5. **`RunJournal` writes JSONL traces** on each run. Pass `silent=True` to suppress
   console output. Use `runtime_config.copy(tracer=RunJournal())` to wire it in.

6. **Model defaults come from model config/env vars.** CLI resolves model config from
   config YAML, `~/.layerevo/model_config.yaml`, then provider env vars
   (`ANTHROPIC_*`, `OPENAI_*`, `LITELLM_*`).

7. **Processors are ordered** within each hook. Earlier processors run first. A processor
   that yields nothing blocks all subsequent processors and the hook action itself.

8. **`state.slots`** is a free-form key-value store for agent-specific runtime state.
   Use `state.set_slot(key, slot_type, content)` and `state.get_slot(key)`.

---

## What NOT to do

- Do not pass `model_provider` to `RuntimeConfig` or `RuntimeConfig.copy()` — the field
  does not exist. Use `ModelConfig(main=provider).agentic(runtime_config)`.
- Do not `from layerevo.presets import ...` — the presets module is empty. Use
  `RuntimeBuilder() | context | coding` or `RuntimeConfig.from_yaml(yaml_str)`.
- Do not call `runtime_config.copy(processors={"key": [proc]})` to *append* processors —
  this replaces the entire hook list. Use `{**runtime_config.processors, "key": [...existing, proc]}`.
- Do not register the same `MultiHookProcessor` instance under multiple hook keys — register it
  once under `"*"` and let it dispatch internally via `on_*` methods.
- Do not access `result.task_end.messages` — messages live on `result.trajectory.steps`.
- Do not add `finish_reason == "end_turn"` checks in new code — use
  `finish_reason in ("end_turn", "stop")` to support both Anthropic and OpenAI models.
- Do not write documentation files unless asked.
- Do not add type annotations or docstrings to code you didn't change.
