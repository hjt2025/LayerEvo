# runtimes: Composition Model

LayerEvo uses explicit separation between model configuration and behavior configuration.

- `ModelConfig`: model selection/routing
- `RuntimeConfig`: behavior pipeline (tools, processors, workspace, tracing)

They are combined only at runtime:

```python
agent = model.agentic(runtime_config)
```

---

## Three behavior layers

```
Processor  ->  Bundle  ->  RuntimeConfig
```

### Layer 1: Processor

`Processor` / `MultiHookProcessor` is the atomic behavior unit.

Examples:

- `LoopDetectionProcessor`
- `ParseRetryProcessor`
- `ToolCallCorrectionLayer`
- `EvaluationProcessor`

### Layer 2: Bundle

A bundle is an unbuilt `RuntimeBuilder` fragment for one capability dimension.

Common built-ins:

- `context`
- `window_mgmt`
- `reliability`
- `coding`
- `control`
- `make_tools(...)`
- `make_execution(...)`

### Layer 3: RuntimeConfig

`RuntimeBuilder(...).build()` creates a final `RuntimeConfig`.

```python
from layerevo.core.builder import RuntimeBuilder
from layerevo.bundles import context, coding

runtime_config = (
    RuntimeBuilder()
    | context
    | coding
).build()
```

---

## Merge and conflict rules

`a | b` merges two builders.

Conflict checks include:

- duplicate `singleton_group` processors
- duplicate tool names
- contradictory `_after` ordering constraints

Processor ordering is controlled by:

- `_order` (ascending)
- `_after` (dependency edges in same order bucket)

---

## Hook routing

RunLoop dispatches events to:

- `processors["*"]`
- `processors[hook_key]`

`MultiHookProcessor` instances are typically added under `"*"` and route internally by event type.

---

## Typical composition patterns

### Minimal assistant

```python
from layerevo.core.builder import RuntimeBuilder
from layerevo.bundles import context, window_mgmt

config = (RuntimeBuilder() | context | window_mgmt).build()
```

### Coding agent

```python
from layerevo.core.builder import RuntimeBuilder
from layerevo.bundles import context, coding

config = (RuntimeBuilder() | context | coding).build()
```

### Add custom guard

```python
from layerevo import MultiHookProcessor
from layerevo.core.builder import RuntimeBuilder
from layerevo.bundles import context

class CostGuard(MultiHookProcessor):
    async def on_before_model(self, event):
        if event.cumulative_cost_usd > 1.0:
            raise RuntimeError("budget exceeded")
        yield event

config = (RuntimeBuilder().add(CostGuard()) | context).build()
```

---

## Tracing and replay

`RunJournal` is the default tracer implementation.
It writes session/event/trace/state artifacts under workspace `sessions/` and supports resume via session state checkpoints.

For details:

- [Processors](processors.md)
- [Trajectory](trajectory.md)
- [Composable AgentRuntime Guide](../guide/composable_runtime.md)
