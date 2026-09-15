# Quickstart

## Install

```bash
pip install layerevo
# Development install
pip install -e ".[dev]"
```

After installation, both `layerevo` and `layerevo` commands are available.

## Configure model access

LayerEvo resolves model configuration in this order:

1. `~/.layerevo/model_config.yaml`
2. environment variables (`ANTHROPIC_*`, `OPENAI_*`, `LITELLM_*`)

Common env setup:

```bash
# Anthropic
export ANTHROPIC_API_KEY=sk-ant-...

# OpenAI
export OPENAI_API_KEY=sk-...

# OpenAI-compatible local endpoint
export OPENAI_API_BASE=http://127.0.0.1:8061/v1
export OPENAI_API_KEY=EMPTY
```

## CLI

Interactive mode (default):

```bash
layerevo                                                    # start interactive session
layerevo "Write a Python script that counts words"         # run one task, then stay interactive
layerevo -v                                                 # verbose logs
layerevo --resume <run_id>                                  # resume a previous session
```

Non-interactive mode (print and exit):

```bash
layerevo -p "Write a fizzbuzz"
```

LayerEvo Lab UI:

```bash
cd frontend && npm install && npm run build && cd ..
layerevo lab                                                # opens http://localhost:7861
layerevo lab --port 8080
```

## CLI flags reference

```
layerevo [OPTIONS] [PROMPT]

  -p, --print          Non-interactive: print response and exit
  --max-steps N        Max agent steps (default: 30)
  -v, --verbose        Show structured logs
  --resume RUN_ID      Resume a previous session
  --version
```

## First Python script

```python
import asyncio
from layerevo import BaseTask, RuntimeConfig
from layerevo.core.model_config import ModelConfig
from layerevo.providers.litellm_provider import LiteLLMProvider

async def main():
    model = ModelConfig(main=LiteLLMProvider("claude-sonnet-4-6"))
    runtime = model.agentic(RuntimeConfig())
    result = await runtime.run(BaseTask(description="What is 2 + 2?"))
    print(result.final_output)

asyncio.run(main())
```

## Use an example runtime

```python
from examples.coding.runtime import build_coding
from layerevo.core.model_config import ModelConfig
from layerevo.providers.anthropic_provider import AnthropicProvider

model = ModelConfig(main=AnthropicProvider("claude-sonnet-4-6"))
runtime = model.agentic(build_coding().build())
```

## Custom tool + processor

```python
from layerevo import MultiHookProcessor
from layerevo.tools.base import tool
from layerevo.tools.inmemory import InMemoryToolRegistry
from layerevo.bundles import context, coding
from layerevo.core.builder import RuntimeBuilder
from layerevo.core.model_config import ModelConfig
from layerevo.providers.litellm_provider import LiteLLMProvider

@tool(description="Query the internal knowledge base")
async def kb_search(query: str) -> str:
    return f"results for: {query}"

registry = InMemoryToolRegistry()
registry.register(kb_search)

class CostGuard(MultiHookProcessor):
    async def on_before_model(self, event):
        if event.cumulative_cost_usd >= 1.0:
            raise RuntimeError("cost limit reached")
        yield event

config = (
    RuntimeBuilder()
    .slot(tool_registry=registry)
    .add(CostGuard())
    | context | coding
).build()

runtime = ModelConfig(main=LiteLLMProvider("claude-sonnet-4-6")).agentic(config)
```

Further reading:
- [Composable AgentRuntime](composable_runtime.md)
- [Tools](tools.md)
