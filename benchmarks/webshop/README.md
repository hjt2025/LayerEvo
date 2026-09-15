# WebShop

[WebShop](https://arxiv.org/abs/2207.01206) tests product search under
attribute constraints in a simulated e-commerce environment. It is one of
LayerEvo's main evolution benchmarks (paper §7) — **metrics: official
reward (0–1), success rate**.

## Layout

| File | Purpose |
|------|---------|
| `env.py` | `WebShopSession` — one pinned episode behind `reset()/step()` |
| `task.py` | `WebShopTask` + `load_webshop_tasks()` (session-pinned) |
| `tools.py` | `Act` tool; active session bound per episode via contextvar |
| `runtime.py` | `make_webshop_runtime()` — RuntimeConfig factory |
| `evaluator.py` | `WebShopEvaluator` (post-run scorer), `WebShopEvolutionEvaluator` (evolution `TaskEvaluator`) |
| `prompts/webshop_agent.j2` | System prompt with the WebShop action vocabulary |

## Installation

Follow the [WebShop repo](https://github.com/princeton-nlp/WebShop). Its
environment is not distributed as a pip package, so retain the cloned source
tree on `PYTHONPATH` when running LayerEvo:

```bash
git clone https://github.com/princeton-nlp/WebShop
cd WebShop
./setup.sh -d small  # product data and Lucene search index
export PYTHONPATH="$(pwd):${PYTHONPATH}"
```

## Action interface

```
search[<query>]     run a product search
click[<button>]     click an item, attribute option, pagination, or "buy now"
```

Clicking **buy now** ends the episode; the reward reflects how well the
purchased product matches the instruction's attribute constraints.

## Standalone run

```python
from layerevo.core.model_config import ModelConfig
from layerevo.providers.litellm_provider import LiteLLMProvider
from benchmarks.webshop import WebShopSession, WebShopTask, bind_session, load_webshop_tasks, make_webshop_runtime
import asyncio

runtime_config = make_webshop_runtime()
runtime = ModelConfig(main=LiteLLMProvider("claude-sonnet-4-6")).agentic(runtime_config)

tasks = load_webshop_tasks(session_ids=["1_1", "1_2", "2_1"])

async def main():
    for task in tasks:
        session = WebShopSession(task.session_id)
        task.bind_observation(session.reset())
        with bind_session(session):
            result = await runtime.run(task)
        print(task.task_id, f"reward={session.score:.3f}")

asyncio.run(main())
```

## Evolution usage

```python
from layerevo.evolution.host import LocalHost
from benchmarks.webshop import WebShopEvolutionEvaluator, load_webshop_tasks

host = LocalHost(model_config, make_webshop_runtime())
evaluator = WebShopEvolutionEvaluator(host)
tasks = load_webshop_tasks(session_ids=[...])
traces = await evaluator.evaluate(host.snapshot(), tasks, split="evolve")
```

Tasks are pinned by `session_id` (product + instruction index), so paired
comparisons between candidate versions replay the *same* environment state —
the noise-control requirement of paper §4.3.

## Stratification

Instructions vary in constraint count; use
`make_task_groups_by_difficulty` (short/medium/long by instruction length)
or `layerevo.evolution.evaluator.make_task_groups` keyed on your own
difficulty signal as the strata for cold-start profiling (§4.2).
