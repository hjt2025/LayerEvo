# ALFWorld

[ALFWorld](https://arxiv.org/abs/2010.03768) tests text-based interactive
planning and state management: household tasks (pick & place, examine under
light, heat/cool/clean) expressed as TextWorld games. It is one of LayerEvo's
main evolution benchmarks (paper §7) — **metrics: success rate, environment
step count**.

## Layout

| File | Purpose |
|------|---------|
| `env.py` | `AlfWorldSession` — one isolated episode behind `reset()/step()` |
| `task.py` | `AlfWorldTask` + `load_alfworld_tasks()` |
| `tools.py` | `Act` tool; active session bound per episode via contextvar |
| `runtime.py` | `make_alfworld_runtime()` — RuntimeConfig factory |
| `evaluator.py` | `AlfWorldEvaluator` (post-run scorer), `AlfWorldEvolutionEvaluator` (evolution `TaskEvaluator`) |
| `prompts/alfworld_agent.j2` | System prompt with the ALFWorld action vocabulary |

## Installation

```bash
pip install alfworld          # or: uv pip install alfworld
alfworld-download             # downloads data + base config to ~/alfworld
export ALFWORLD_DATA=~/alfworld
```

## Standalone run

```python
from layerevo.core.model_config import ModelConfig
from layerevo.providers.litellm_provider import LiteLLMProvider
from benchmarks.alfworld import AlfWorldSession, AlfWorldTask, bind_session, load_alfworld_tasks, make_alfworld_runtime
import asyncio

runtime_config = make_alfworld_runtime()
runtime = ModelConfig(main=LiteLLMProvider("claude-sonnet-4-6")).agentic(runtime_config)

tasks = load_alfworld_tasks(split="valid_unseen", max_tasks=10)

async def main():
    for task in tasks:
        session = AlfWorldSession(task.game_file)
        task.description = session.reset()
        with bind_session(session):
            result = await runtime.run(task)
        print(task.task_id, "won" if session.won else "failed", session.n_steps)

asyncio.run(main())
```

## Evolution usage

`AlfWorldEvolutionEvaluator` implements the evolution `TaskEvaluator`
protocol and drives the full §4 loop with the host:

```python
from layerevo.evolution.host import LocalHost
from layerevo.evolution.bundle import AgentBundle
from benchmarks.alfworld import AlfWorldEvolutionEvaluator, load_alfworld_tasks

host = LocalHost(model_config, make_alfworld_runtime())
evaluator = AlfWorldEvolutionEvaluator(host)
tasks = load_alfworld_tasks(split="valid_unseen", max_tasks=20)
traces = await evaluator.evaluate(host.snapshot(), tasks, split="evolve")
```

Each episode gets a fresh single-game session, so paired comparisons between
candidate versions are fair (same game file, same reset).

## Stratification

ALFWorld task types (`pick_and_place_simple`, `look_at_obj_in_light`, …) are
the natural strata for cold-start profiling (§4.2). Group with
`make_task_groups_by_type` or `layerevo.evolution.evaluator.make_task_groups`
keyed on `task.task_type`.