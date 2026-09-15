# Architecture

<p align="center">
  <img src="assets/layerevo_architecture.png" alt="LayerEvo Architecture" width="800"/>
</p>

LayerEvo is two things stacked: a **composable agent runtime** (the execution
substrate every agent version runs on) and a **self-evolution engine** (the
budgeted search that produces new versions). The runtime organizes agent
behavior into **9 orthogonal behavioral dimensions**; the evolution engine
searches over them (L1/L2) and over model parameters (L3).

> 🧩 **Compose** = Model · Context · Memory · Tools · Sandbox
> ⚙️ **Adapt** = Evaluate · Control
> 🚀 **Evolve** = Observe · Train

| Slot | Dimension | What It Controls |
|:----:|-----------|------------------|
| ![1](https://img.shields.io/badge/1-MODEL-00d4ff?style=flat-square) | **Model Selection** | Multi-provider routing + role assignment (main / judge / evaluator) — `ModelConfig`, separate from `RuntimeConfig` |
| ![2](https://img.shields.io/badge/2-CONTEXT-3b82f6?style=flat-square) | **Context Assembly** | System prompt strategy + history truncation + user message wrapping — `processors/context/` |
| ![3](https://img.shields.io/badge/3-MEMORY-a855f7?style=flat-square) | **Memory Management** | Extract → Store → Retrieve with 5 pluggable strategies incl. Light-Memory — `processors/memory/` |
| ![4](https://img.shields.io/badge/4-TOOLS-22c55e?style=flat-square) | **Tool Ecosystem** | Built-in tools + MCP protocol + Skills + filtering — `processors/tools/` + `tools/` |
| ![5](https://img.shields.io/badge/5-SANDBOX-f59e0b?style=flat-square) | **Execution Environment** | Sandbox isolation: Local / Docker / E2B cloud — `sandbox/` |
| ![6](https://img.shields.io/badge/6-EVALUATE-ef4444?style=flat-square) | **Evaluation & Reward** | LLM Judge / SelfVerify / PRM / Benchmark evaluators — `processors/evaluation/` |
| ![7](https://img.shields.io/badge/7-CONTROL-06b6d4?style=flat-square) | **Control & Safety** | 13 processors: loop detection, cost guard, compaction, sycophancy check — `processors/control/` |
| ![8](https://img.shields.io/badge/8-OBSERVE-8b5cf6?style=flat-square) | **Observability** | RunJournal (JSONL) + OpenTelemetry + checkpoints + session recovery — `processors/observability/` |
| ![9](https://img.shields.io/badge/9-TRAIN-ec4899?style=flat-square) | **Training Bridge** | Trajectory → SFT / RL records with token-level annotations — `rl/` |

## Event-Driven Processor Pipeline

All behavior is implemented as **Processors** at 8 hook points:

<p align="center">
  <img src="assets/pipeline_hooks.png" alt="Event-Driven Processor Pipeline" width="800"/>
</p>

Compose with `|` and exhaustive conflict detection:

```python
from layerevo.bundles.coding import make_coding
from layerevo.bundles.reliability import make_reliability

config = (make_coding(working_dir=".") | make_reliability()).build()
# BuilderConflictError if any singleton_group collides — no silent overwrites
```

## Self-Evolution Engine (`layerevo/evolution/`)

The engine runs Algorithm 1 (paper §4.7) on top of the runtime:

```mermaid
flowchart TB
    subgraph substrate["Execution substrate"]
        RT["AgentRuntime.run(task)<br/>runtime loop + processors"]
        AR["BundleArchive<br/>content-addressed versions"]
    end

    subgraph engine["Evolution engine"]
        PR["Cold-start profiler §4.2<br/>strata · stable vs. flaky"]
        PB["Active prober §4.3-4.4<br/>VOI ranking · paired runs"]
        PL["Planner §4.5<br/>beam / MCTS over L1·L2·L3"]
        GT["Promotion gates §4.6<br/>contract · non-inferiority · α-spending"]
        TB["L3 training bridge §6.3<br/>SFT selection · GRPO"]
        LG["Budget ledger §7.5<br/>USD · tokens · GPU-s · steps"]
    end

    PR --> PB --> PL
    PL -->|"L1/L2 patch"| GT
    PL -->|"L3 training"| TB --> GT
    GT -->|"promote"| AR
    GT -->|"retain branch"| AR
    AR --> RT
    RT -->|"EpisodeTrace + costs"| PR
    RT -->|"EpisodeTrace + costs"| PB
    LG -.->|"charges on every step"| PR & PB & PL & GT & TB
    DR["EvolutionDriver §4.7"] --- engine
```

### Three modification layers

| Layer | Object edited | Search operators |
|:-----:|---------------|------------------|
| **L1 · local components** | System prompt, tool descriptions, skills, memory entries | prompt rewrite, tool-schema clarify, skill add/remove |
| **L2 · system organization** | Processor pipeline, memory policy, role structure | processor add/remove/reorder, memory-strategy switch |
| **L3 · model parameters** | Model weights (LoRA-SFT / GRPO) | trajectory SFT, group-relative RL on env reward |

Lower layers are cheap and fast to try; L3 costs real GPU time and is only
triggered when the accumulated evidence justifies it. The planner's layer
prior implements this bias explicitly.

### Version archive & gates

Every candidate is stored as an `AgentBundle` — a content-addressed snapshot
of the full `RuntimeConfig` YAML plus the model binding and any L3 adapter
paths. The archive keeps **branching lineages**: a version that scores lower
today is *retained*, not deleted, because later L3 training may make it the
better base. Promotion to deployable status requires passing the gates:
a functional contract check, non-inferiority on the gate task pool, and a
bounded number of sequential checks with α-spending.

### Host protocol (§6.1)

External agent stacks plug in by implementing six operations —
`capabilities / snapshot / run / validate_patch / apply_to_snapshot /
activate / restore` — in `HostProtocol`. `LocalHost` is the in-process
implementation wrapping `AgentRuntime.run` + `BundleArchive`.

```python
from layerevo.evolution.host import LocalHost

host = LocalHost(model_config, runtime_config)   # archive under .layerevo_evolutions/
bundle = host.snapshot()                          # AgentBundle v0
traces = await host.run(bundle, tasks, split="evolve")
child = host.apply_to_snapshot(bundle, patch)     # isolated candidate
host.activate(child)                              # atomic switch
host.restore(bundle.version)                      # full rollback
```

### Data isolation (§7.3)

Task pools are split into `evolve` / `select` / `gate` / `test` splits before
the run starts. The search only ever sees evolve/select traces; gates consume
the gate pool; the final test split is frozen until the search terminates.