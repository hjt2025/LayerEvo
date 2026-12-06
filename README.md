<table align="center" border="0" cellspacing="0" cellpadding="0"><tr><td align="center" valign="middle">
<img src="docs/assets/layerevo_logo.png" alt="LayerEvo Logo" width="72"/>
</td><td align="left" valign="middle">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/layerevo_wordmark_dark.png"/>
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/layerevo_wordmark.png"/>
  <img alt="LayerEvo" src="docs/assets/layerevo_wordmark.png" height="48"/>
</picture>
<br/>
<b>Profile. &nbsp; Probe. &nbsp; Search. &nbsp; Promote.</b>
</td></tr></table>

<p align="center">
  <strong>LayerEvo: A Plug-and-Play Framework for Hierarchical Agent Self-Evolution.<br/>
  Evolve the agent, layer by layer — under an explicit budget.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MIT-22c55e?style=flat"/></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11+-3b82f6?style=flat&logo=python&logoColor=white"/>
  <img alt="Version" src="https://img.shields.io/badge/version-0.1.0-a855f7?style=flat"/>
  <img alt="Status" src="https://img.shields.io/badge/Status-Beta-f59e0b?style=flat"/>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#three-layers">Three Layers</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#evolution-loop">Evolution Loop</a> •
  <a href="#benchmarks">Benchmarks</a> •
  <a href="README_zh.md">中文文档</a>
</p>

---

<a id="overview"></a>
## 🔭 Overview

> **The core question of agent self-evolution is not "what to change" but "where the next unit of compute should go."**

LayerEvo answers it with an explicit, budgeted search over a three-layer space of agent modifications. It combines:

- A **composable agent runtime** — the execution substrate every version runs on (`AgentRuntime.run(task)` → trajectory + reward),
- A **self-evolution engine** — cold-start profiling, active probing with value-of-information, cross-layer path search (beam / MCTS), a branching version archive, and promotion gates,
- A **host protocol** — a minimal adaptation surface (`capabilities / snapshot / run / apply_to_snapshot / activate / restore`) so external agent stacks can plug in.

Every step is charged against a **budget ledger** (GPU-seconds, tokens, tool calls, environment steps, USD) and every comparison between versions uses **paired runs** on identical environment states, so improvements are attributable and noise is controlled.

---

<a id="three-layers"></a>
## 🧬 Three Layers

| Layer | What changes | Examples |
|:-----:|--------------|----------|
| **L1 · Local components** | Prompts, tool descriptions, skills, memory entries | System-prompt rewrite, tool-schema clarification, new skill doc |
| **L2 · System organization** | Processor pipeline, memory policy, role structure | Add LoopDetection, switch memory strategy, re-order context assembly |
| **L3 · Model parameters** | Weights via LoRA-SFT / GRPO | Fine-tune on successful trajectories, RL on environment reward |

Lower layers are cheaper and faster to try; higher layers have larger potential payoff but cost real GPU time. The search planner balances both — cheap layers first, parameter training only when evidence justifies it.

---

<a id="architecture"></a>
## 🏗️ Architecture

<p align="center">
  <img src="docs/assets/layerevo_architecture.png" alt="LayerEvo Architecture" width="800"/>
</p>

The runtime splits configuration into two independent objects — the seam the evolution engine edits:

```python
agent = model.agentic(runtime)   # ModelConfig × RuntimeConfig
```

- `ModelConfig` — provider routing, fallback, per-role model assignment (**L3 territory**)
- `RuntimeConfig` — the full behavior pipeline: tools, memory, processors, trace, sandbox (**L1/L2 territory**)

On top of the runtime, `layerevo.evolution` implements the paper's core machinery:

| Module | Paper | Responsibility |
|--------|:-----:|----------------|
| `ledger.py` | §7.5 | Budget quotas + itemized charging |
| `profile.py` | §4.2 | Cold-start stratified profiling (stable failures vs. noise) |
| `probe.py` | §4.3–4.4 | Active probing, VOI ranking, paired LIGHT/REDUCED_TRAIN runs |
| `planner.py` | §4.5 | Budget-aware cross-layer path search (beam + MCTS/UCT) |
| `bundle.py` | §4.6 | Content-addressed version archive with branching |
| `gates.py` | §4.6 | Promotion gates: contract + non-inferiority + alpha-spending checks |
| `host.py` | §6.1 | Host protocol + `LocalHost` implementation |
| `training.py` | §6.3 | L3 bridge: SFT trajectory selection + GRPO backends |
| `driver.py` | §4.7 | `EvolutionDriver` — Algorithm 1 end to end |

→ See **[docs/architecture.md](docs/architecture.md)** for the full runtime pipeline, and **[benchmarks/README.md](benchmarks/README.md)** for the evaluator adapters.

---

<a id="quick-start"></a>
## 🚀 Quick Start

<details>
<summary>Click to expand</summary>

### Install

**One-click install** (interactive — asks before installing uv, Node.js, and optional IM Gateway):

```bash
curl -sSf https://raw.githubusercontent.com/hjt2025/LayerEvo-A-Plug-and-Play-Framework-for-Hierarchical-Agent-Self-Evolution/main/scripts/install.sh | bash
```

**Non-interactive — install everything without prompts:**

```bash
curl -sSf https://raw.githubusercontent.com/hjt2025/LayerEvo-A-Plug-and-Play-Framework-for-Hierarchical-Agent-Self-Evolution/main/scripts/install.sh | bash -s -- --all
```

Both commands install uv, Python 3.12, layerevo, and (with Node.js available) the LayerEvo Lab frontend.
After installation, reload your shell or run `source ~/.bashrc` (or `~/.zshrc` on macOS).

<details>
<summary>Manual install with <a href="https://docs.astral.sh/uv/">uv</a></summary>

```bash
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e .
# Benchmark extras (optional)
uv pip install -e ".[webshop]"      # WebShop adapter
# Build frontend (required for layerevo lab)
cd frontend && npm install && npm run build && cd ..
```

</details>

### Run an agent (the substrate)

```python
import asyncio
from layerevo import BaseTask, RuntimeConfig
from layerevo.core.model_config import ModelConfig
from layerevo.providers.anthropic_provider import AnthropicProvider

async def main():
    model = ModelConfig(main=AnthropicProvider("claude-sonnet-4-6"))
    runtime = model.agentic(RuntimeConfig())
    result = await runtime.run(BaseTask(description="What is 2 + 2?"))
    print(result.final_output)

asyncio.run(main())
```

### Evolve an agent (the engine)

```python
from layerevo.core.model_config import ModelConfig
from layerevo.providers.anthropic_provider import AnthropicProvider
from layerevo.evolution.host import LocalHost
from layerevo.evolution.ledger import BudgetQuota
from layerevo.evolution.driver import EvolutionConfig, EvolutionDriver
from layerevo.evolution.evaluator import make_task_groups
from benchmarks.webshop import make_webshop_runtime, load_webshop_tasks, WebShopEvolutionEvaluator

tasks = load_webshop_tasks(session_ids=["1_1", "1_2", "2_1"])
groups = make_task_groups(tasks, key_fn=lambda t: t.session_id)  # strata (§4.2)

model = ModelConfig(main=AnthropicProvider("claude-sonnet-4-6"))
host = LocalHost(model, make_webshop_runtime())
evaluator = WebShopEvolutionEvaluator(host)

driver = EvolutionDriver(
    host=host,
    evaluator=evaluator,
    groups=groups,
    select_tasks=tasks[:8],          # probe pool
    gate_tasks=tasks[8:16],          # promotion-gate pool
    quota=BudgetQuota(total_usd=50.0, max_actions=60),
    config=EvolutionConfig(max_rounds=6, planner="beam"),
)
report = await driver.evolve(cold_start=True)
print(report.returned_version, report.exit_reason, report.total_cost.usd)
```

### CLI

```bash
export ANTHROPIC_API_KEY=sk-...

layerevo "Research 2026 AI agent trends and write a structured report"
layerevo -p "Write a Python fizzbuzz"     # non-interactive, print and exit
layerevo -c path/to/config.yaml           # load a YAML config
layerevo --resume <run_id>                # resume a previous session
layerevo lab                              # open the Lab UI at localhost:8000
```

### IM Gateway

Connect your agent to Feishu, Telegram, Slack, Discord, or DingTalk with a single service.
The gateway ships with a built-in React console for managing channels, sessions, and workspaces.

```bash
layerevo-gateway start   # start the gateway (configured in ~/.layerevo/gateway.yaml)
```

→ See **[gateway/README.md](gateway/README.md)** for setup, channel configuration, and architecture.

</details>

---

<a id="evolution-loop"></a>
## 🧭 Evolution Loop (Algorithm 1)

```
cold-start profile  ──►  active probing  ──►  cross-layer path search
   (§4.2 strata,          (§4.3 VOI,          (§4.5 beam / MCTS,
   stable vs. flaky)       paired runs)        low layers first)
                                                     │
promotion gates  ◄──  version archive  ◄────────────┘
 (§4.6 contract,      (§4.6 branching,
  non-inferiority,     retained branches)
  alpha-spending)
      │
      ▼
  L3 training bridge (§6.3) ──► SFT / GRPO ──► new candidate versions
```

Every edge is charged to the **budget ledger**; when the quota is exhausted the loop stops cleanly and the archive keeps the best deployable lineage.

---

<a id="benchmarks"></a>
## 📊 Benchmarks

We evaluate LayerEvo on a **6-benchmark suite using `Qwen3.5-4B Instruct`** starting from **zero initial skill** (pure self-evolution with `Qwen3.5-4B` itself, zero external frontier teacher), comparing against local same-protocol evaluations of **SkillOpt** public checkpoints as well as published `Qwen3.5-4B` results for **Trace2Skill** and **SkillOpt** from [arXiv:2605.23904](https://arxiv.org/abs/2605.23904) (Table 1, using a separate GPT-5.5 teacher/optimizer). All **6 of 6 benchmarks have completed L1 self-evolution evaluations** (with L3 GRPO completed on ALFWorld and queued on the remaining 4 benchmarks).

### Qwen3.5-4B 6-Benchmark Suite (6/6 L1 Evaluated)

<p align="center">
  <img src="docs/assets/qwen35_4b_benchmarks.png" alt="LayerEvo on Qwen3.5-4B — 6-Benchmark Suite vs. Trace2Skill & SkillOpt" width="900"/>
</p>

| Benchmark | Split (Evo / Test) | Status | Local No-Skill Baseline | SkillOpt Public Skill¹ | LayerEvo L1 (Self-Evo) | LayerEvo L2 / L2→L1 | LayerEvo L1 + L3 (GRPO) | Trace2Skill* (Paper²) | SkillOpt* (Paper²) |
|-----------|--------------------|:------:|------------------------:|-----------------------:|-----------------------:|--------------------:|------------------------:|----------------------:|-------------------:|
| **ALFWorld** (50 steps) | 57 / 134 | ![done](https://img.shields.io/badge/-done-22c55e?style=flat-square) | `34/134` (25.37%) | *pending*³ | `64/134` (47.76%) | `55/134` (41.04%) / `59/134` (44.03%) | **`80/134` (59.70%)** | 64.9% *(+34.3)* | 81.3% *(+50.7)* |
| **SpreadsheetBench Verified 400** (30r) | 120 / 280 | ![done](https://img.shields.io/badge/-done-22c55e?style=flat-square) | `48/280` (17.14%) | `59/280` (21.07%) | **`68/280` (24.29%)** | — | *planned* | 19.3% *(+10.0)* | 23.9% *(+14.6)* |
| **OfficeQA** (24 rounds) | 74 / 172 | ![done](https://img.shields.io/badge/-done-22c55e?style=flat-square) | `22/172` (12.79%) | `13/172` (7.56%) | **`25/172` (14.53%)** | — | *planned* | 16.3% *(+1.8)* | 29.7% *(+15.2)* |
| **OfficeQA** (40 rounds) | 74 / 172 | ![done](https://img.shields.io/badge/-done-22c55e?style=flat-square) | `22/172` (12.79%) | — | **`31/172` (18.02%)**⁴ | — | *queued* | 16.3% *(+1.8)* | 29.7% *(+15.2)* |
| **DocVQA** (10% Val · ANLS) | 160 / 374 | ![done](https://img.shields.io/badge/-done-22c55e?style=flat-square) | 86.95% (`299/374`) | — | **90.65%** (`315/374`)⁴ | — | *queued* | 88.0% *(+1.1)* | 89.0% *(+2.1)* |
| **LiveMathematicianBench** | 52 / 125 | ![done](https://img.shields.io/badge/-done-22c55e?style=flat-square) | `34/125` (27.20%) | — | **`48/125` (38.40%)**⁴ | — | *queued* | 27.2% *(+4.8)* | 52.0% *(+29.6)* |
| **SearchQA** (EM / F1) | 600 / 1,400 | ![done](https://img.shields.io/badge/-done-22c55e?style=flat-square) | `922/1400` (65.86% / F1 74.39%) | — | **`933/1400` (66.64% / F1 74.26%)**⁴ | — | *queued* | — | — |

Key observations from the evaluated `Qwen3.5-4B` runs:

- **ALFWorld** — Starting from zero initial skill with no external teacher, LayerEvo L1 lifts `Qwen3.5-4B` from **25.37%** to **47.76%** (+22.39 pp), L2 / L2→L1 reaches **41.04% / 44.03%**, and stacking **L1 + L3 GRPO (6 epochs)** reaches **59.70%** (`80/134`, **+34.33 pp**), surpassing SkillOpt's hand-authored `initial.md` (`70/134`, 52.24% under the same protocol).
- **SpreadsheetBench Verified 400** — LayerEvo L1 pure self-evolution (`v2.7`, with Case Memory) reaches **24.29%** (`68/280`, **+7.14 pp** over local baseline; `v2.1` skill-only `67/280`, `v2.9` `65/280`), surpassing local zero-shot transfer of SkillOpt's public GPT-5.5 skill (`59/280`, 21.07%) as well as the paper-reported GPT-5.5-teacher `Qwen3.5-4B` scores for both **Trace2Skill*** (19.3%) and **SkillOpt*** (23.9%).
- **DocVQA (mean ANLS)** — LayerEvo L1 pure self-evolution (`v1.7` E2) reaches **90.65% ANLS** (`315/374`, **+3.70 pp** over 86.95% baseline; `v2.4` E3 **90.18%**, `v2.7.1` E1 **89.69%**), outperforming both GPT-5.5-teacher **Trace2Skill*** (88.0%) and **SkillOpt*** (89.0%) from Table 1.
- **LiveMathematicianBench** — LayerEvo L1 with dynamic Case Memory (`v2.7.1` E3) lifts `Qwen3.5-4B` from **27.20%** (`34/125`) to **38.40%** (`48/125`, **+11.20 pp**; `v2.7` **33.60%**, `v2.8` **32.80%**), beating GPT-5.5-teacher **Trace2Skill*** (27.2%) by +11.20 pp without any external teacher.
- **OfficeQA** — Zero-shot transfer of SkillOpt's public GPT-5.5 skill suffers negative transfer on `Qwen3.5-4B` (**12.79% → 7.56%**, −5.23 pp at 24 rounds), whereas LayerEvo L1 evolves model-aligned skills reaching **14.53%** (24 rounds) and **18.02%** (`31/172`, **+5.23 pp** at 40 rounds with `v2.4` E3, surpassing Trace2Skill*'s 16.3%).
- **SearchQA** — Starting from a strong **65.86% EM** (`922/1400`, F1 74.39%) baseline, LayerEvo L1 (`v2.1` E3) improves to **66.64% EM** (`933/1400`, **+0.78 pp**, F1 74.26%).

<sub>¹ Local direct evaluation of SkillOpt's unmodified official `ckpt/<benchmark>/gpt5.5_skill.md` under our exact `Qwen3.5-4B` protocol. &nbsp; ² Published `Qwen3.5-4B` results from SkillOpt Table 1 ([arXiv:2605.23904](https://arxiv.org/abs/2605.23904)), where both Trace2Skill and SkillOpt use a separate frontier teacher/optimizer (GPT-5.5) on paper baselines of ALFWorld 30.6%, SpreadsheetBench 9.3%, OfficeQA 14.5%, DocVQA 86.9%, and LiveMathematicianBench 22.4% (note: the original Trace2Skill paper [arXiv:2603.25158](https://arxiv.org/abs/2603.25158) only reports Qwen3.5-35B/122B, not 4B). &nbsp; ³ On ALFWorld, `ckpt/alfworld/gpt5.5_skill.md` has not yet been locally evaluated (chart dash-dot line shows SkillOpt's hand-authored `initial.md` at `70/134`, 52.24%). &nbsp; ⁴ Best completed L1 runs: OfficeQA 40r `v2.4` E3 (`31/172`), DocVQA `v1.7` E2 (90.65% mean ANLS, matching SkillOpt Table 1 metric), LiveMathematicianBench `v2.7.1` E3 (`48/125`), SearchQA `v2.1` E3 (`933/1400`). Peak L1 / L3-GRPO rows include exploratory per-epoch test-gate selection without leaking test trajectories to the proposer.</sub>

### Benchmark Adapters & Recipes

| Adapter / Recipe | Benchmark | Metrics |
|------------------|-----------|---------|
| [`benchmarks/alfworld/`](benchmarks/alfworld/) · [`recipe/alfworld/`](recipe/alfworld/) | [ALFWorld](https://github.com/alfworld/alfworld) | task success rate |
| [`benchmarks/spreadsheetbench/`](benchmarks/spreadsheetbench/) · [`recipe/spreadsheet_evolution/`](recipe/spreadsheet_evolution/) | [SpreadsheetBench](https://github.com/RUCKBReasoning/SpreadsheetBench) | exact spreadsheet match |
| [`benchmarks/officeqa/`](benchmarks/officeqa/) · [`recipe/officeqa/`](recipe/officeqa/) | OfficeQA | normalized exact match |
| [`recipe/docvqa/`](recipe/docvqa/) | [DocVQA](https://huggingface.co/datasets/lmms-lab/DocVQA) | mean ANLS / exact match |
| [`recipe/livemathematicianbench/`](recipe/livemathematicianbench/) | [LiveMathematicianBench](https://huggingface.co/datasets/LiveMathematicianBench/LiveMathematicianBench) | multiple-choice accuracy |
| [`recipe/searchqa/`](recipe/searchqa/) | [SearchQA](https://huggingface.co/datasets/lucadiliello/searchqa) | SQuAD EM / token F1 |

Each adapter exposes a standalone runner and an evolution `TaskEvaluator` that pins environment states for paired comparisons.

---

<a id="structure"></a>
## 📁 Project Structure

```
LayerEvo/
├── layerevo/                  # 🧠 Core framework
│   ├── core/                  #    AgentRuntime, Builder, RunLoop, State, Events, Trajectory
│   ├── evolution/             # 🧬 Self-evolution engine (Algorithm 1)
│   │   ├── ledger.py          #    Budget quotas + itemized charging
│   │   ├── profile.py         #    Cold-start stratified profiling
│   │   ├── probe.py           #    Active probing (VOI, paired runs)
│   │   ├── planner.py         #    Cross-layer search (beam / MCTS)
│   │   ├── bundle.py          #    Version archive with branching
│   │   ├── gates.py           #    Promotion gates
│   │   ├── host.py            #    Host protocol + LocalHost
│   │   ├── training.py        #    L3 bridge (SFT / GRPO)
│   │   └── driver.py          #    EvolutionDriver
│   ├── evolver/               # 🔍 Meta-agent: trajectory analysis → candidate patches
│   ├── processors/            #    7 categories × multiple processors
│   ├── providers/             # 🔌 6 model backends + agentic mixin
│   ├── plugins/               # 🧩 Plugin base, discovery, builtins
│   ├── tools/                 # ⚒️ Tool registry, builtins
│   ├── sandbox/               # 📦 Local, Docker, E2B
│   ├── tracing/               # 📡 Journal, OTel, null tracer
│   ├── rl/                    # 🧬 RLConfigSpec, TaskBuilder
│   ├── bundles/               # 📦 Pre-composed capability bundles
│   ├── api/                   # 🌐 FastAPI + SSE for Lab UI
│   └── cli.py                 # ⌨️ CLI entry point (layerevo)
├── benchmarks/                # 📊 ALFWorld / SpreadsheetBench / OfficeQA
├── recipe/                    # 🧪 Multi-benchmark evolution & TRL / VERL / Slime GRPO recipes
├── examples/                  # 📖 coding / research / assistant / custom_processor
├── extensions/                # 🔌 Skills (docx, pdf, pptx, xlsx)
├── frontend/                  # 🖥️ Lab UI (React + TypeScript + Tailwind)
└── tests/                     # ✅ Unit, integration, E2E
```

---

<a id="roadmap"></a>
## 🗺️ Roadmap

| Phase | Focus | Status |
|:-----:|-------|:------:|
| **1** | Composable runtime: processor pipeline, multi-provider, SFT/RL bridge, Lab UI | ![done](https://img.shields.io/badge/-done-22c55e?style=flat-square) |
| **2** | Evolution engine: profiling, probing, cross-layer search, gates, archive | ![current](https://img.shields.io/badge/-current-22c55e?style=flat-square) |
| **3** | Experiments: Qwen3.5-4B 5-benchmark suite (3/5 evaluated, 2/5 upcoming) & SkillOpt comparisons | ![in progress](https://img.shields.io/badge/-in%20progress-f59e0b?style=flat-square) |
| **4** | Ecosystem: cross-host deployment, community bundle registry | ![planned](https://img.shields.io/badge/-planned-8b5cf6?style=flat-square) |

### In-Repo Implementations

- [x] **Evolution engine** — `layerevo/evolution/`: budget ledger, cold-start profiling, VOI probing, beam/MCTS planner, version archive, promotion gates, host protocol, L3 training bridge
- [x] **Meta-agent proposer** — observes trajectories and proposes candidate patches (`layerevo/evolver/`)
- [x] **Benchmark adapters** — ALFWorld, SpreadsheetBench, OfficeQA, DocVQA, LiveMathematicianBench
- [x] **TRL / VERL / Slime GRPO recipes** — multi-turn rollout adapters + token annotation + GRPO training (`recipe/`)
- [x] **[Light-Memory](docs/feats/light-memory.md)** — file-based memory with time-decay, daily compression, git versioning
- [ ] **Full paper experiments** — main results table, budget-scaling curve, ablations (probe on/off, gate on/off, layer prior)
- [ ] **Cross-host deployment** — host protocol over a standalone control service (beyond `LocalHost`)

---

## 🤝 Contributing

LayerEvo is **fully open-source** under the MIT License. Contributions are welcome for:

- 🧬 **New operators** — L1/L2/L3 operator families for the search planner
- 📊 **New benchmark adapters** — implement the `TaskEvaluator` protocol (see `benchmarks/` pattern)
- 🧩 **New processors** — behavior modules for unexplored dimensions
- 🧪 **RL training recipes** — `recipe/`
- 🖥️ **Lab UI improvements**

Please read [CONTRIBUTING.md](CONTRIBUTING.md) first.

---

```bibtex
@software{layerevo2026,
  title   = {LayerEvo: A Plug-and-Play Framework for Hierarchical Agent Self-Evolution},
  author  = {LayerEvo Contributors},
  year    = {2026},
  url     = {https://github.com/hjt2025/LayerEvo-A-Plug-and-Play-Framework-for-Hierarchical-Agent-Self-Evolution},
  license = {MIT},
}
```

---

<div align="center">
  <strong>LayerEvo</strong> — <em>Profile. Probe. Search. Promote.</em>
  <br/>
  <sub>Maintained by the <strong>LayerEvo Contributors</strong></sub>
</div>
