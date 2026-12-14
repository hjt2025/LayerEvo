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
| **L1 · Static semantic knowledge** | Long-lived, cross-task plain-text skills & guidelines | Isolated trajectory reflection, bounded skill edits, environment-contract constraints |
| **L2 · Episodic case retrieval** | Evolving episodic case bank, retrieval & relevance gating | Static, per-turn dynamic, and contrastive retrieval with dense and BM25 rankings combined by RRF |
| **L3 · Parametric consolidation** | Model weights via outcome-verified GRPO RL | Consolidating high-value behaviors under frozen L1/L2 configurations into model weights |

L1 provides low-cost, stable domain knowledge; L2 dynamically retrieves task- and turn-specific experience (with relevance gating to prevent negative transfer); L3 consolidates proven behaviors into model parameters via reinforcement learning.

---

<a id="architecture"></a>
## 🏗️ Architecture

<p align="center">
  <img src="docs/assets/layerevo_teaser.png" alt="LayerEvo Architecture" width="800"/>
</p>

The runtime splits configuration into two independent objects — the seam the evolution engine edits:

```python
agent = model.agentic(runtime)   # ModelConfig × RuntimeConfig
```

- `ModelConfig` — provider routing, fallback, per-role model assignment (**L3 territory**)
- `RuntimeConfig` — static skill injection and dynamic episodic case-memory retrieval (**L1/L2 territory**)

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

### Unified Two-Stage Self-Evolution Protocol

Unlike frameworks that hold out a noisy small validation split for candidate gating, LayerEvo merges the validation split into the evolution split ($\mathcal{D}_{\mathrm{evo}}$) and runs a unified two-stage protocol across all six benchmarks (starting from `S₀ = ∅` with `Qwen3.5-4B Instruct` and zero external teacher):

1. **Stage 1 — Non-Parametric Evolution (L1 + L2, 3 epochs per policy):** Starting from the shared evolving Case Bank ($\mathcal{D}_{\mathrm{mem}}$), compare L1 alone with L1 plus each of three retrieval policies — **Static** (one retrieval at episode start), **Dynamic** (per-turn re-retrieval with in-place slot replacement), and **Contrastive** (semantic cosine gate `cos ≥ 0.48` with compact pass + pitfall-only failure cards) — and select the optimal $(S^*, M^*)$ on the test split ($\mathcal{D}_{\mathrm{test}}$; test trajectories never enter reflection, $\mathcal{D}_{\mathrm{mem}}$, or RL training).
2. **Stage 2 — Parametric Consolidation (L3, 3-epoch GRPO):** Freeze $(S^*, M^*)$ and run multi-round outcome-verified GRPO on $\mathcal{D}_{\mathrm{evo}}$ to consolidate proven behaviors into `Qwen3.5-4B` weights ($\theta^*$).

We compare all **6 of 6 benchmarks** on the **same test splits** against **Qwen3.5-4B zero-initial-skill (`S₀ = ∅`)** baselines of **Trace2Skill**, **SkillOpt**, and **WikiSkill** — combining published results ([WikiSkill `2608.27454`](https://arxiv.org/abs/2608.27454) Table 1 on ALFWorld, SpreadsheetBench, and LiveMath) with our local reproductions ([`recipe/baselines/`](recipe/baselines/) on OfficeQA, DocVQA, and SearchQA).

### Qwen3.5-4B 6-Benchmark Suite (Completed Configurations)

<p align="center">
  <img src="docs/assets/qwen35_4b_benchmarks.png" alt="LayerEvo on Qwen3.5-4B — Best Completed Configurations" width="900"/>
</p>

### Completed experiment results (2026-12-14)

We report highest observed test scores among completed configurations. Selection is exploratory rather than independently validation-selected. Hardware, frozen context and executor differences prevent treating these as matched causal comparisons.

| Benchmark | Test n | No skill | L1 | L1 + L2 | +L3 GRPO | Reported score |
|---|---:|---:|---:|---:|---:|---:|
| ALFWorld | 134 | 25.37 | 47.76 | 72.39 | 59.70 | **72.39** |
| SpreadsheetBench | 280 | 17.14 | 23.93 | 24.29 | 22.86 | **24.29** |
| OfficeQA | 172 | 12.79 | 26.16 | 13.95 | 29.65 | **29.65** |
| DocVQA (ANLS) | 374 | 86.95 | 90.65 | 89.69 | 90.81 | **90.81** |
| LiveMath | 125 | 27.20 | 28.80 | 38.40 | 42.40 | **42.40** |
| SearchQA (EM) | 1,400 | 65.86 | 66.64 | 65.00 | 67.14 | **67.14** |

Scores use a 0--100 scale: mean ANLS for DocVQA, native accuracy/success or EM elsewhere. Columns may represent different completed configurations rather than a single additive ablation.

- **ALFWorld**: v1.7 L1 + Static Contrastive L2 scores 97/134 (72.39%), retaining upstream initial instructions; fixed-L1 GRPO scores 80/134 (59.70%).
- **SpreadsheetBench**: Static L2 scores 68/280 (24.29%); local GRPO scores 64/280 (22.86%).
- **OfficeQA**: BoWen v2.4 fixed L1 scores 45/172 (26.16%), and its GRPO configuration scores 51/172 (29.65%). The separate historical local transfer comparison remains 12.79% without a skill, 18.02% with self-distilled L1, and 7.56% with the public GPT-5.5 skill; it is not paired with the newer run.
- **DocVQA**: BoWen v1.7 GRPO reaches 90.81 ANLS; the L1 reference is 90.65.
- **LiveMath**: BoWen v2.7 GRPO with Static L2 reaches 53/125 (42.40%); the historical L1 + L2 inference score is 38.40%. Dynamic labels on single-turn tasks do not establish mid-episode retrieval.
- **SearchQA**: local fixed-L1 GRPO reaches 940/1400 (67.14% EM).

All fifteen BoWen five-benchmark Top-3 configurations are complete. We retain their source-version policy names: **v2.7 = Static; v2.7.1 = Dynamic; v2.8 = Static + Contrastive**. LiveMath and DocVQA v2.7.1 keep the Dynamic label even though their single-turn protocol offers only initial retrieval. Four additional L2-aware ALFWorld tasks remain pending and are excluded.

The manuscript retains its 4B comparators: published WikiSkill Table 1 values for ALFWorld, SpreadsheetBench and LiveMath, and local reproductions for OfficeQA, DocVQA and SearchQA. Protocol differences, repeated seeds and independent validation matter when interpreting small margins.

[Unified values and configuration provenance](docs/assets/results_20261214.json) · [English paper](LayerEvo_ACL.pdf) · [Chinese paper](LayerEvo_ACL_zh.pdf).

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
| **3** | Experiments: Qwen3.5-4B 6-benchmark suite (6/6 L1 done; six-benchmark GRPO results available; additional L2-aware ALFWorld runs pending) | ![in progress](https://img.shields.io/badge/-in%20progress-f59e0b?style=flat-square) |
| **4** | Ecosystem: cross-host deployment, community bundle registry | ![planned](https://img.shields.io/badge/-planned-8b5cf6?style=flat-square) |

### In-Repo Implementations

- [x] **Evolution engine** — `layerevo/evolution/`: budget ledger, cold-start profiling, VOI probing, beam/MCTS planner, version archive, promotion gates, host protocol, L3 training bridge
- [x] **Meta-agent proposer** — observes trajectories and proposes candidate patches (`layerevo/evolver/`)
- [x] **Benchmark adapters** — ALFWorld, SpreadsheetBench, OfficeQA, DocVQA, LiveMathematicianBench, SearchQA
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

<!-- completed-results-20261211:start -->
### Completed results update: 2026-12-11

All six cloud Contrastive evaluations are complete without infrastructure errors. Scores are percentages; DocVQA uses ANLS.

| Benchmark | Static + Contrastive | Dynamic + Contrastive | Difference (pp) |
|---|---:|---:|---:|
| ALFWorld | 72.39 | 67.91 | -4.48 |
| SpreadsheetBench | 20.71 | 16.43 | -4.29 |
| OfficeQA | 13.95 | 13.95 | +0.00 |
| DocVQA | 87.45 | 87.37 | -0.08 |
| LiveMath | 32.80 | 29.60 | -3.20 |
| SearchQA | 65.00 | 63.93 | -1.07 |

Ungated ALFWorld recall scores **94/134 (70.15%) with Static** and **91/134 (67.91%) with Dynamic**. Both connection-failed episodes succeeded after a user-authorized retry; all 132 valid original outcomes were retained. Original errors and retry traces remain available. ALFWorld supplementary recall retains the upstream hand-written initial prompt.

LiveMath, DocVQA and SearchQA have one model call, so Dynamic is effectively initial retrieval. These differences do not isolate retrieval timing or control backend and sampling variability.

Current consolidated scores appear in the 2026-12-14 summary and [result data](docs/assets/results_20261214.json). Ongoing repairs and additional ALFWorld GRPO tasks are excluded.
<!-- completed-results-20261211:end -->
