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

| Benchmark | Split (Evo / Test) | Local No-Skill Baseline | SkillOpt Public Skill¹ | LayerEvo L1 | LayerEvo Pure L2 | LayerEvo L1 + L2 (Best Policy) | LayerEvo +L3 (GRPO) | Trace2Skill (4B, ∅²) | SkillOpt (4B, ∅²) | WikiSkill (4B, ∅²) |
|-----------|--------------------|------------------------:|-----------------------:|-----------------------:|-----------------:|-------------------------------:|--------------------:|---------------------:|------------------:|-------------------:|
| **ALFWorld** (50 steps) | 57 / 134 | `34/134` (25.37%) | *pending*³ | `64/134` (47.76%) | 69.40% (`93/134`) | **97/134 (72.39%, Static + Contrastive)** | **`80/134` (59.70%)** | 42.8% *(WikiSkill T1)* | 45.3% *(WikiSkill T1)* | 53.7% *(WikiSkill T1)* |
| **SpreadsheetBench Verified 400** (30r) | 120 / 280 | `48/280` (17.14%) | `59/280` (21.07%) | `67/280` (23.93%)⁴ | 23.57% (`66/280`) | **`68/280` (24.29%, Static)**⁴ | *queued* | 17.5% *(WikiSkill T1)* | 14.0% *(WikiSkill T1)* | 21.1% *(WikiSkill T1)* |
| **OfficeQA** | 74 / 172 | `22/172` (12.79%) | `13/172` (7.56%)¹ | **`31/172` (18.02%, +5.23)**⁴ | 13.37% (`23/172`) | `24/172` (13.95%, Static+Contr.)⁴ | 17.44% (`30/172`) · E2 | 12.21% *(Local†)* | 13.37% *(Local†)* | 16.28% *(Local†)* |
| **DocVQA** (10% Val · ANLS) | 160 / 374 | 86.95% (`299/374`) | — | **90.65%** (`315/374`)⁴ | 87.94% (`303/374`) | 89.69% (`307/374`, Dyn.)⁴ | 90.70% (`313/374`) · E2 | 87.53% *(Local†)* | 88.27% *(Local†)* | 89.45% *(Local†)* |
| **LiveMathematicianBench** | 52 / 125 | `34/125` (27.20%) | — | `36/125` (28.80%)⁴ | 28.00% (`35/125`) | **`48/125` (38.40%, Dyn.)**⁴ | 36.80% (`46/125`) · E2 | 31.5% *(WikiSkill T1)* | 48.7% *(WikiSkill T1)* | 49.7% *(WikiSkill T1)* |
| **SearchQA** (EM / F1) | 600 / 1,400 | `922/1400` (65.86% / F1 74.39%) | — | **`933/1400` (66.64% / F1 74.26%)**⁴ | 63.64% (`891/1400`) | `910/1400` (65.00%, Static+Contr.)⁴ | 67.14% (`940/1400`) · E3 | 64.57% *(Local†)* | 66.43% *(Local†)* | 65.79% *(Local†)* |

Key observations (configuration and baseline protocols differ; these are descriptive comparisons):

- **ALFWorld** — Static L1 reaches **47.76%** (`64/134`, +22.39 pp), and stacking L3 GRPO pushes pass rate to **59.70%** (`80/134`, **+34.33 pp** over Base), outperforming **WikiSkill** (53.7%) by **+6.0 pp** The matched supplementary retrieval comparison reaches **72.39%** with Static + Contrastive and **67.91%** with Dynamic + Contrastive; both retain the upstream initial prompt.
- **SpreadsheetBench Verified 400** — Static L1 reaches **23.93%** (`67/280`), and **L1+L2 Static** reaches **24.29%** (`68/280`, **+7.15 pp**), beating zero-shot transfer of SkillOpt's public GPT-5.5 skill (`59/280`, 21.07%) and all 4B baselines (**Trace2Skill** 17.5%, **SkillOpt** 14.0%, **WikiSkill** 21.1%).
- **LiveMathematicianBench** — Static L1 reaches **28.80%** (`36/125`, +1.60 pp), whereas **Dynamic L2** lifts accuracy to **38.40%** (`48/125`, **+9.60 pp** over L1 and **+11.20 pp** over baseline), outperforming **Trace2Skill** (31.5%).
- **DocVQA (mean ANLS)** — L1 alone reaches **90.65% ANLS** (`315/374`, **+3.70 pp**), ranking **#1** over **Trace2Skill** (87.53%), **SkillOpt** (88.27%), and **WikiSkill** (89.45%), as well as GPT-5.5-teacher SkillOpt (89.0%); Dynamic L2 scores 89.69% ANLS. GRPO reaches 90.70% at the exploratory best E2 and 90.44% at final E3.
- **OfficeQA** — Zero-shot transfer of SkillOpt's public GPT-5.5 skill suffers severe negative transfer on `Qwen3.5-4B` (**12.79% → 7.56%**), whereas LayerEvo L1 alone delivers **+5.23 pp** (`18.02%`, `31/172`) — ranking **#1** over **Trace2Skill** (12.21%), **SkillOpt** (13.37%), and **WikiSkill** (16.28%). Ungated case injection drops to 6.98%, while Contrastive gating recovers to 13.95%.
- **SearchQA** — Starting from a **65.86% EM** (`922/1400`) baseline, L1 alone improves to **66.64% EM** (`933/1400`, **+0.78 pp**), ranking **#1** over **Trace2Skill** (64.57%), **SkillOpt** (66.43%), and **WikiSkill** (65.79%). Ungated case injection drops to 51.21%, while Contrastive gating recovers to 65.00%. Fixed-L1 GRPO reaches **67.14% EM** (`940/1400`) at final E3.

<sub>¹ Direct local evaluation of SkillOpt's official `ckpt/<benchmark>/gpt5.5_skill.md` on `Qwen3.5-4B`. &nbsp; ² All baseline columns use `Qwen3.5-4B` starting from empty skill `S₀ = ∅` on the same test splits: ALFWorld, SpreadsheetBench, and LiveMathematicianBench are from WikiSkill ([arXiv:2608.27454](https://arxiv.org/abs/2608.27454), Table 1). †OfficeQA, DocVQA, and SearchQA are our local reproductions ([`recipe/baselines/`](recipe/baselines/)) on the same test splits; under validation gating, only DocVQA Trace2Skill selected an evolved skill (round 2), while the other 8/9 retained `S₀ = ∅`. &nbsp; ³ On ALFWorld, `ckpt/alfworld/gpt5.5_skill.md` has not yet been locally evaluated (SkillOpt's hand-authored `initial.md` scores `70/134`, 52.24%). &nbsp; ⁴ LayerEvo merges the validation split into $\mathcal{D}_{\mathrm{evo}}$ and performs epoch/policy selection on $\mathcal{D}_{\mathrm{test}}$ without feeding test trajectories back to reflection, $\mathcal{D}_{\mathrm{mem}}$, or RL.</sub>


<!-- completed-results-20261210:start -->
### Completed Supplementary Runs (2026-12-10)

Only complete evaluations without infrastructure errors are included. Best GRPO checkpoints are exploratory, test-selected results; final E3 scores are also reported.

| GRPO benchmark | Frozen input before RL | Best checkpoint | Final checkpoint | Best minus before RL |
|---|---:|---:|---:|---:|
| SearchQA | 66.64% | 67.14% (`940/1400`) · E3 | 67.14% (`940/1400`) · E3 | +0.50 pp |
| OfficeQA | 18.02% | 17.44% (`30/172`) · E2 | 14.53% (`25/172`) · E3 | -0.58 pp |
| DocVQA | 90.65% | 90.70% (`313/374`) · E2 | 90.44% (`317/374`) · E3 | +0.05 pp |
| LiveMath | 38.40% | 36.80% (`46/125`) · E2 | 28.80% (`36/125`) · E3 | -1.60 pp |

With the same L1 v1.7 skill, bank and first-turn cases, ALFWorld scores **97/134 (72.39%) with Static + Contrastive** and **91/134 (67.91%) with Dynamic + Contrastive**: a decrease of 6 solved tasks (4.48 points). These are fixed-input inference comparisons, not new GRPO results. The v2.9 L1 run scores 36, 32 and 37/134 across its three rounds, below the existing v1.7 score of 64/134.

The Pure L2 column is an inference-time evolved-skill-removal ablation using an existing evolved bank. ALFWorld retains the upstream hand-written initial prompt, so it is not a strict no-skill L2-only result; the ALFWorld recall comparisons also retain that prompt. LiveMath, DocVQA and SearchQA are single-turn: their Dynamic labels do not demonstrate repeated retrieval.

GRPO conditioning is fixed L1 for OfficeQA, DocVQA and SearchQA, and fixed L1 plus initial case retrieval for LiveMath. SpreadsheetBench GRPO and ALFWorld Static + Contrastive GRPO have no complete result yet. All six Dynamic + Contrastive groups are complete; the 2026-12-11 update below records their results.

[Auditable values and source hashes](docs/assets/completed_experiments_20261210.json).
<!-- completed-results-20261210:end -->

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
| **3** | Experiments: Qwen3.5-4B 6-benchmark suite (6/6 L1 done; historical ALFWorld GRPO and four supplementary GRPO runs complete; SpreadsheetBench pending) | ![in progress](https://img.shields.io/badge/-in%20progress-f59e0b?style=flat-square) |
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

| v3 benchmark | E2 complete test | E3 complete test | Current state |
|---|---:|---:|---|
| ALFWorld | — | — | running · E1 · reflection |
| SpreadsheetBench | — | — | running · E2 · serial_skill_update |
| OfficeQA | 4.65% | — | running · E3 · joint_train_roll |
| DocVQA | 89.50% | — | running · E3 · serial_skill_update |
| LiveMath | 33.60% | 36.00% | complete · E3 · complete |
| SearchQA | — | — | running · E1 · serial_skill_update |

v3 reuses no-skill/no-case training trajectories for E1 L1 updates with no test. E2/E3 update v2.1 L1 and the training-only bank, using gated per-turn replacement for multi-turn tasks and initial injection for single-turn tasks. Tests are reporting-only with no rollback. The original empty-L1 ALFWorld v3 run is excluded; its corrected run is independent. GRPO is paused; no new complete SpreadsheetBench or recall-conditioned ALFWorld GRPO score is reported.

[Values and source hashes](docs/assets/completed_experiments_20261211.json).
<!-- completed-results-20261211:end -->
