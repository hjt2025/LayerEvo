<table align="center" border="0" cellspacing="0" cellpadding="0"><tr><td align="center" valign="middle">
<img src="docs/assets/layerevo_logo.png" alt="LayerEvo Logo" width="72"/>
</td><td align="left" valign="middle">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/layerevo_wordmark_dark.png"/>
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/layerevo_wordmark.png"/>
  <img alt="LayerEvo" src="docs/assets/layerevo_wordmark.png" height="48"/>
</picture>
<br/>
<b>Hierarchical Three-Layer Agent Self-Evolution</b>
</td></tr></table>

<p align="center">
  <strong>LayerEvo: Evolve LLM agents across semantic skills (L1), episodic case memory (L2), and parametric reinforcement learning (L3) under a unified, leakage-free evaluation protocol.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MIT-22c55e?style=flat"/></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11+-3b82f6?style=flat&logo=python&logoColor=white"/>
  <a href="README_zh.md"><img alt="Chinese" src="https://img.shields.io/badge/%E4%B8%AD%E6%96%87%E6%96%87%E6%A1%A3-README__zh.md-f59e0b?style=flat"/></a>
</p>

---

## Overview

LayerEvo organizes agent self-evolution into three complementary layers and compares against isolated, same-protocol external skill baselines (`WikiSkill`, `SkillOpt`, `Trace2Skill`):

| Layer | Representation | Mechanism |
|:-----:|----------------|-----------|
| **L1** | Static semantic skills | Evidence-separated per-trajectory reflection, epoch-level global capability outline, parallel per-section skill materialization, strict environment-contract checks, and anti-deletion guards (`<= 8,000` chars library, `<= 1,200` chars/skill, `<= 8` steps) |
| **L2** | Episodic case memory | Distilled success & pitfall cards built strictly from training trajectories; weighted dual-channel hybrid retrieval (`0.6 * cosine + 0.4 * bm25_norm`, top-2 distinct training tasks, `max_failed=1`) with 3-tier validation-gated retrieval (`off` / `top2` / `threshold=0.40`) and static or dynamic per-turn injection |
| **L3** | Parametric consolidation | Fixed-context multi-turn GRPO reinforcement learning (LoRA `r=16, alpha=32`, `KL beta=0.02`, episode-equal loss, zero-advantage group filtering) powered by VERL + FSDP2 + vLLM + FlashAttention 2 |

<p align="center">
  <img src="docs/assets/layerevo_architecture.png" alt="LayerEvo Architecture" width="800"/>
</p>

---

## Repository Structure

The main method (`layerevo/`), external skill baselines (`baselines/`), and benchmark environments (`benchmarks/`) are cleanly separated:

```text
LayerEvo/
├── layerevo/                 # Main method: 5-stage hierarchical self-evolution
│   ├── protocol.py           # Shared 48K decoding and pinned splits
│   ├── pipeline.py           # 5-stage controller + knowledge internalization + ablations
│   ├── backend.py            # Execution backend (L1/L2 sealing, evaluation, VERL GRPO)
│   ├── rollout.py            # Shared multi-replica vLLM rollout & evaluation runner
│   ├── cli.py                # CLI entrypoint (`python -m layerevo.cli`)
│   ├── l1/                   # Layer 1: isolated reflection, contract guards, parallel skill evolution
│   ├── l2/                   # Layer 2: weighted dual-channel case memory & dynamic retrieval
│   ├── l3/                   # Layer 3: lightweight VERL GRPO adapter, agent loop, loss hooks & patch
│   └── serving/              # Local multi-GPU vLLM proxy pool & embedding service
├── baselines/                # Isolated same-protocol external skill baselines
│   ├── wikiskill.py          # WikiSkill (persistent wiki cards + gated skill proposal)
│   ├── skillopt.py           # SkillOpt (bounded block edits + rejected buffer + compression)
│   ├── trace2skill.py        # Trace2Skill (per-trajectory rule extraction + 4-way tree merge)
│   ├── common.py             # Shared frozen-model transport & deterministic budget audit
│   └── runner.py             # Baseline CLI (`python -m baselines.runner`)
├── benchmarks/               # Six benchmark adapters, evaluators, and data prep scripts
│   ├── alfworld/             # Multi-turn embodied household control (39 / 18 / 134)
│   ├── spreadsheetbench/     # Multi-turn Python spreadsheet editing (80 / 40 / 280)
│   ├── officeqa/             # Multi-turn financial document QA (50 / 24 / 172)
│   ├── docvqa/               # Single-turn multimodal visual document QA (107 / 53 / 374)
│   ├── livemathematicianbench/ # Single-turn competition mathematics MC (18 / 9 / 65)
│   └── searchqa/             # Single-turn open-domain reading QA (400 / 200 / 1,400)
├── configs/
│   ├── protocol.json         # Unified evaluation settings
│   └── splits/               # Pinned disjoint train / val / test splits for all 6 benchmarks
├── scripts/
│   ├── setup_verl.sh         # Optional external git download & patch script for VERL
│   ├── run_layerevo.sh       # Single-node multi-GPU launcher for LayerEvo
│   ├── run_verl_rl.sh        # Single-node multi-GPU launcher for L3 VERL GRPO
│   └── run_baselines.sh      # Single-node multi-GPU launcher for external baselines
└── tests/unit/               # Unit test suite covering protocol, L1/L2/L3, pipeline, and baselines
```

---

## Installation

### 1. Core Installation

```bash
pip install -e ".[dev,serving]"
```

### 2. Optional VERL Post-Training Module (for L3 GRPO RL)

Upstream `verl` is **not** vendored in this repository. To enable L3 parametric RL training, fetch and patch `verl` as an external module:

```bash
# Clone upstream verl (v0.9.1) into .external/verl and apply LayerEvo's compatibility patch
bash scripts/setup_verl.sh

# Or also install Python dependencies into the active environment / $VERL_ENV
bash scripts/setup_verl.sh --install
```

You can override `VERL_REPO`, `VERL_REF`, `VERL_SOURCE`, or `VERL_ENV` as environment variables.

### 3. Benchmark Data & Models

- Place your base model (e.g., `Qwen/Qwen3.5-4B`) under `.models/Qwen3.5-4B` (or set `LAYEREVO_MODEL_PATH`).
- Place `Qwen/Qwen3-Embedding-0.6B` under `.models/Qwen3-Embedding-0.6B` (or set `LAYEREVO_EMBEDDING_MODEL_PATH`).
- Prepare benchmark datasets using the included scripts:
  - ALFWorld: `pip install -e ".[alfworld]" && python -m benchmarks.alfworld.prepare_data`
  - LiveMathematicianBench: `python -m benchmarks.livemathematicianbench.prepare_data`
  - OfficeQA: `python -m benchmarks.officeqa.prepare_data --download && python -m benchmarks.officeqa.prepare_corpus`
  - DocVQA / SearchQA: see `benchmarks/docvqa/prepare_data.py` and `benchmarks/searchqa/prepare_data.py`
  - SpreadsheetBench: clone Verified-400 into `.external/SpreadsheetBench` (or set `LAYEREVO_SPREADSHEET_BENCH`) and ensure `bubblewrap` (`bwrap`) and LibreOffice (`soffice`) are available.

### LiveMathematicianBench

LayerEvo and all three baselines use the same [clean split](configs/splits/livemathematicianbench.json).
The preparation script downloads the [pinned source data](https://huggingface.co/datasets/LiveMathematicianBench/LiveMathematicianBench/tree/b72450f6ce96c26158d64d945a5d31ef7727be41/data)
and removes questions containing a fixed option that reveals the answer. We reconstructed the split using
[the published procedure](https://github.com/microsoft/SkillOpt/issues/192) and a shuffle seed of 42.
The script checks the ordered IDs before writing `data/livemathematicianbench/items.json` under
`LAYEREVO_DATA_ROOT` (the repository root by default).

Use a fresh run directory and start with empty skills, case memory and adapters. The 92 questions
yield 18 training tasks, 9 validation tasks (72 rollouts) and 65 test tasks (520 rollouts).
The training batch and PPO minibatch each contain 3 tasks.

---

## Unified Experimental Protocol

Both LayerEvo and all external baselines execute under the exact same protocol (`configs/protocol.json`, `layerevo/protocol.py`):

- **Single-model teacherless setting**: One BF16 model serves as actor, reflector/optimizer, and RL policy; only `Qwen3-Embedding-0.6B` is used for L2 retrieval.
- **Context & decoding**: `49,152`-token context window (`48K`), clean stochastic decoding (`temperature=1.0`, `top_p=1.0`, `presence_penalty=0.0`, no `top_k`, `enable_thinking=False`), empty initial skill (`S_0 = ""`).
- **Leakage-free selection & evaluation**: All candidate selection uses unrounded full validation **Avg@8** (`test_used_for_selection=False`). Final reporting uses complete test **Avg@8** only (single-sample test shortcuts are forbidden).

| Benchmark | Interaction | Train / Val / Test | Turn Cap | Default L2 Timing | Primary Metric |
|---|---|---:|---:|---|---|
| `alfworld` | Multi-turn text | 39 / 18 / 134 | 50 | Dynamic | Success Rate |
| `spreadsheetbench` | Multi-turn code | 80 / 40 / 280 | 30 | Dynamic | Success Rate |
| `officeqa` | Multi-turn tools | 50 / 24 / 172 | 40 | Dynamic | Normalized EM |
| `docvqa` | Single-turn VQA | 107 / 53 / 374 | 1 | Static | Mean ANLS |
| `livemathematicianbench` | Single-turn MC | 18 / 9 / 65 | 1 | Static | Accuracy |
| `searchqa` | Single-turn QA | 400 / 200 / 1,400 | 1 | Static | SQuAD EM |

---

## Quick Start

### Run LayerEvo (Main Method)

```bash
# 1. Inspect and pin the protocol specification without launching GPUs
python -m layerevo.cli --benchmark alfworld --output runs/layerevo/alfworld --prepare-only

# 2. Run the full 5-stage pipeline on a single multi-GPU node
bash scripts/run_layerevo.sh alfworld

# 3. Run main pipeline first, then optional ablations independently
bash scripts/run_layerevo.sh alfworld --skip-l1-l3-ablation
python -m layerevo.cli --benchmark alfworld --output runs/layerevo/alfworld --l1-l3-only
python -m layerevo.cli --benchmark alfworld --output runs/layerevo/alfworld --l2-l3-only
python -m layerevo.cli --benchmark alfworld --output runs/layerevo/alfworld --posthoc-l3-only
python -m layerevo.cli --benchmark alfworld --output runs/layerevo/alfworld --pure-rl-only

# 4. Aggregate summaries across completed benchmarks
python -m layerevo.cli --run-root runs/layerevo --aggregate-only
```

### Run Isolated External Baselines

```bash
# Run WikiSkill, SkillOpt, and Trace2Skill under the exact same protocol
bash scripts/run_baselines.sh \
  --benchmarks alfworld,officeqa \
  --methods wikiskill,skillopt,trace2skill \
  --output runs/baselines

# Or target an already running vLLM OpenAI-compatible server
python -m baselines.runner \
  --benchmarks docvqa \
  --methods wikiskill,skillopt,trace2skill \
  --vllm-base http://127.0.0.1:28102/v1 \
  --output runs/baselines
```

### Run Tests

```bash
pytest -q
```

---

## License

MIT License — see [LICENSE](LICENSE). Upstream benchmark evaluators and configs under `benchmarks/*/vendor/` and `benchmarks/alfworld/upstream/` retain their original licenses and notices.
