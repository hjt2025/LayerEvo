# Roadmap

This document describes the ongoing work and planned directions for LayerEvo.
Items marked **Ongoing** are actively being developed; items marked **Planned**
are next in line.

---

## 1. Hierarchical Self-Evolution Engine (`layerevo/evolution/`)

**Goal:** answer "where should the next unit of compute go?" with an explicit,
budgeted search over the three modification layers — local components (L1),
system organization (L2), and model parameters (L3).

### Done

- **Budget ledger** — hard quotas over USD / tokens / GPU-seconds / tool
  calls / environment steps, with itemized charging on every action (§7.5).
- **Cold-start profiling** — stratified sampling with repeated runs that
  separates stable failures from noise (§4.2).
- **Active probing** — value-of-information ranking plus paired LIGHT /
  REDUCED_TRAIN runs on identical environment states (§4.3–4.4).
- **Cross-layer path search** — beam search first, MCTS with UCT when the
  budget allows, low layers first (§4.5).
- **Version archive** — content-addressed `AgentBundle`s with branching
  lineages; temporarily-lower branches are retained, not deleted (§4.6).
- **Promotion gates** — functional contract + non-inferiority + regression
  tolerance with α-spending sequential checks (§4.6).
- **Host protocol** — `capabilities / snapshot / run / validate_patch /
  apply_to_snapshot / activate / restore`; `LocalHost` ships in-process (§6.1).
- **L3 training bridge** — SFT trajectory selection + GRPO backends via the
  slime / verl recipes (§6.3).

### Ongoing

- **Paper experiments (§7)** — main results on ALFWorld / WebShop / τ²-bench,
  budget-scaling curve, and ablations (probing on/off, gates on/off, layer
  prior, archive branching).

### Planned

- **Standalone control service** — host protocol over an RPC boundary so
  external agent stacks evolve without in-process embedding.
- **Learned value estimator** — replace the default heuristic estimator with
  a small model over (profile, patch, layer) features, trained on archive
  outcomes.

---

## 2. Memory Extensions

LayerEvo treats memory as a first-class behavior dimension: the `MemoryBundle`
and `context`-processor family give agents pluggable, composable recall
without touching the model layer. Memory is also a rich L1/L2 operator family
for the evolution engine.

### Ongoing

- **LoCoMo benchmark** — long-context memory evaluation directly inside
  LayerEvo. Exercises session-level recall, cross-turn consistency, and
  compaction fidelity.

### Planned

- **Third-party memory adapters** (in `recipe/` as opt-in integrations):
  - [MemPalace](https://github.com/mem-palace/mem-palace) — structured episodic memory store
  - [SuperMemory](https://supermemory.ai) — cloud-backed semantic memory
  - [OpenVKing](https://github.com/openvking) — vector-knowledge-graph memory
- **Memory quality metrics** — retrieval precision / recall reporting surfaced
  through RunJournal so runs can be compared head-to-head on memory
  effectiveness.

---

## 3. RL Training & Data Flywheel

LayerEvo trajectories are designed to be training-ready:
`trajectory.to_training_records()` for SFT and `trajectory.to_rl_records()`
for GRPO-style pipelines already ship in the core. The L3 bridge
(`layerevo/evolution/training.py`) consumes them.

### Ongoing

- **VERL integration** — connect LayerEvo rollouts to
  [VERL](https://github.com/volcengine/verl) so trajectories flow directly
  into distributed PPO / GRPO training loops.

### Planned

- **Data synthesis pipeline** — use LayerEvo as a controlled data generator:
  configure task distributions, diversity constraints, and quality filters,
  then export structured SFT or preference datasets automatically.
- **Data flywheel tooling** — close the loop between deployment and training:
  production trajectories flow back into offline RL pipelines with minimal
  human labeling.

---

## 4. Agentic Benchmark Integration

LayerEvo ships a benchmark adapter layer (`benchmarks/`) that standardizes
task loading, environment setup, and result scoring across multiple
evaluation suites. Each adapter implements the evolution `TaskEvaluator`
protocol with session-pinned paired evaluation.

### Available

| Benchmark | Focus area |
|-----------|------------|
| [ALFWorld](https://arxiv.org/abs/2010.03768) | Text-based interactive planning & state management |
| [WebShop](https://arxiv.org/abs/2207.01206) | Attribute-constrained product search |
| [TAU2-Bench](https://github.com/sierra-research/tau2-bench) | Tool-augmented user simulation |
| [GAIA](https://huggingface.co/datasets/gaia-benchmark) | General assistant, tool use, web reasoning |
| [SWE-bench](https://www.swebench.com) | Real-world GitHub issue resolution |
| [Terminal Bench 2.0](https://github.com/harbor-framework/terminal-bench-2) | Terminal / CLI proficiency |

### Planned

- Unified leaderboard view in the Lab UI: run multiple benchmarks from a
  single `layerevo bench` command, compare scores across agent versions
  side-by-side.
- Scoring registry: each benchmark adapter exports a `score()` function so
  third-party benchmarks can be plugged in without modifying LayerEvo core.

---

## 5. Community Bundle Registry

A community sharing platform for agent versions: publish a named, versioned
`AgentBundle` (runtime config + model binding + L3 adapters + lineage) and
let others pull and run it in one command.

```bash
layerevo pull coding-agent@v1.2
layerevo pull deep-research@latest
```

### Planned features

- **One-line pull & run** — `layerevo pull <name>` fetches the bundle and its
  processor dependencies.
- **Version pinning** — bundles are immutable once published; `@tag`
  references are stable.
- **Browse in Lab UI** — the Lab workspace ships a registry panel for
  searching and one-click import.
- **Private registries** — teams can host internal hubs for proprietary
  agent configurations.

---

## Contributing

We welcome benchmark adapters, evolution operators, memory adapters, and
runtime recipes. See `docs/guide/composable_runtime.md` for the composition
model and `benchmarks/alfworld/` as a reference evolution-adapter
implementation.