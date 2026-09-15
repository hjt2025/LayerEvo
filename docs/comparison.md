# Comparison

| Capability | LayerEvo | LangChain / CrewAI | Claude Code | OpenClaw |
|---|:---:|:---:|:---:|:---:|
| Composable behavior modules | **9-dimension processor pipeline** | Limited | No | Partial |
| Single-module ablation testing | **First-class** | Hard | No | Partial |
| Hierarchical self-evolution (L1/L2/L3) | **Budgeted cross-layer search** | No | No | No |
| Cold-start failure profiling | **Stratified, stable vs. flaky (§4.2)** | No | No | No |
| Active probing / VOI | **Paired runs (§4.3-4.4)** | No | No | No |
| Version archive with branching | **Content-addressed bundles** | No | No | No |
| Promotion gates | **Contract + non-inferiority + α-spending** | No | No | No |
| Explicit budget ledger | **USD · tokens · GPU-s · steps (§7.5)** | No | No | No |
| Trajectory → SFT + RL export | **Yes** | No | No | No |
| Meta-optimization (BO + meta-agent) | **BO + meta-agent proposer** | No | No | No |
| Benchmark integration | **6 adapters, session-pinned paired eval** | Manual | Manual | Manual |
| Sandbox isolation | **Local / Docker / E2B** | Limited | Yes | Docker |
| Multi-provider routing | **Role-based ModelConfig** | Manual | No | Limited |
| Config reproducibility | **Content-addressed YAML** | No | No | No |
| Session recovery | **Journal + wake()** | No | Partial | No |
| RL training bridge | **SGLang + TokenAnnotation** | No | No | No |
| Zero-code Lab UI | **Yes** | No | No | No |
| Self-developed memory system | **Light-Memory** | No | No | No |
| Process Reward Model | **4 strategies** | No | No | No |

> [!NOTE]
> **Where each shines:** LangChain/CrewAI → rapid prototyping & community
> ecosystem. OpenClaw → production multi-channel infra. Claude Code → best
> developer UX. LayerEvo → composability + a principled, budget-aware
> self-evolution loop (profile → probe → search → promote) with full
> auditability.