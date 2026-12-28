# LayerEvo v7 Pipeline

Complete **LayerEvo v7** pipeline (`recipe/agent_benchmarks/v7.py`, `v7_backend.py`, `v7_run.py`).
Supports any Qwen3.5 family model via `LAYEREVO_MODEL_PATH` (e.g., `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`).

## Core Upgrades over v6.2

1. **L2 Weighted Dual-Channel Fusion + 3-Tier Retrieval Gating (`off` / `wf_top2` / `wf_040`)**:
   - Unified dual-channel scoring across evolution, validation, VERL GRPO rollouts, and final test:
     `fused(q, d) = 0.6 * cos(q, d) + 0.4 * bm25_norm(q, d)`
   - Ranked Top-2 distinct training tasks (`same_task_excluded=True`, `max_failed=1`), no contrastive pairing.
   - Stage 1 evolves with `wf_040` (`min_fused=0.40`); Stage 2 selects across `off`, `wf_top2` (`min_fused=0.0`), and `wf_040` (`min_fused=0.40`) using `Val Avg@8` only.
2. **Zero `test@1`**:
   - No `test@1` runs anywhere in the pipeline (`no_test_at_1=True`).
   - All validation selection uses unrounded `Val@8` (`test_used_for_selection=False`); final test uses complete `Test Avg@8` only.
3. **Native Pre-RL Unified Selection + Stage 5 Internalization & `L1+L3` Ablation**:
   - Stage 2 selects the Pre-RL winner before Stage 3 RL, avoiding duplicate RL training.
   - Stage 5 evaluates full `Test Avg@8`, Knowledge Internalization (`best_rl_with_context` vs. `best_rl_no_l1_l2`), and `L1+L3` ablation (reusing Stage 3 automatically if `l1_only` already won Stage 2).

## Entrypoints

- Prepare spec only:
  ```bash
  export LAYEREVO_MODEL_PATH="$PWD/.models/Qwen3.5-2B"
  export LAYEREVO_L1_IMPLEMENTATION="v6.1"
  export LAYEREVO_V7_RUN_ROOT="$PWD/runs/v7_qwen35_2b_runs_48k"
  python -m recipe.agent_benchmarks.v7_run --benchmark alfworld --prepare-only
  ```
- Single-node full run (Stages 0-5 including Stage 5 `L1+L3` ablation):
  ```bash
  bash scripts/run_v7_single_node.sh alfworld
  ```
- Run main pipeline first and Stage 5 `L1+L3` separately:
  ```bash
  bash scripts/run_v7_single_node.sh alfworld --skip-l1-l3-ablation
  python -m recipe.agent_benchmarks.v7_run --benchmark alfworld --l1-l3-only
  ```
