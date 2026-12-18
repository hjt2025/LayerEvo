# LayerEvo v5 Protocol & Engineering Changes

V5 uses one training sequence per complete episode across all six benchmarks.

## Summary of v5 Changes over v4

| Area | v4 | v5 | Module(s) |
|---|---|---|---|
| **Sampling** | `presence_penalty=2.0`, `top_k=40` | `presence_penalty=0.0`, no `top_k` (`top_k=-1` in VERL/vLLM), `enable_thinking=False` | `v5.py`, `v5_phase.py`, `v5_l1.py`, `v5_agent_loop.py`, `v5_prepare.py` |
| **RL Executor** | Mixed (BoWen HF/PEFT vs local VERL SDPA/FA2) | **Unified VERL V1 + vLLM + FlashAttention 2 from step 0** (HF/PEFT forbidden) | `v5_prepare.py`, `v5_adapter.py`, `v5_agent_loop.py`, `v5_backend.py`, `v5_alfworld_verl.py` |
| **Trajectory format** | Per-action rows in the segmented executor | One VERL row per episode. Dynamic L2 is appended to feedback. Static tasks inject L2 before their single generation. Only sampled action tokens contribute to the loss. | `recipe/verl/episode.py`, `v5_agent_loop.py` |
| **GRPO Loss** | Global `token-mean`; zero-advantage groups still apply KL pullback | **Episode-equal normalization** ($\frac{1}{M}\sum_{e\in\mathcal{E}_{\text{active}}}\frac{1}{L_e}\sum_t\ell_{e,t}$) + **zero-advantage group filtering** (skip PG & KL on zero-variance groups) | `recipe/verl/v5_episode_loss.py` |
| **Validation** | `samples=1` on val; excluded C0 and R0 | **`avg@8` (`val_samples=8`)** on all candidates; final selection over all non-`no_skill` tiers (`RL`, `L1+L2` incl. C0 & J1..J3, `L1`-only), tie priority **`RL > L1+L2 > L1`** | `recipe/agent_benchmarks/v5.py`, `v5_phase.py`, `v5_alfworld_verl.py` |
| **L2 Threshold** | `min_semantic=0.48` | **`min_semantic=0.6`** across all 6 benchmarks (train-only frozen index, no static fallback) | `v5.py`, `v5_backend.py`, `v5_prepare.py`, `v5_adapter.py` |
| **Context budget** | Benchmark-specific limits | **49,152 tokens** for rollout, VERL and evaluation across the six benchmarks. Per-action generation budgets remain benchmark-specific. | `configs/v5/protocol_v5.json`, `v5_backend.py`, `v5_phase.py` |
| **SpreadsheetBench Prompt** | Custom prompt missing `instruction_type`, reflection meta-protocol in system prompt, no 32K check | Restored official **`PROMPT_NO_DF_RCT_FORMAT`** (`instruction_type` + 2-action spec) and a 48K whole-episode budget | `v5_phase.py`, `v5_adapter.py`, `recipe/spreadsheet_evolution/local_backend.py` |
| **L1 Guards** | `repair_outline_coverage` & `REVIEW_POLICY` only on OfficeQA; `validate_against_contract` never reached; 24K char limit | Unified across **all 6 benchmarks**: `repair_outline_coverage=True`, `l1_contract()` + `REVIEW_POLICY` + `skill_generalization`, mandatory **`validate_against_contract`** during reflection & evolution, **1,200 char single-skill / 6,000 char library caps** | `recipe/agent_benchmarks/v5_l1.py` |

## Prepare-Only Verification Commands (No Training Launched)

```bash
# Pin v5 protocol for any benchmark without running training:
.venv/bin/python -m recipe.agent_benchmarks.v5 \
  --benchmark alfworld --output runs/v5_preview/alfworld --prepare-only

# Run v5 unit test suite:
.venv/bin/python -m pytest tests/unit/test_v5_protocol.py -q
```
