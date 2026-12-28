# 给 BoWen 的 LayerEvo v7（`Qwen/Qwen3.5-2B`）六基准 × 三 Seed 全流程任务书

日期：2026-12-27  
目标模型：**`Qwen/Qwen3.5-2B`**（`Qwen3_5ForConditionalGeneration`，原生图文多模态，24 层，262K 上下文，Apache-2.0，`gated=False`，约 4.5 GB）  
随机种子：**三独立 Seed（`seed = 42 / 43 / 44`，共 3 × 6 = 18 组完整 v7 实验）**  
目标分支：`BoWen`（已同步当前完整 v7 核心代码、单测、单机启动脚本与参考报告模板）

本任务书定义在 **`Qwen/Qwen3.5-2B`** 上以 **三个独立随机种子（`42 / 43 / 44`）** 运行 **当前终版 LayerEvo v7** 全六个 benchmark（共 `18` 组完整实验）的完整协议、阶段矩阵、锁死超参、硬件适配建议与验收标准，用于与现有 `Qwen3.5-4B` / `Qwen3.5-9B` 组成完整的同架构跨尺度泛化对照。**严禁复用任何 4B/9B 或旧版 v3–v6 的轨迹、技能库、案例库或 LoRA adapter，全部严格从原始 `Qwen3.5-2B` 冷启动。**

---

## 一、当前 v7 核心协议红线（不可变更）

1. **L1 反射与并行技能演化（`LAYEREVO_L1_IMPLEMENTATION=v6.1`）**：
   - 使用 `recipe/agent_benchmarks/v6_1_l1.py`（结合 `v6_l1.py` 领域无关反思 `V6_SUCCESS` / `V6_SUCCESS_MERGE`）；
   - Epoch 级全局大纲（`memory_l1.organize_memory`，最多 12 个 section）+ 按 section 并行物化 + 无盲删合并入库；
   - 保留 `check_delete_guard` 防删保护；单条技能 `<= 1,200` 字符、总技能库 `<= 8,000` 字符；
   - 零初始技能冷启动：$S_0 = \emptyset$（`omit_initial_skill=True`）。
2. **L2 加权双通道融合 + 极简三档门控（`weighted-fused-compact-v1`）**：
   - 统一双通道检索打分：`fused(q, d) = 0.6 * cos(q, d) + 0.4 * bm25_norm(q, d)`；
   - Ranked Top-2 不同训练任务（`same_task_excluded=True`，`max_failed=1`，移除 contrastive 配对）；
   - Embedding 模型固定为 `Qwen/Qwen3-Embedding-0.6B`，train-only 冻结索引，禁止 static fallback；
   - **Stage 1（冷启动 C0 + 3 轮联合树演化 `joint-d1..d3`）** 固定使用 `wf_040`（`min_fused=0.40`）；
   - **Stage 2（Native Pre-RL 统一 `Val@8` 选优）** 执行**三档检索门控（`off` / `wf_top2 (min_fused=0.0)` / `wf_040 (min_fused=0.40)`）**：
     - **单轮任务**（`docvqa`、`livemathematicianbench`、`searchqa`）5 个候选：
       `{raw, l1_only, l1_l2_static (0.40), l1_l2_static_top2 (0.0), l2_only}`；
     - **多轮任务**（`alfworld`、`spreadsheetbench`、`officeqa`）7 个候选：
       `{raw, l1_only, l1_l2_dynamic (0.40), l1_l2_static (0.40), l1_l2_static_top2 (0.0), l1_l2_dynamic_top2 (0.0), l2_only}`；
     - `l2_only` 自动继承 `L1+L2` 最高 `Val@8` 候选的 `(l2_timing, l2_min_fused)`。
3. **零 `test@1` 与严格选优纪律**：
   - 全流程**严禁运行任何 `test@1`**（`no_test_at_1 = True`）；`v7.score` 对测试集强制校验 `samples == 8`；
   - 全部选优（Stage 1 节点选择、Stage 2 Pre-RL 门控、Stage 4 最终选型、Stage 5b `L1+L3` 选型）**仅使用未四舍五入的验证集 `Val Avg@8`**，`test_used_for_selection = False`；
   - 平局优先级：`RL > L1+L2 > L1 > L2 > RAW` -> 更早轮次 -> 固定 `ARM_TIE_PRIORITY`。
4. **干净解码与上下文预算（48K）**：
   - `max_context_tokens = 49152`（48K）；
   - `temperature = 1.0`、`top_p = 1.0`、`presence_penalty = 0.0`、移除 `top_k`、`enable_thinking = False`；
   - 运行前务必 `unset LAYEREVO_PROTOCOL_VERSION`，确保使用 v7 锁定的 48K 干净解码协议。
5. **L3 参数训练（Stage 3 VERL V1 + FSDP2 + vLLM + FlashAttention 2）**：
   - 仅对 Stage 2 胜出的单一配置跑 **3 轮连续 GRPO**（无回滚），训练期间严格冻结 `(skills, bank/index, l2_timing, l2_min_fused)`；
   - `rollout.n = 8`、episode 均权损失归一化、零优势组过滤、`beta = 0.02`；
   - LoRA：`r = 16`、`alpha = 32`、`target_modules = all-linear`、`exclude_modules = '.*visual.*'`；
   - **严禁使用 HF/PEFT 替代 VERL 训练栈**。
6. **Stage 5 终测 + 三大消融一次闭环**：
   - 完整测试集 **`Test Avg@8`**（`errors == 0`）覆盖全部 Pre-RL 候选（`raw`、`l1_only`、`l2_only`、全部 `l1_l2_*` 检索变体）与 `selected_final`；
   - **Stage 5a 知识内化**：自动评测 `best_rl_with_context` vs `best_rl_no_l1_l2`（保留最佳 RL LoRA、剥离 L1 与 L2），产出 `internalization_delta_vs_raw` 与 `knowledge_retention_ratio`；
   - **Stage 5b `L1+L3` 消融**：冻结选定 L1 技能、完全关闭 L2（`l2_timing='off'`）跑 3 轮 VERL GRPO + `Val@8` 选优 + `Test Avg@8`（若 Stage 2 已选中 `l1_only`，代码会自动零冗余复用 Stage 3 主线 RL 结果）。
7. **三 Seed 独立复现与防串资产红线（`LAYEREVO_V7_SEED ∈ {42, 43, 44}`）**：
   - 每个基准必须独立跑完 **`seed = 42`、`seed = 43`、`seed = 44`** 三组完整 Stage 0–5（共 `3 × 6 = 18` 组运行）；
   - 三个 seed 共享同一份互斥数据划分 `configs/v4/splits/{benchmark}.json`（`v7.specification` 自动保持 split 不变，并驱动演化采样、分支哈希、RL epoch 种子 `seed + ep` 及评测种子 `seed * 100`）；
   - **严禁跨 seed 复用**任何冷启动轨迹、L1 技能库、L2 案例库/冻结索引、Stage 2 门控结果或 Stage 3/5b LoRA 权重；每个 seed 必须使用完全独立的 `LAYEREVO_V7_RUN_ROOT` 目录：
     - `seed=42` -> `$REPO/runs/v7_qwen35_2b_seed42_48k`
     - `seed=43` -> `$REPO/runs/v7_qwen35_2b_seed43_48k`
     - `seed=44` -> `$REPO/runs/v7_qwen35_2b_seed44_48k`

---

## 二、六个基准划分与 Stage 0–5 全阶段评测矩阵

沿用 `configs/v4/splits/{benchmark}.json` 中的互斥划分：

| 基准标识 | `train` | `val`（`@8` 条数） | `test`（`@8` 条数） | Stage 1 默认 L2 时机 | 最大轮数 | 主指标 |
|---|---:|---:|---:|---|---|---|
| `alfworld` | 39 | 18（144） | 134（1,072） | **Dynamic** | 50 步 | `accuracy` |
| `spreadsheetbench` | 80 | 40（320） | 280（2,240） | **Dynamic** | 30 轮 | `accuracy` |
| `officeqa` | 50 | 24（192） | 172（1,376） | **Dynamic** | 40 工具轮 | `accuracy` |
| `docvqa` | 107 | 53（424） | 374（2,992） | **Static**（多模态） | 1 轮 | `mean_anls` |
| `livemathematicianbench` | 35 | 17（136） | 125（1,000） | **Static** | 1 轮 | `accuracy` |
| `searchqa` | 400 | 200（1,600） | 1,400（11,200） | **Static** | 1 轮 | `accuracy` |

### Stage 0–5 完整执行矩阵（零 `test@1`）

| 阶段 | 执行内容 | 训练集 `@8` | 验证集 `@8`（选优） | 测试集 `@8`（定论） | 关键产物 |
|---|---|:---:|:---:|:---:|---|
| Stage 0 | 协议锁定与预检（`preflight`） | | | | `specification.json`, `preflight/response.json` |
| Stage 1 | 冷启动 C0 + 3 轮联合演化 `joint-d1..d3`（`wf_040`） | ✓ | ✓ | | `cold/`, `nodes/`, `selected_l1_l2.json` |
| Stage 2 | Pre-RL 三档门控统一选优（单轮 5 臂 / 多轮 7 臂） | | ✓ | | `val_pre_rl/selection.json` |
| Stage 3 | Stage 2 胜者固定上下文 3 轮 VERL GRPO（R1–R3） | ✓ | ✓ | | `rl/verl_train/`, `rl/epoch01..03/val/` |
| Stage 4 | 跨 Pre-RL 全部候选与 R1–R3 统一 `Val@8` 选优 | | ✓（汇总） | | `selected_rl.json`, `selected_final.json` |
| Stage 5a | 全 Pre-RL 候选 + `selected_final` + 知识内化（剥离 L1/L2） | | | ✓ | `test_avg8/*`, `v7_summary.json` |
| Stage 5b | `L1+L3` 消融（冻结 L1、关闭 L2；`l1_only` 胜出时自动复用） | ✓ | ✓ | ✓ | `l1_only_rl/summary.json` |

---

## 三、模型准备与 `Qwen/Qwen3.5-2B` 关键排雷说明

### 3.1 下载模型（均无需 Token）

```bash
hf download Qwen/Qwen3.5-2B --local-dir .models/Qwen3.5-2B
hf download Qwen/Qwen3-Embedding-0.6B --local-dir .models/Qwen3-Embedding-0.6B
```

### 3.2 `Qwen3.5-2B` 架构与代码适配核验（必看）

1. **同家族零结构差异**：`Qwen3.5-2B` 与 `Qwen3.5-4B` 同为 `Qwen3_5ForConditionalGeneration`（原生视觉编码器 + 24 层混合线性/全注意力、`tie_word_embeddings=true`、`vocab_size=248320`），`enable_thinking=False`、`reasoning_parser=qwen3`、`tool_call_parser=qwen3_coder` 及 `lora_exclude_modules='.*visual.*'` 全部原生复用。
2. **重要排雷——切勿修改代码中的 API 路由别名 `'qwen3.5-4b'`** ：
   - 在 `local_vllm_pool.py`、`v5_phase.py`、`v7_backend.py`、`dual_proxy.py` 与各 benchmark runner 中，`'qwen35-raw'`（无 LoRA 基座）和 `'qwen3.5-4b'`（有 LoRA 时的 `--lora-modules qwen3.5-4b=<adapter>`）是**内部 API 路由别名**，**并不决定实际加载的模型权重**；
   - 实际加载的底层权重完全由 `LAYEREVO_MODEL_PATH` 控制；
   - **请不要手动把代码中的 `'qwen3.5-4b'` 改成 `'qwen3.5-2b'`**，否则会触发 `resolve_actor_model` / `dual_proxy` 路由不匹配；
   - 验证真实权重加载的唯一标准是：查询 vLLM `/v1/models`，确认 `root` 路径包含 **`Qwen3.5-2B`**（严禁包含 `Qwen3.5-4B`），且所有 LoRA 评测的 `generation_inputs/*/*/turn001.json` 中 `request.model == "qwen3.5-4b"`。
3. **输出目录严格隔离**：
   - 必须按 seed 严格隔离独立路径：`export LAYEREVO_V7_RUN_ROOT="$PWD/runs/v7_qwen35_2b_seed${LAYEREVO_V7_SEED}_48k"`（分别对应 `seed42` / `seed43` / `seed44`）；
   - 禁止继承或复用 4B/9B 的 `runs/` 目录，否则会触发 `Cached v7 backend request differs` 或跨模型资产污染。

---

## 四、锁死算法超参表与硬件加速建议

### 4.1 锁死 RL 算法超参（与 4B v7 `LOCKED_RL_HYPERPARAMS` 100% 对齐，中途禁止修改）

| 基准 | 默认 L2 时机 | `train_batch_size` | `ppo_mini_batch_size` | `lr` | `beta` | `epochs` | `default_mbs` / `logp_mbs` |
|---|---|---:|---:|---:|---:|---:|---|
| `alfworld` | Dynamic | 13 | 13 | `2.0e-5` | 0.02 | 3 | 1 / 1 |
| `spreadsheetbench` | Dynamic | 16 | 8 | `1.5e-5` | 0.02 | 3 | 1 / 2 |
| `officeqa` | Dynamic | 5 | 5 | `1.5e-5` | 0.02 | 3 | 1 / 2 |
| `docvqa` | Static | 1 | 1 | `5.0e-6` | 0.02 | 3 | 2 / 2 |
| `livemathematicianbench` | Static | 5 | 5 | `1.5e-5` | 0.02 | 3 | 1 / 1 |
| `searchqa` | Static | 20 | 10 | `1.5e-5` | 0.02 | 3 | 2 / 4 |

### 4.2 硬件适配与 2B 专属吞吐优化（允许按本机硬件自动调优）

允许 BoWen 根据本机 GPU 数量/显存（8×A100/A800 80GB 或 8×H20 96GB）自动调整**硬件与吞吐参数**（并发、显存占比、Dense Pack token 预算、`rollout_max_num_seqs`、卡数 `WORLD_SIZE`），只需保持上述算法超参、数据划分、干净解码、`Val@8` 选优与 `Test Avg@8` 口径不变，并记录在 `<benchmark>/hardware_tuning.json`：

- **2B 显存极其宽裕（BF16 权重约 4.5 GB/卡）**：
  - 全部 6 个基准在 80GB/96GB 卡上均默认 **`LAYEREVO_V5_ACTIVATION_OFFLOAD=0`**；
  - **CUDA Graph 策略**：5 个文本基准全部开启 LoRA CUDA Graph（`LAYEREVO_LOCAL_VLLM_ENFORCE_EAGER=0`、`LAYEREVO_V5_ENFORCE_EAGER=0`）；**多模态 `docvqa` + LoRA 务必保留 `--enforce-eager`**（`local_vllm_pool.py` 已在 `multimodal + adapter` 时自动加 `--enforce-eager`，VERL 侧保持 `LAYEREVO_V5_ENFORCE_EAGER=1`）以防 graph-capture 崩溃；
  - **Dense Microbatch Packing 保持开启**：80GB 卡推荐 `train=52428 / infer=81920`，96GB 卡推荐 `train=65536 / infer=98304`，`LAYEREVO_DENSE_PACK_MAX_PAD_RATIO=1.25`（切勿在 Ray `worker_process_setup_hook` 中调用 `torch.cuda.*`）；
  - **GPU BF16 Embedding 副本**：推荐 `LAYEREVO_EMB_DEVICE=cuda` 在多卡部署 `Qwen3-Embedding-0.6B`（每副本仅占 ~1.5 GB 显存，远快于 CPU 检索）；若显存紧张可设为 `cpu`；
  - **多基准并行与防低 SM 建议**：若在云集群跑 Phase A（Stage 1 + Stage 2，推理密集），可先设 `LAYEREVO_STOP_AFTER_PRE_RL=1` 共享 8 卡 vLLM 池并行跑 2–3 个基准拉满 SM，随后切到 Phase B（Stage 3–5，VERL 训练密集）8 卡独占逐个完成；本地机器可直接用 `scripts/run_v7_single_node.sh` 单基准一键端到端跑通。

---

## 五、启动命令与上线前 10 分钟 Smoke

### 5.1 必备环境变量

```bash
export REPO="$PWD"                                            # 按实际仓库路径调整
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export LAYEREVO_DATA_ROOT="$REPO"
export LAYEREVO_MODEL_PATH="$REPO/.models/Qwen3.5-2B"
unset LAYEREVO_PROTOCOL_VERSION || true
export LAYEREVO_L1_IMPLEMENTATION="v6.1"
export LAYEREVO_LORA_EXCLUDE_MODULES=".*visual.*"
export LAYEREVO_V7_SEED=42                                    # 三个独立 seed 依次取 42 / 43 / 44
export LAYEREVO_V7_RUN_ROOT="$REPO/runs/v7_qwen35_2b_seed${LAYEREVO_V7_SEED}_48k"
export LAYEREVO_V5_SINGLE_NODE=1
export LAYEREVO_V5_WORLD_SIZE=8                               # 按实际可用 GPU 卡数调整
export LAYEREVO_EMB_DEVICE="cuda"                             # 推荐 GPU BF16；显存受限时可设 cpu
export LAYEREVO_EMBEDDING_ENDPOINT="http://127.0.0.1:28197/v1/embeddings"
export LAYEREVO_VERL_EMBEDDING_ENDPOINT="http://127.0.0.1:28197/v1/embeddings"
export OFFICEQA_MAX_TOOL_TURNS=40
```

### 5.2 上线前 10 分钟 Smoke（跑全量前必做）

1. **协议预检（以 `livemathematicianbench` 为例）**：
   ```bash
   python -u -m recipe.agent_benchmarks.v7_run \
     --benchmark livemathematicianbench \
     --output "$LAYEREVO_V7_RUN_ROOT/livemathematicianbench" \
     --l2-timing static \
     --prepare-only
   ```
   检查生成的 `specification.json`：确认 `version == "v7"`、`l1.implementation == "v6.1"`、`max_context_tokens == 49152`、`no_test_at_1 == true`、`l2.selection == "weighted-fused-compact-v1"`、`l2.min_fused == 0.4`、`sampling.presence_penalty == 0.0` 且 `sampling.top_k == null`。
2. **vLLM 真实权重与无思考解码检查**：拉起 `LocalVLLMPool` 后检查 `curl -s http://127.0.0.1:28102/v1/models`，确认 `root` 包含 `Qwen3.5-2B`（不含 `Qwen3.5-4B`），并验证 `enable_thinking=False` 响应无 `<think>` / `<|channel>thought` 泄漏。
3. **1-step VERL + LoRA 导出核验**：首次进入 RL 前，确认 `prepare_verl_rl_job` 产出的 `config.json` 中 `base_model` 指向 `.models/Qwen3.5-2B`、`lora_exclude_modules == ".*visual.*"`，且导出 LoRA 后能通过 SHA-256 校验并在 `LocalVLLMPool` 正常推理。

### 5.3 正式运行完整 v7（6 个基准）

**方式 A：单机一键端到端（推荐，三 Seed × 六基准，自动含 Stage 0–5 与 `L1+L3` 消融）**

```bash
for seed in 42 43 44; do
  export LAYEREVO_V7_SEED="$seed"
  export LAYEREVO_V7_RUN_ROOT="$REPO/runs/v7_qwen35_2b_seed${seed}_48k"
  for bmk in livemathematicianbench alfworld searchqa docvqa officeqa spreadsheetbench; do
    bash scripts/run_v7_single_node.sh "$bmk"
  done
  python -u -m recipe.agent_benchmarks.v7_run --run-root "$LAYEREVO_V7_RUN_ROOT" --aggregate-only
done
```

> 推荐顺序：`livemathematicianbench`（最快，约 0.5h 内可完成全流程闭环校验）-> `alfworld` -> `searchqa` -> `docvqa` -> `officeqa` -> `spreadsheetbench`；多机并行时按重/中/轻 LPT 调度（重：`spreadsheetbench`, `officeqa`, `searchqa`；中：`docvqa`, `alfworld`；轻：`livemathematicianbench`）。

**方式 B：先跑完主线（含知识内化），再单独补 Stage 5b `L1+L3` 消融**

```bash
# 先跑 Stage 0–5a（跳过 Stage 5b L1+L3）
bash scripts/run_v7_single_node.sh <benchmark> --skip-l1-l3-ablation

# 再补跑 Stage 5b L1+L3 消融
python -u -m recipe.agent_benchmarks.v7_run \
  --benchmark <benchmark> \
  --output "$LAYEREVO_V7_RUN_ROOT/<benchmark>" \
  --l1-l3-only
```

**汇总 6 基准结果表**：

```bash
python -u -m recipe.agent_benchmarks.v7_run \
  --run-root "$LAYEREVO_V7_RUN_ROOT" \
  --aggregate-only
```

### 5.4 基线分工说明（无需另跑外部基线或 Pure RL 基线）

按照第七章的统一报告口径，最终对比报告中的全部基线（`No skill`、`Trace2Skill`、`SkillOpt`、`WikiSkill` 与 `L3 (Pure RL)`）**统一沿用本分支参考报告 `reports/v7_results_summary.html` 中的固定数值，不采用 BoWen 另跑的基线**。因此 BoWen 只需集中算力跑完六个基准的**完整 LayerEvo v7 主线（Stage 0–5，含三档门控、知识内化与 Stage 5b `L1+L3` 消融）**即可，无需额外重跑外部基线或 Pure RL。

---

## 六、提交与验收清单

每个基准交付时必须同时满足以下检查（**全部 `errors == 0`**）：

1. **`specification.json` 与 `hardware_tuning.json`**：
   - `version == "v7"`、`l1.implementation == "v6.1"`、`max_context_tokens == 49152`、`no_test_at_1 == true`、`l2.selection == "weighted-fused-compact-v1"`；
   - `specification.json`、`hardware_tuning.json`、`val_pre_rl/selection.json`、`rl/verl_train/config.json` 与 `v7_summary.json` 中的 `seed` 全部与当前运行种子（`42` / `43` / `44`）严格一致，且 `base_model` 明确指向 `Qwen3.5-2B`。
2. **Stage 1（`cold/`、`nodes/`、`selected_l1_l2.json`）**：
   - 冷启动及各演化节点均有 `parallel_update/parallel_summary.json`、`skill.md`、`frozen_case_index.json` 与 `val/summary.json`；技能库未塌缩、无 `test@1` 目录。
3. **Stage 2（`val_pre_rl/selection.json`）**：
   - 单轮包含 5 个候选（`raw`, `l1_only`, `l1_l2_static`, `l1_l2_static_top2`, `l2_only`），多轮包含 7 个候选（另加 `l1_l2_dynamic`, `l1_l2_dynamic_top2`）；
   - `test_used_for_selection == false`、`samples_per_task == 8`。
4. **Stage 3 & 4（`rl/epoch01..03/val/`、`rl/verl_train/`、`selected_rl.json`、`selected_final.json`）**：
   - `rl/verl_train/config.json` 中 `base_model` 指向 `Qwen3.5-2B`，且当 Stage 2 选中 `*_top2` 时 `environment_config.l2_min_fused == 0.0`（选中 `wf_040` 时为 `0.4`）；
   - 所有导出 LoRA 均通过 `export.json` SHA-256 校验；
   - 抽查 `rl/epoch*/val` 与 `test_avg8/final` 的 `generation_inputs/*/*/turn001.json`，确认 LoRA 评测的 `request.model == "qwen3.5-4b"`（绝非 `qwen35-raw`）。
5. **Stage 5（`test_avg8/`、`l1_only_rl/summary.json`、`v7_summary.json`、`all_summary.json`）**：
   - `v7_summary.json` 中 `errors` 字典所有键均为 `0`，`test_avg8` 包含 `raw`、`l1_only`、`l2_only`、全部 `l1_l2_*`、`selected_pre_rl`、`final`、`best_rl_with_context`、`best_rl_no_l1_l2`、`l1_only_rl_best`、`l1_only_rl_final`；
   - 若发生基础设施中断，请保留已有 `tasks/`、`generation_inputs/` 与 `rl/verl_train/checkpoints/global_step_*` 断点续跑，禁止把基础设施报错计入得分。
6. **汇总交付**：3 个 seed（`42 / 43 / 44`）× 6 基准共 **18 组** `v7_summary.json` 与 3 份 `all_summary.json` 全部齐备且 `errors == 0`，并提交按第七章要求生成的多 Seed 交互式总结报告 `reports/v7_qwen35_2b_results_summary.html`（及配套 `.md`）。

### 启动前本地必跑单测

```bash
python -m pytest -q \
  tests/unit/test_v7_pipeline.py \
  tests/unit/test_v6_l1.py \
  tests/unit/test_v5_protocol.py \
  tests/unit/test_benchmark_concurrency.py \
  tests/unit/test_math_dual_proxy.py \
  tests/unit/test_embedding_proxy.py
```

---

## 七、最终交互式总结报告与统一基线口径要求（必交）

三个 seed（`42 / 43 / 44`）× 六个基准共 18 组实验全部跑完后，**必须附带一份与本分支参考报告 `reports/v7_results_summary.html` 同结构、同风格的多 Seed 可视化交互式汇总报告**（建议命名为 `reports/v7_qwen35_2b_results_summary.html`，并附配套 `reports/v7_qwen35_2b_results_summary.md`），同时呈现 **三 Seed 共同总表（`Mean ± Std`）** 与 **分 Seed（`42 / 43 / 44`）独立完整视图**。

### 7.1 统一基线铁律（务必严格遵守）

- **不采用 BoWen 自己另跑的基线作为最终报告对比基线**；**最终报告中的所有基线行（`No skill`、`Trace2Skill`、`SkillOpt`、`WikiSkill`、`L3 (Pure RL)` 及参考报告内置的 `L3` Val@8 / 在线奖励基线曲线）一律统一沿用参考报告 `reports/v7_results_summary.html` 中的固定数值**（无需重跑任何外部基线或 Pure RL 基线）。
- 报告中**所有相对基线的增减**（Table 1 行内绿/红小字增减、Table 2 `Δ vs. No skill`、Table 4 上下文总增益 / 纯权重内化增益 / 知识保留率）均**统一相对下表中的 `No skill`（均值 `39.22`）计算**：

| 统一沿用基线（源自 `reports/v7_results_summary.html`） | ALFWorld (134) | Spreadsheet (280) | OfficeQA (172) | DocVQA (374) | LiveMath (125) | SearchQA (1,400) | **均值** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`No skill`（统一基准）** | 25.37 | 17.14 | 12.79 | 86.95 | 27.20 | 65.86 | **39.22** |
| `Trace2Skill` | 42.80 | 17.50 | 12.21 | 87.53 | 31.50 | 64.57 | **42.69** (+3.47) |
| `SkillOpt` | 45.30 | 14.00 | 13.37 | 88.27 | 48.70 | 66.43 | **46.01** (+6.79) |
| `WikiSkill` | 53.70 | 21.10 | 16.28 | 89.45 | 49.70 | 65.79 | **49.34** (+10.12) |
| `L3 (Pure RL)`（消融一对照） | 47.95 | 12.95 | 24.13 | 88.71 | 27.40 | 65.47 | **44.44** (+5.22) |

> 注：LayerEvo v7 主线在 Stage 2 / Stage 5 内部仍按协议正常评估并归档 `Qwen3.5-2B` 自身的 `val_pre_rl/raw` 与 `test_avg8/raw`（用于验证集选优与完整运行审计）；但在**最终对外呈现的总结报告（Table 1 / Table 2 / Table 4 及对应图表）中，基线行与相对增减统一锁定采用上表参考报告基线，不替换为 BoWen 自跑基线**。

### 7.2 报告必须包含的内容结构（严格对齐 `reports/v7_results_summary.html`）

0. **三 Seed 共同总表（Table 0 · `Mean ± Std` + 图 0a / 图 0b + 分 Seed 切换栏）**：
   - 顶层汇总 `Seed 42 / 43 / 44` 三组独立运行的 **`L1+L2` 与 `L1+L2+L3` 三 Seed 均值 ± 标准差（`Mean ± Std`）**，支持展开/折叠各 Seed 明细行，并配套宏平均横向排行图（图 0a）与六基准均值 + 各 Seed 散点分布图（图 0b）；
   - 提供交互式切换标签（`Seed 42` / `Seed 43` / `Seed 44` / `三 Seed 全部展开`），每个 Seed 独立面板均完整包含下方主实验与三大消融。
1. **顶部标题与元信息**：将模型标识更新为 **`Qwen/Qwen3.5-2B · 48K Context · 3 Seeds (42 / 43 / 44)`**，并注明「LayerEvo 实验数据为 Qwen3.5-2B v7 三 Seed 实测结果（18/18 Runs, 0 Errors），基线统一沿用参考报告 `reports/v7_results_summary.html`」。
2. **主实验（Table 1 + 图 1a / 图 1b）**：
   - 上半区放沿用的 4 行不训练基线（`No skill`、`Trace2Skill`、`SkillOpt`、`WikiSkill`）+ BoWen 实测的 **`L1+L2 (LayerEvo, Qwen3.5-2B)`**；
   - 下半区放 BoWen 实测的 **`L1+L2+L3 (LayerEvo, Qwen3.5-2B)`**；
   - 配套图 1a（六基准宏平均横向排行）与图 1b（分基准对比柱状图），以及顶部 4 张 KPI 汇总卡片。
3. **消融实验一：层级消融与训练奖励曲线分析（Table 2 + 图 2a / 图 2b）**：
   - Table 2 覆盖 `No skill`（沿用 39.22）、`L1`、`L2`、`L3 (Pure RL)`（沿用 44.44）、`L1+L2`、`L1+L3`、`L1+L2+L3` 全层级组合及 `Δ vs. No skill`；
   - 图 2a 展示 6 基准 `Val@8` 演进曲线（基座 -> 上下文 -> RL1 -> RL2 -> RL3）；
   - 图 2b 从各基准 `rl/verl_train/metrics.jsonl` 与 `l1_only_rl/rl/verl_train/metrics.jsonl` 提取真实 Epoch 3 step 级在线训练奖励 `critic/rewards/mean` 与零方差跳过步数 `skip` 汇总表及结论分析。
4. **消融实验二：L2 检索方法消融（Table 3 + 图 3）**：
   - Table 3 展示 v7 实跑全候选（`L1 (L2 off)`、`L2`、`Static wf_040`、`Static wf_top2`、`Dynamic wf_040`、`Dynamic wf_top2`），每格上行 Test Avg@8、下行 Val@8，绿色高亮三档门控选中项；
   - 图 3 展示 L2 检索阈值对比柱状图与文字分析。
5. **消融实验三：知识内化性（Table 4 + 图 4）**：
   - Table 4 对比 `No skill`（沿用 39.22）、`Best RL (带上下文)`、`Best RL (剥离 L1/L2)`，给出上下文总增益、纯权重内化增益、知识保留率及内化模式标签；
   - 图 4 展示 6 基准 + Macro Avg 知识内化哑铃图与结论分析。
6. **交互功能与协议速查**：保留 `reports/v7_results_summary.html` 的顶部编辑/预览切换工具栏、单元格直编实时重算、保存 HTML / 导出 Word / 导出 MD / 打印 PDF 功能，以及底部折叠的 `Qwen3.5-2B` v7 实验协议与超参速查表。
