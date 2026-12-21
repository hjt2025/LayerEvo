# 给 BoWen 的 v6 六基准全流程任务书（终版）

日期：2026-12-21。本任务书定义 **LayerEvo v6**（期望为论文最后一个实验版本）的完整协议、评测矩阵、代码入口与验收标准。**旧版 v5 已停用，后续六基准全部统一按 v6 执行**。

> 已在 ALFWorld 上实测验证（方案 1 改动）：
> - `cold/epoch01` 技能数：**1 条 → 6 条**（`add: 6, modify: 12, delete: 0`）；
> - `cold/val_l1`（纯 L1 验证 Avg@8）：`59/144 (40.97%)` → **`78/144 (54.17%)`（+13.20 pp）**；
> - `cold/val`（L1+L2 验证 Avg@8）：`85/144 (59.03%)` → **`88/144 (61.11%)`（+2.08 pp）**；
> - `joint-d1/epoch02/train`：`169/312 (54.17%)` → **`185/312 (59.29%)`（+5.12 pp）**，技能增至 **10 条**。

---

## 一、核心原则与 v6 相对 v5 的关键改动

1. **L1 反射与规划升级（`recipe/agent_benchmarks/v6_l1.py`）**：
   - **领域无关反思提示词**：使用 `V6_SUCCESS` / `V6_SUCCESS_MERGE`（移除 `filenames` / `sheet names` / `years` 等跨基准泄漏词）。
   - **恢复 v1.7 多条规划策略（方案 1）**：移除 `skill_generalization.POLICY` 与 `skill_generalization.REVIEW` 对“单条精简规则”的偏置；不再设置 `model.max_skill_actions = 1` 硬锁；明确鼓励补充缺失能力族（*"Multiple skills can be added, with each materialized in a separate model call"*）。
   - **防删保护（`check_delete_guard`）**：规则库 `>= 2` 条时，禁止在未指名现存替代规则 `rNNN` 的情况下删除已有规则（避免 v1.7 的高增删抖动）。
   - **预算放宽**：总库上限 `max_skill_characters = 8000`（单条 `<= 1200` 字符），单条步数上限从 `6` 放宽至 **`8`**（`v5_l1.py` 已支持按 `guard['max_steps']` 透传，不影响旧 v5 记录）。
2. **消融最终口径升级为测试集 `@8`（`recipe/agent_benchmarks/v5_l2_ablation.py`）**：
   - `ablation_test_samples(spec)` 在 `spec['l1']['implementation'] == 'v6'` 时固定返回 **`8`**。
   - **所有消融臂**（主臂、`alternatives`、`l1_only`、`l2_only`）均跑**完整测试集 Avg@8**，不复用 `@1` 结果，保证消融结论足够置信。
3. **其余底座规范沿用已验证的 48K 干净协议**：
   - 干净解码：`temperature=1.0`, `top_p=1.0`, `presence_penalty=0.0`, 移除 `top_k`, `enable_thinking=False`；
   - 上下文预算：`49152`（48K）；
   - L2 门控：`min_semantic=0.6`（`Qwen/Qwen3-Embedding-0.6B`，train-only 冻结索引，禁止 static fallback）；
   - RL 训练栈：**VERL V1 + FSDP2 + vLLM + FlashAttention 2**，episode 均权归一化 + 零优势组过滤，**3 轮 GRPO**；禁止 HF/PEFT；
   - 择优纪律：**仅使用未四舍五入的验证集 `avg@8`**，同分优先 `RL > L1+L2 > L1`，**测试集全程不参与任何选择**（`test_used_for_selection = False`）。

---

## 二、通用 v6 评测矩阵（全 6 个 benchmark 必测）

- **验证集 `@8`**：唯一用于分支保留/分裂、L2 策略选择和最终择优的信号；
- **测试集 `@1`**：轻量过程监控，不影响算法与择优；
- **测试集 `@8`**：**主表与消融表的最终定论口径**，全部必须跑完且 `errors = 0`。

| 阶段 / 节点 | 训练集 `@8` | 验证集 `@8`（选优） | 测试集 `@1`（监控） | 测试集 `@8`（定论） |
|---|:---:|:---:|:---:|:---:|
| 纯基线（raw） | | | | ✓ |
| 冷启动 C0 | ✓ | ✓ | ✓ | |
| 演化节点 J1 / J2 / ... | ✓ | ✓ | ✓ | |
| `selected_l1_l2` | | ✓ | ✓ | |
| 消融：L2 注入时机变体 | | ✓ | ✓ | ✓ |
| 消融：`l1_only` | | | ✓ | ✓ |
| 消融：`l2_only` | | | ✓ | ✓ |
| RL R1 / R2 / R3 | | ✓ | ✓ | |
| `selected_final` | | | ✓ | ✓ |

> 注：如果某节点（如 `selected_l1_l2`、`selected_final`）已测过测试集 `@1`，沿用软链复用不重复跑。`cold`（C0）的验证集包含纯 L1（`val_l1`）与 L1+L2（`val`）两次 `@8`；`selected_l1_l2` 若非 C0 需补测一次纯 L1 `val_l1_only` `@8`。

---

## 三、六个基准数据划分与 L2 时机

沿用 `configs/v4/splits/{benchmark}.json` 中的互斥划分（严格重新从原始 `Qwen3.5-4B` 冷启动，**严禁复用旧 v3/v4/v5 轨迹、skill、案例库或 adapter**）：

| 基准标识 | `train` | `val`（`@8`） | `test` | L2 时机 | 主指标 |
|---|---:|---:|---:|---|---|
| `alfworld` | 39 | 18（144 条） | 134 | **Dynamic**（50 轮） | `accuracy` |
| `spreadsheetbench` | 80 | 40（320 条） | 280 | **Dynamic**（30 轮） | `accuracy` |
| `officeqa` | 50 | 24（192 条） | 172 | **Dynamic**（40 轮） | `accuracy` |
| `docvqa` | 107 | 53（424 条） | 374 | **Static**（单轮多模态） | `mean_anls` |
| `livemathematicianbench` | 35 | 17（136 条） | 125 | **Static**（单轮） | `accuracy` |
| `searchqa` | 400 | 200（1,600 条） | 1,400 | **Static**（单轮） | `accuracy` |

---

## 四、统一启动入口与环境变量

### 4.1 必备环境变量

```bash
export PYTHONPATH=/home/tsinghua/LayerEvo   # 按实际仓库路径调整
export LAYEREVO_L1_IMPLEMENTATION=v6
export LAYEREVO_V5_RUN_ROOT="$PWD/runs/v6_runs_48k"
export LAYEREVO_V5_SINGLE_NODE=1            # 单机多卡；双机设 0 且 WORLD_SIZE=2
export LAYEREVO_V5_WORLD_SIZE=8             # 按实际可用训练卡数设置
export LAYEREVO_V5_TRAIN_BATCH_SIZE=1
export LAYEREVO_EMBEDDING_ENDPOINT="http://127.0.0.1:28197/v1/embeddings"
```

### 4.2 协议预检（每基准先跑）

```bash
python -u -m recipe.agent_benchmarks.v5_run \
  --benchmark <benchmark> \
  --output "$LAYEREVO_V5_RUN_ROOT/<benchmark>" \
  --l2-timing <dynamic|static> \
  --prepare-only
```

### 4.3 运行全流程（C0 → 联合演化 → `selected_l1_l2` → L2 消融 `@8` → RL R1–R3 → `selected_final` → `test_avg8/final`）

```bash
python -u -m recipe.agent_benchmarks.v5_run \
  --benchmark <benchmark> \
  --output "$LAYEREVO_V5_RUN_ROOT/<benchmark>" \
  --l2-timing <dynamic|static>
```

> - 纯基线 `raw` 测试集 `@8` 可用同一干净解码接口（`v5_phase.phase` + `v3.INITIAL` + `use_l2=False` + `samples=8` + `seed=4200`）并行跑，输出至 `$LAYEREVO_V5_RUN_ROOT/<benchmark>/test_avg8/raw`。
> - `LAYEREVO_V5_MANAGE_DUAL_VLLM=0` 时需自行通过 `LAYEREVO_V5_VLLM_BASE`、`LAYEREVO_V5_REFLECTION_BASE` 指向 `dual_proxy`（端口如 `28102`）。
> - 如需阶段性只跑到 L1+L2（不含 RL），可临时加 `LAYEREVO_STOP_AFTER_L1_L2=1`；**正式交付需跑完完整流程**。

### 4.4 调度与吞吐优化（已内置）

- `recipe/agent_benchmarks/embedding_proxy.py`：最小在途数（least-inflight）路由，推荐多副本 CPU `Qwen3-Embedding-0.6B`（`float32`，维度 `1024`，`0` 显存占用）避免动态检索卡死 GPU。
- `recipe/math_evolution/dual_proxy.py`：每 2s 轮询各卡 `/metrics`（`kv_cache_usage_perc`、`num_requests_waiting`），高水位自动避让防止抢占抖动。
- `recipe/agent_benchmarks/v5_phase.py` + `concurrency.py`：支持 `LAYEREVO_V5_ADAPTIVE=1`、`LAYEREVO_V5_METRICS_ENDPOINTS=...`、`LAYEREVO_V5_CONCURRENCY=...`；动态并发上限按卡数自动缩放（多轮 `16/卡`，单轮 `24/卡`）。

---

## 五、本地已跑进度（避免重复算力）

- **本地已启动并在跑**：
  - `alfworld` v6 全流程（已完成 C0：`val_l1` `54.17%`、`val` `61.11%`；J1 train `59.29%`、10 条技能，`val` 进行中）；
  - `livemathematicianbench` v6 仅 L1+L2（C0 train `32/280 = 11.43%` 已完成，反思中）；
  - `livemathematicianbench` 纯基线 `test_avg8_raw`（`433/1,000` 进行中）。
- **已完成的旧 v5 对照**：
  - `alfworld` v5：`raw` Avg@8 `508/1,072 (47.39%)`，最终版 Avg@8 `552/1,072 (51.49%)`（仅作对照，不再跑新 v5）。
- 请 BoWen 优先认领其余基准（`spreadsheetbench`、`officeqa`、`docvqa`、`searchqa`），并在需要时补齐 `livemathematicianbench` v6 的 RL 与消融 `@8`。

---

## 六、提交与验收清单

每个基准完成时请确认以下文件齐备、且全部 `errors == 0`：

1. `specification.json`（确认 `l1.implementation == "v6"`、`l1.max_skill_characters == 8000`、`context_tokens == 49152`、`l2.min_semantic == 0.6`）
2. `cold/epoch01/v6_contract_audit.json` 与 `cold/skill.md`（检查技能条目数、`add/modify/delete` 统计，确认未塌缩成 1 条通用规则）
3. `cold/val_l1/summary.json`、`cold/val/summary.json` 及各 `nodes/*/val/summary.json`
4. `selected_l1_l2.json`、`selected_l1_l2/test/response.json`
5. `l2_injection_ablation/comparison.json`（确认 `request.json` 中 **`samples_per_task == 8`**，主臂 / `alternatives` / `l1_only` / `l2_only` 均为测试集 `@8` 且 `errors == 0`）
6. `rl/epoch01–03/val/summary.json` 及 VERL 导出收据与哈希校验
7. `selected_final.json`、`selected_final/test/response.json`
8. `test_avg8/summary.json`（确认含 **`raw`** 与 **`final`** 完整测试集 `@8`，`errors == 0`）
9. 若发生基础设施中断，请保留已有 `tasks/` 与 `generation_inputs/` 断点续跑，禁止把基础设施错误计入得分或触发分裂。

### 提交前本地必跑单测

```bash
python -m pytest -q \
  tests/unit/test_v6_l1.py \
  tests/unit/test_v5_protocol.py \
  tests/unit/test_benchmark_concurrency.py \
  tests/unit/test_math_dual_proxy.py \
  tests/unit/test_embedding_proxy.py
```
