# BoWen 8×H100 / 8×A100 实验一键启动指南（ALFWorld v2.x L1 迁移 + Top-3 L1 + 6 轮 RL）

> **2026-12-14：本次 ALFWorld 补跑以 [四组独立任务书](docs/BOWEN_ALFWORLD_FOUR_GRPO_TASK_20261214.md) 为准：v1.7 Static＋Contrastive 优先，然后原 Top-3，各 3 轮且训练／评测必须带对应 L2。下文历史 Stage 1／六轮脚本不代表本次任务已支持带 L2 训练。**

> **给 AI Coding Agent（Claude Code / Codex / Antigravity）的一键启动指令**
>
> 如果你准备直接让 AI 帮你跑完整个流程，直接把下面这段话发给它即可：
>
> ```text
> 请完整阅读仓库根目录的 BOWEN_ALFWORLD_QUICKSTART.md，按文档里的顺序在这台 8 卡 H100/A100 机器上执行：
> 1. 检查 GPU、磁盘、Python/vLLM/ALFWorld/veRL 环境与模型权重（Qwen3.5-4B 与 Qwen3-Embedding-0.6B），缺什么按文档安装/下载；
> 2. 启动本机多卡 vLLM + Embedding + Proxy 集群并运行 1 题冒烟测试，确认 0 报错；
> 3. 启动 Stage 1（ALFWorld v2.x L1 全量 7 个版本：v2.9 / v2.4 / v2.6 / v2.1 + v2.7 / v2.7.1 / v2.8），支持断点续跑；
> 4. Stage 1 全部完成并产出 l1_leaderboard.json 后，自动取 Top 3 L1 版本进入 Stage 2（每个最优 L1 冻结最优技能 + 6 轮在线 GRPO RL + 每轮 134 题 unseen test 评测）；
> 5. 严格遵守文档里的协议不变量（不要改采样参数、split、轮数或 reward），每完成一个阶段向我汇报分数表。
> ```

---

## 0. 实验目标与协议不变量（严禁修改）

本分支（`BoWen`）把我们在 **SpreadsheetBench** 与 **OfficeQA** 上验证出的最优 L1 / Case Memory 进化版本全部迁移到了 **ALFWorld**，并在 8×H100 / 8×A100 上完成两阶段闭环实验：

- **Stage 1（ALFWorld L1 迁移全量对比，共 7 个版本，各 3 Epoch）**：
  - **Wave 1（纯 L1 / 反思方法）**：
    - **`v2.9`**：单轨迹 Map-Reduce 反思 + 成功/失败分离合并 + 防幻觉合约校验（OfficeQA 24r #1）
    - **`v2.4`**：128K 长上下文反思 + 4K 精简短指南技能（OfficeQA 40r #1）
    - **`v2.6`**：Scoped 1-op 局部技能编辑 + 训练集 Replay 门控（OfficeQA 40r #2）
    - **`v2.1`**：干净隔离上下文纯 L1（SpreadsheetBench 纯 L1 #1）
  - **Wave 2（L1 + Case Memory 混合方法，自动以 `v2.9` Ep1 训练集记忆作为 seed）**：
    - **`v2.7`**：L1 + 静态 Top-2 混合检索具体案例（SpreadsheetBench 总榜 #1）
    - **`v2.7.1`**：L1 + 按步动态替换检索案例（SpreadsheetBench 唯一单调递增）
    - **`v2.8`**：12K Scoped 1-op L1 + 紧凑对比相关性门控案例记忆
- **Stage 2（Top 3 最优 L1 + 6 轮在线 GRPO RL）**：
  - 按 Stage 1 自动产出的 `l1_leaderboard.json` 取 **`selected_test_score` 最高的前 3 组 L1**（也可手动 `--l1-runs` 指定）；
  - 冻结每组的最优 L1 技能（`omit_initial_skill=True`，无 L2、无人工 expert plan），在 `39+18=57` 个训练任务上连续跑 **6 轮在线 GRPO**（每轮 57 步 × 8 条采样 = 456 条轨迹，LoRA `r=16, alpha=32, all-linear`, `lr=1e-6`, `beta=0.02`，原生环境成败 reward `1/0`，observation mask 出 loss）；
  - 每跑完 1 轮 RL（`epoch01`..`epoch06`）导出 LoRA 并在 **全部 134 题 unseen test** 上评测，对齐我们已有基线参考（无技能基线 `34/134 = 25.37%`，历史最优 `v1.7` L1 `64/134 = 47.76%`，`v1.7 + 6 轮 RL` `80/134 = 59.70%`）。

**必须保持不变的协议参数**：
- 模型：`Qwen/Qwen3.5-4B`（BF16，非思考模式 `enable_thinking=False`）
- 采样：`temperature=1.0`, `top_p=1.0`, `top_k=40`, `presence_penalty=2.0`, `max_output_tokens=4096`
- 环境：固定 **ALFWorld 0.4.2**，`39 train / 18 val / 134 unseen test`（L1/RL 仅用 `train+val=57` 题，`test=134` 题严格只做评测）
- 最大步数：`50` 步/局；无初始技能（`omit_initial_skill=True`）；无外部工具或 walkthrough 泄露

---

## 1. 硬件与目录规划（8×H100 / 8×A100 单机）

- **Stage 1（L1 进化）**：`scripts/bowen_8gpu/serve_8gpu.sh` 在单机 8 卡上直接起 **8 个本地 vLLM `Qwen3.5-4B` 实例**（端口 `18100..18107`，支持 128K 上下文与 Prefix Caching）+ GPU 7 伴生 **1 个 `Qwen3-Embedding-0.6B` 实例**（端口 `28196`，仅占 ~1.5GB 显存）+ 本地双代理 `:18092`（32K Actor + 多轮前缀亲和路由）与 `:28094`（128K 长上下文反思）。**完全不依赖原实验室 SSH 隧道、systemd 或外部 API**。
- **Stage 2（6 轮 GRPO RL）**：自动先 `stop_8gpu.sh` 释放全部 8 卡 → 用 `scripts/bowen_8gpu/run_single_node_grpo.sh` 单机多卡 FSDP2 + vLLM 跑 1 轮 GRPO（80GB H100/A100 默认关闭 CPU offload，极快）→ 起本地带 `--adapter` 的 8 卡 vLLM 评测 134 题 unseen test → 释放 GPU 进入下一轮。
- **磁盘空间建议**：至少 **150 GB** 空闲（模型权重 ~10 GB + Stage 1 轨迹 ~10 GB + Stage 2 checkpoints ~30–60 GB）。

---

## 2. 环境准备（首次运行执行一次）

### 2.1 拉取 `BoWen` 分支
```bash
git clone -b BoWen <YOUR_REPO_URL> LayerEvo
cd LayerEvo
```

### 2.2 准备主环境 `.venv` + ALFWorld 0.4.2 数据
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
pip install openai transformers huggingface_hub jsonschema pyyaml pillow pyarrow pytest

# 安装固定版本 ALFWorld 0.4.2 + TextWorld 1.7.0 并下载数据到 data/alfworld
bash recipe/alfworld/install.sh

# 验证 ALFWorld 0.4.2 与 39/18/134 切分
.venv/bin/python -m pytest -q tests/unit/test_alfworld_v21_adapter.py
```

### 2.3 准备 vLLM 推理环境（建议独立 venv 或直接装入 `.venv`）
需要支持 `Qwen3.5-4B` + `--reasoning-parser qwen3` + `--tool-call-parser qwen3_coder`（参考版本：`vllm>=0.29.0` 或最新支持 Qwen3.5 的 vLLM）：
```bash
# 如使用独立 venv，启动 serve_8gpu.sh 时传 VLLM_BIN=/path/to/vllm
which vllm || pip install "vllm>=0.29.0"
```

### 2.4 下载模型权重到 `.models/`
```bash
mkdir -p .models
huggingface-cli download Qwen/Qwen3.5-4B --local-dir .models/Qwen3.5-4B
huggingface-cli download Qwen/Qwen3-Embedding-0.6B --local-dir .models/Qwen3-Embedding-0.6B
```
> 若权重已在机器其他目录，无需重复下载，运行时导出环境变量即可：
> ```bash
> export LAYEREVO_MODEL_PATH=/your/path/to/Qwen3.5-4B
> export LAYEREVO_EMBED_MODEL_PATH=/your/path/to/Qwen3-Embedding-0.6B
> ```

### 2.5 准备 Stage 2 的 veRL RL 环境（`~/.venvs/layerevo-verl`）
Stage 1 跑完前可先跳过，或在开始 Stage 2 前一次性装好：
```bash
# 安装 uv 后运行仓库内置脚本（自动拉取 verl v0.9.1 并通过 preflight 校验）
export VERL_ENV="$HOME/.venvs/layerevo-verl"
bash recipe/verl/setup_env.sh
```
> 注意：如果 `recipe/verl/patches/` 中有 Qwen3.5 mRoPE jagged-layout 补丁，确认 `recipe/verl/preflight.py` 通过即可。

---

## 3. 启动 8 卡推理集群 & 1 分钟冒烟验证

```bash
export LAYEREVO_EXTERNAL_BACKEND=1
export LAYEREVO_GPU_COUNT=8
export ALFWORLD_CONCURRENCY=64

# 1) 启动 8 卡本地 vLLM + Embedding(:28196) + 双代理(:18092 / :28094)
bash scripts/bowen_8gpu/serve_8gpu.sh --gpus 8

# 2) 健康检查（应看到 qwen3.5-4b、qwen35-raw 与 Qwen3-Embedding-0.6B）
curl -fsS http://127.0.0.1:18092/v1/models
curl -fsS http://127.0.0.1:28196/v1/models
curl -fsS http://127.0.0.1:18092/layerevo/admission

# 3) 单题快速冒烟（验证 ALFWorld 0.4.2 + :18092 推理完全打通）
.venv/bin/python - <<'PY'
import asyncio, pathlib
from recipe.alfworld import v21_adapter as alfworld
src = alfworld.prepare_source(pathlib.Path('runs/bowen_smoke/source'))
tid = alfworld.items()
first = next(iter(tid))
state = {'skills': '', 'skill_entries': [], 'omit_initial_skill': True, 'workflow': {}, 'adapter': None}
res = asyncio.run(alfworld.phase(pathlib.Path('runs/bowen_smoke/check'), [first], state, samples=1, label='smoke'))
print('SMOKE OK:', res)
PY
```

---

## 4. Stage 1：一键启动 ALFWorld v2.x 全量 L1 实验（7 版本）

确认上面 `SMOKE OK` 后，用 `tmux` / `nohup` 后台启动 Stage 1（全程断点续跑，中断后原命令重跑即可接上）：

```bash
export LAYEREVO_EXTERNAL_BACKEND=1
export LAYEREVO_GPU_COUNT=8
export ALFWORLD_CONCURRENCY=64

mkdir -p runs/bowen_alfworld_suite
nohup .venv/bin/python -u scripts/bowen_8gpu/run_alfworld_l1_suite.py \
    --output runs/bowen_alfworld_suite \
    --wave1 v2.9 v2.4 v2.6 v2.1 \
    --wave2 v2.7 v2.7.1 v2.8 \
    --top-k 3 \
    > runs/bowen_alfworld_suite/stage1.log 2>&1 &
```

### Stage 1 运行机制与进度监控
- 自动先跑完（或复用）134 题无技能 Baseline；
- **Wave 1**：先跑 `v2.9`（3 轮），随后并行启动 `v2.4`、`v2.6`、`v2.1`（复用 `v2.9` 同批 Ep1 无技能轨迹，严格同起点对比）；
- **Wave 2**：自动提取 `v2.9` Ep1 的训练集 `experience_memory.json` 作为 seed，并行跑 `v2.7`、`v2.7.1`、`v2.8`；
- 全部完成后自动输出排行榜：`runs/bowen_alfworld_suite/l1_leaderboard.json`（含自动选出的 `top_k_for_rl` 前 3 组）。

监控命令：
```bash
tail -f runs/bowen_alfworld_suite/stage1.log
curl -fsS http://127.0.0.1:18092/layerevo/admission
curl -fsS http://127.0.0.1:18092/layerevo/scheduler
nvidia-smi
```

---

## 5. Stage 2：一键启动最优三组 L1 + 6 轮在线 GRPO RL

等 Stage 1 生成 `runs/bowen_alfworld_suite/l1_leaderboard.json` 后，启动 Stage 2（脚本会自动停掉 serving vLLM → 释放全部 8 卡训练 GRPO → 每轮训完自动起带 LoRA 的 8 卡 vLLM 评测 134 题 → 自动进入下一轮，同样完全支持断点续跑）：

```bash
export VERL_ENV="${VERL_ENV:-$HOME/.venvs/layerevo-verl}"
export ALFWORLD_CONCURRENCY=64

nohup .venv/bin/python -u scripts/bowen_8gpu/run_top3_l1_plus_6rl.py \
    --leaderboard runs/bowen_alfworld_suite/l1_leaderboard.json \
    --output runs/bowen_alfworld_suite/top3_l1_6rl \
    --epochs 6 \
    --gpus 8 \
    > runs/bowen_alfworld_suite/stage2_rl.log 2>&1 &
```

> **提示（A100 40GB 或显存紧张时）**：若机器是 40GB 版 A100 而非 80GB，只需多加一个 `--offload` 参数（启用 FSDP2 param/optimizer offload）；80GB H100/A100 默认不加 `--offload` 速度最快。
>
> **手动指定三组 L1（可选）**：如果想手动指定某三个 L1 目录而不按排行榜自动选，用：
> ```bash
> .venv/bin/python -u scripts/bowen_8gpu/run_top3_l1_plus_6rl.py \
>     --l1-runs runs/alfworld_l1_bowen_v29 runs/alfworld_l1_bowen_v27 runs/alfworld_l1_bowen_v24 \
>     --output runs/bowen_alfworld_suite/top3_l1_6rl \
>     --epochs 6 --gpus 8
> ```

---

## 6. 常见问题排查（给 AI Agent 快速自愈）

1. **`serve_8gpu.sh` 启动超时 / 显存报错**：检查 `runs/bowen_8gpu_cluster/vllm_gpu0.log` 与 `vllm_embedding.log`；若 GPU 数不是 8（例如只分配了 4 卡），改传 `--gpus 4`。
2. **`Qwen3-Embedding-0.6B` 未下载导致 Wave 2 报错**：下载到 `.models/Qwen3-Embedding-0.6B` 后重启 `serve_8gpu.sh` 即可（已完成的 Wave 1 不会重跑）。
3. **Stage 2 GRPO 出现 NCCL 通信问题**：单机 8 卡默认走 NVLink/PCIe；若容器内禁用 IB 导致挂起，可在启动前加 `export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=0`。
4. **随时释放全部 GPU**：执行 `bash scripts/bowen_8gpu/stop_8gpu.sh`。

---

## 7. 跑完后需要回传的关键产物

实验全部跑完后，只需把以下轻量 JSON/MD 文件打包发回即可（无需回传大体积 checkpoint 权重）：
1. `runs/bowen_alfworld_suite/l1_leaderboard.json`（Stage 1 全部 7 组 L1 排行榜）
2. `runs/bowen_alfworld_suite/top3_l1_6rl/top3_l1_6rl_summary.json`（Stage 2 Top 3 × 6 轮 RL 完整曲线）
3. `runs/alfworld_l1_bowen_*/summary.json` 与各组最优 `fixed_skill.md`
4. `runs/bowen_alfworld_suite/top3_l1_6rl/rank*/epoch*/test/summary.json`
