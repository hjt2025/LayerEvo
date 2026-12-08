# BoWen 8×H100/A100 帮跑指南：5 Benchmark Top-3 L1 → 3-Epoch L3 GRPO

本分支已打包好 **5 个 Benchmark（LiveMath、DocVQA、SearchQA、OfficeQA 40r、SpreadsheetBench）** 各自全局指标 **Top-3 的已进化 L1 策略包**（共 15 组），并已预计算好 Case Memory 检索结果与 SpreadsheetBench 初始 prompt，可直接单机 8 卡启动 **3-Epoch L3 GRPO** 训练与 held-out test 评测（**无需启动 Embedding 服务、无需拷贝原机 `runs/` 目录**）。

---

## 1. 已导出的 15 组 Top-3 L1 策略包（`artifacts/bowen_4bmk_top3_l1/`）

| Benchmark | Rank | L1 版本 & Epoch | Baseline | L1 成绩 | 策略形态 | L3 GRPO 奖励 |
| :--- | :---: | :--- | :---: | :---: | :--- | :--- |
| **LiveMath** (`35/17/125`) | #1 | `v2.7.1` E3 | `34/125` (`27.20%`) | **`48/125` (`38.40%`)** | Skill + Case Memory（已预检索） | `0/1` 选项正确率 |
| | #2 | `v2.7` E1 | `34/125` (`27.20%`) | **`42/125` (`33.60%`)** | Skill + Case Memory（已预检索） | `0/1` 选项正确率 |
| | #3 | `v2.8` E3 | `34/125` (`27.20%`) | **`41/125` (`32.80%`)** | Skill + 紧凑对比 Case Memory | `0/1` 选项正确率 |
| **DocVQA** (`107/53/374`) | #1 | `v1.7` E2 | ANLS `86.95%` | **ANLS `90.65%`** (`315/374`) | 纯 Skill | **连续 ANLS `[0, 1]`** |
| | #2 | `v2.4` E3 | ANLS `86.95%` | **ANLS `90.18%`** (`308/374`) | 纯 Skill | **连续 ANLS `[0, 1]`** |
| | #3 | `v2.7.1` E1 | ANLS `86.95%` | **ANLS `89.69%`** (`307/374`) | Skill + Case Memory（已预检索） | **连续 ANLS `[0, 1]`** |
| **SearchQA** (`400/200/1400`) | #1 | `v2.6` E3 | EM `65.86%` (`922`) | **EM `65.86%` (`922`, F1 `74.34%`)** | 纯 Skill（非空进化最高） | `0/1` SQuAD EM |
| | #2 | `v2.1` E2 | EM `65.86%` (`922`) | **EM `65.86%` (`922`, F1 `73.24%`)** | 纯 Skill | `0/1` SQuAD EM |
| | #3 | `v1.7` E2 | EM `65.86%` (`922`) | **EM `65.43%` (`916`, F1 `73.07%`)** | 纯 Skill | `0/1` SQuAD EM |
| **OfficeQA 40r** (`50/24/172`) | #1 | `v2.4` 40r E3 | `22/172` (`12.79%`) | **`31/172` (`18.02%`)** | 纯 Skill（40 轮工具） | `0/1` EM (`max_rounds=40`) |
| | #2 | `v2.6` 40r E1 | `22/172` (`12.79%`) | **`29/172` (`16.86%`)** | 纯 Skill（40 轮工具） | `0/1` EM (`max_rounds=40`) |
| | #3 | `v2.3` 40r E2 | `22/172` (`12.79%`) | **`25/172` (`14.53%`)** | 纯 Skill（40 轮工具） | `0/1` EM (`max_rounds=40`) |
| **SpreadsheetBench** (`80/40/280`) | #1 | `v2.7` E2 | `48/280` (`17.14%`) | **`68/280` (`24.29%`)** | Skill + Case Memory（已预检索） | `0/1` Excel 精确比对 (`max_rounds=30`) |
| | #2 | `v2.1` E1 | `48/280` (`17.14%`) | **`67/280` (`23.93%`)** | 纯 Skill | `0/1` Excel 精确比对 (`max_rounds=30`) |
| | #3 | `v2.9` E3 | `48/280` (`17.14%`) | **`65/280` (`23.21%`)** | 纯 Skill | `0/1` Excel 精确比对 (`max_rounds=30`) |

---

## 2. 一键启动（单机 8×H100 / 8×A100 80GB）

### 前置数据确认（如本机尚未物化数据）
```bash
git checkout BoWen && git pull origin BoWen

# 若缺少 SearchQA 数据（约 2 分钟，国内可加 HF_ENDPOINT=https://hf-mirror.com）：
HF_ENDPOINT=https://hf-mirror.com .venv/bin/python -u -m recipe.searchqa.prepare_data

# DocVQA / LiveMath / OfficeQA / SpreadsheetBench 数据路径：
# - data/livemathematicianbench/items.json
# - data/docvqa/items.json + data/docvqa/images/
# - data/searchqa/items.json
# - data/officeqa/ (含 treasury docs)
# - .external/SpreadsheetBench/data/spreadsheetbench_verified_400{,_gt}/
#   （跑 SpreadsheetBench 需安装 libreoffice 及启动执行容器 layerevo-spreadsheetbench-api）
```

### 全量 5 Benchmark × Top-3 × 3 Epoch L3 GRPO 一键开跑
```bash
nohup .venv/bin/python -u scripts/bowen_8gpu/run_4bmk_top3_l3_3ep.py \
    --output runs/bowen_4bmk_top3_l3_3ep \
    --epochs 3 \
    --gpus 8 \
    > runs/bowen_4bmk_top3_l3_3ep.log 2>&1 &
```

### 按需分批跑（例如单独跑 SpreadsheetBench 或先跑 LiveMath + DocVQA）
```bash
# 单独跑 SpreadsheetBench Top-3：
.venv/bin/python -u scripts/bowen_8gpu/run_4bmk_top3_l3_3ep.py \
    --benchmarks spreadsheetbench \
    --ranks 1 2 3 --epochs 3 --gpus 8

# 只跑 LiveMath 和 DocVQA 的 Top-3：
.venv/bin/python -u scripts/bowen_8gpu/run_4bmk_top3_l3_3ep.py \
    --benchmarks livemathematicianbench docvqa \
    --ranks 1 2 3 --epochs 3 --gpus 8

# 若用 40GB A100，加 --offload 开启 FSDP 参数/激活卸载：
.venv/bin/python -u scripts/bowen_8gpu/run_4bmk_top3_l3_3ep.py \
    --epochs 3 --gpus 8 --offload
```

---

## 3. 查看进度与回传结果
- **实时总榜**：`cat runs/bowen_4bmk_top3_l3_3ep/l3_leaderboard.json`
- **支持全自动断点续跑**：每完成一个 epoch 即写 `epoch0{e}/result.json` 与 LoRA 权重；中断后重跑同一条命令会自动跳过已完成 arm 与 epoch。
- **单 arm 故障隔离**：任意一组失败会记录到 `l3_leaderboard.json["errors"]` 并自动继续跑下一组。
