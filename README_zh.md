<table align="center" border="0" cellspacing="0" cellpadding="0"><tr><td align="center" valign="middle">
<img src="docs/assets/layerevo_logo.png" alt="LayerEvo Logo" width="72"/>
</td><td align="left" valign="middle">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/layerevo_wordmark_dark.png"/>
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/layerevo_wordmark.png"/>
  <img alt="LayerEvo" src="docs/assets/layerevo_wordmark.png" height="48"/>
</picture>
<br/>
<b>面向大语言模型智能体的三层分层自演化框架</b>
</td></tr></table>

<p align="center">
  <strong>LayerEvo：在统一、无泄漏的评测协议下，协同演化语义技能（L1）、情景案例记忆（L2）与参数化强化学习（L3）。</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MIT-22c55e?style=flat"/></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11+-3b82f6?style=flat&logo=python&logoColor=white"/>
  <a href="README.md"><img alt="English" src="https://img.shields.io/badge/English-README.md-3b82f6?style=flat"/></a>
</p>

---

## 简介

LayerEvo 将智能体自演化划分为互补的三层结构，并提供完全隔离、严格同协议的外部技能演化基线（`WikiSkill`、`SkillOpt`、`Trace2Skill`）：

| 层级 | 演化对象 | 核心机制 |
|:----:|----------|----------|
| **L1** | 静态语义技能 | 证据分离的单轨迹反思、轮次级全局能力大纲、并行分节技能物化、严格环境契约校验与防误删守卫（技能库上限 `8,000` 字符、单条技能 `<= 1,200` 字符、`<= 8` 步） |
| **L2** | 情景案例记忆 | 仅基于训练集构建的成功卡片与避坑卡片；加权双通道混合检索（`0.6 * cosine + 0.4 * bm25_norm`，Top-2 不同训练题，`max_failed=1`），支持三档验证门控（`off` / `top2` / `threshold=0.40`）以及静态/每轮动态注入 |
| **L3** | 参数化巩固 | 固定上下文多轮 GRPO 强化学习（LoRA `r=16, alpha=32`、`KL beta=0.02`、轨迹等权损失归一化、零方差组过滤），基于 VERL + FSDP2 + vLLM + FlashAttention 2 |

<p align="center">
  <img src="docs/assets/layerevo_architecture_zh.png" alt="LayerEvo 架构图" width="800"/>
</p>

---

## 代码目录

主方法（`layerevo/`）、外部基线（`baselines/`）与六大基准环境（`benchmarks/`）完全解耦隔离：

```text
LayerEvo/
├── layerevo/                 # 主方法：三层五阶段自演化框架
│   ├── protocol.py           # 统一 48K 解码与固定数据划分
│   ├── pipeline.py           # 五阶段主流程控制器 + 知识内化评估 + 消融入口
│   ├── backend.py            # 统一执行后端（L1/L2 封存、评估、VERL GRPO 调度）
│   ├── rollout.py            # 主方法与基线共用的多副本 vLLM 采样评测执行器
│   ├── cli.py                # 主方法命令行入口 (`python -m layerevo.cli`)
│   ├── l1/                   # L1：隔离反思、环境契约守卫、并行分节技能演化
│   ├── l2/                   # L2：加权双通道案例记忆与静态/动态检索
│   ├── l3/                   # L3：轻量 VERL GRPO 适配层、AgentLoop、损失钩子与补丁
│   └── serving/              # 单机多卡 vLLM 代理池与嵌入服务
├── baselines/                # 与主方法完全隔离的同协议外部技能基线
│   ├── wikiskill.py          # WikiSkill（持久化维基卡片 + 门控技能提议）
│   ├── skillopt.py           # SkillOpt（有界块编辑 + 拒绝缓存 + 周期压缩）
│   ├── trace2skill.py        # Trace2Skill（单轨迹规则抽取 + 四叉树合并）
│   ├── common.py             # 共享冻结模型客户端与确定性预算审计
│   └── runner.py             # 基线命令行入口 (`python -m baselines.runner`)
├── benchmarks/               # 六大基准适配器、评测器与数据准备脚本
├── configs/
│   ├── protocol.json         # 统一实验协议
│   └── splits/               # 六基准互斥 train / val / test 划分
├── scripts/
│   ├── setup_verl.sh         # VERL 后训练模块按需外部 git 拉取与自动打补丁脚本
│   ├── run_layerevo.sh       # 单机多卡主方法一键启动脚本
│   ├── run_verl_rl.sh        # 单机多卡 L3 VERL GRPO 启动脚本
│   └── run_baselines.sh      # 单机多卡外部基线启动脚本
└── tests/unit/               # 单元测试（覆盖协议、L1/L2/L3、主流程与基线）
```

---

## 安装与环境准备

### 1. 基础安装

```bash
pip install -e ".[dev,serving]"
```

### 2. 按需下载 VERL 后训练模块（用于 L3 GRPO 强化学习）

本仓库**不包含**上游 `verl` 全量代码。需要运行 L3 强化学习时，使用独立脚本从上游 git 仓库拉取并自动应用补丁：

```bash
# 拉取上游 verl (v0.9.1) 至 .external/verl 并应用兼容性补丁
bash scripts/setup_verl.sh

# 如需同时安装 Python 依赖到当前环境或 $VERL_ENV
bash scripts/setup_verl.sh --install
```

可通过环境变量覆盖 `VERL_REPO`、`VERL_REF`、`VERL_SOURCE` 或 `VERL_ENV`。

### 准备 LiveMathematicianBench

```bash
python -m benchmarks.livemathematicianbench.prepare_data
```

主方法与三个基线共用[同一份清洗划分](configs/splits/livemathematicianbench.json)。脚本从[固定的公开数据快照](https://huggingface.co/datasets/LiveMathematicianBench/LiveMathematicianBench/tree/b72450f6ce96c26158d64d945a5d31ef7727be41/data)下载题目，剔除含有固定答案提示选项的题目。我们依据[公开的清洗方法](https://github.com/microsoft/SkillOpt/issues/192)重建划分，打乱题目时固定使用种子 42。脚本逐项校验题目 ID 和顺序后，将结果写入 `LAYEREVO_DATA_ROOT` 下的 `data/livemathematicianbench/items.json`，默认根目录为仓库目录。

共 92 题，训练 18 题、验证 9 题（72 次采样）、测试 65 题（520 次采样）。训练批量和 PPO 小批量均为 3。请用新的输出目录从头运行，避免复用其他划分的技能、案例库或模型适配器。

---

## 统一实验协议

主方法与三大基线共用 `layerevo/protocol.py` 与 `configs/protocol.json`：

- **单模型无教师**：单一 BF16 模型同时承担执行器、反思/优化器与 RL 策略（仅用 `Qwen3-Embedding-0.6B` 做 L2 检索向量编码）。
- **上下文与解码**：`49,152`（48K）上下文；干净随机解码（`temperature=1.0`、`top_p=1.0`、`presence_penalty=0.0`、不传 `top_k`、`enable_thinking=False`）；空初始技能（`S_0 = ""`）。
- **防泄漏选型与评测**：全部选型仅基于未四舍五入的完整验证集 **Avg@8**（`test_used_for_selection=False`），最终测试仅报告完整测试集 **Avg@8**（禁用单次采样测试捷径）。

---

## 快速开始

### 运行主方法（LayerEvo）

```bash
# 1. 仅生成并锁定协议配置（不占用 GPU）
python -m layerevo.cli --benchmark alfworld --output runs/layerevo/alfworld --prepare-only

# 2. 单机多卡运行完整 5 阶段主流程
bash scripts/run_layerevo.sh alfworld

# 3. 单独运行各类消融实验
bash scripts/run_layerevo.sh alfworld --skip-l1-l3-ablation
python -m layerevo.cli --benchmark alfworld --output runs/layerevo/alfworld --l1-l3-only
python -m layerevo.cli --benchmark alfworld --output runs/layerevo/alfworld --l2-l3-only
python -m layerevo.cli --benchmark alfworld --output runs/layerevo/alfworld --posthoc-l3-only
python -m layerevo.cli --benchmark alfworld --output runs/layerevo/alfworld --pure-rl-only

# 4. 聚合跨基准结果
python -m layerevo.cli --run-root runs/layerevo --aggregate-only
```

### 运行隔离的外部基线

```bash
bash scripts/run_baselines.sh \
  --benchmarks alfworld,officeqa \
  --methods wikiskill,skillopt,trace2skill \
  --output runs/baselines
```

### 运行单元测试

```bash
pytest -q
```

---

## 许可证

采用 MIT 许可证，详见 [LICENSE](LICENSE)。`benchmarks/*/vendor/` 与 `benchmarks/alfworld/upstream/` 中的上游评测组件均保留其原始许可证与声明。
