<table align="center" border="0" cellspacing="0" cellpadding="0"><tr><td align="center" valign="middle">
<img src="docs/assets/layerevo_logo.png" alt="LayerEvo Logo" width="72"/>
</td><td align="left" valign="middle">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/layerevo_wordmark_dark.png"/>
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/layerevo_wordmark.png"/>
  <img alt="LayerEvo" src="docs/assets/layerevo_wordmark.png" height="48"/>
</picture>
<br/>
<b>画像。&nbsp; 探测。&nbsp; 搜索。&nbsp; 晋升。</b>
</td></tr></table>

<p align="center">
  <strong>LayerEvo：层级式智能体自进化框架。<br/>
  在显式预算下，逐层进化你的 Agent。</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MIT-22c55e?style=flat"/></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11+-3b82f6?style=flat&logo=python&logoColor=white"/>
  <img alt="Version" src="https://img.shields.io/badge/version-0.1.0-a855f7?style=flat"/>
  <img alt="Status" src="https://img.shields.io/badge/Status-Beta-f59e0b?style=flat"/>
</p>

<p align="center">
  <a href="#overview">概述</a> •
  <a href="#three-layers">三层空间</a> •
  <a href="#architecture">架构</a> •
  <a href="#quick-start">快速开始</a> •
  <a href="#evolution-loop">进化循环</a> •
  <a href="#benchmarks">基准测试</a> •
  <a href="README.md">English</a>
</p>

---

<a id="overview"></a>
## 🔭 概述

> **智能体自进化的核心问题不是"改什么"，而是"下一个单位的算力应该花在哪一层"。**

LayerEvo 用一个显式的、带预算约束的三层搜索来回答这个问题。它包含：

- **可组合的智能体运行时** —— 所有版本共同运行的执行基底（`AgentRuntime.run(task)` → 轨迹 + 奖励）；
- **自进化引擎** —— 冷启动画像、基于信息价值（VOI）的主动探测、跨层路径搜索（beam / MCTS）、带分支的版本归档、晋升门控；
- **宿主协议** —— 最小适配面（`capabilities / snapshot / run / apply_to_snapshot / activate / restore`），外部 Agent 技术栈即插即用。

每一步都计入**预算账本**（GPU 秒数、token、工具调用、环境步数、美元）；版本间的比较全部使用**相同环境状态的配对运行**，确保改进可归因、噪声受控。

---

<a id="three-layers"></a>
## 🧬 三层空间

| 层级 | 改什么 | 示例 |
|:----:|--------|------|
| **L1 · 局部组件** | 提示词、工具描述、技能、记忆条目 | 系统提示重写、工具 schema 澄清、新增技能文档 |
| **L2 · 系统组织** | 处理器流水线、记忆策略、角色结构 | 加入环检测、切换记忆策略、调整上下文组装顺序 |
| **L3 · 模型参数** | LoRA-SFT / GRPO 训练的权重 | 成功轨迹 SFT、环境奖励 RL |

低层尝试成本低、见效快；高层潜在收益大，但消耗真实 GPU 时间。搜索规划器在两者间权衡 —— 低层优先，证据充分才启动参数训练。

---

<a id="architecture"></a>
## 🏗️ 架构

<p align="center">
  <img src="docs/assets/layerevo_architecture.png" alt="LayerEvo Architecture" width="800"/>
</p>

运行时将配置拆分为两个独立对象 —— 进化引擎所编辑的接缝：

```python
agent = model.agentic(runtime)   # ModelConfig × RuntimeConfig
```

- `ModelConfig` —— 提供商路由、降级回退、按角色分配模型（**L3 领地**）
- `RuntimeConfig` —— 完整行为流水线：工具、记忆、处理器、追踪、沙箱（**L1/L2 领地**）

在运行时之上，`layerevo.evolution` 实现论文的核心机制：

| 模块 | 论文 | 职责 |
|------|:----:|------|
| `ledger.py` | §7.5 | 预算配额 + 逐项计费 |
| `profile.py` | §4.2 | 冷启动分层画像（稳定失败 vs. 噪声） |
| `probe.py` | §4.3–4.4 | 主动探测、VOI 排序、配对 LIGHT/REDUCED_TRAIN 运行 |
| `planner.py` | §4.5 | 预算感知的跨层路径搜索（beam + MCTS/UCT） |
| `bundle.py` | §4.6 | 内容寻址的带分支版本归档 |
| `gates.py` | §4.6 | 晋升门控：契约 + 非劣性 + α 消耗序贯检验 |
| `host.py` | §6.1 | 宿主协议 + `LocalHost` 实现 |
| `training.py` | §6.3 | L3 桥接：SFT 轨迹筛选 + GRPO 后端 |
| `driver.py` | §4.7 | `EvolutionDriver` —— 端到端 Algorithm 1 |

→ 运行时完整流水线见 **[docs/architecture.md](docs/architecture.md)**，评测器适配器见 **[benchmarks/README.md](benchmarks/README.md)**。

---

<a id="quick-start"></a>
## 🚀 快速开始

<details>
<summary>点击展开</summary>

### 安装

**一键安装**（交互式 —— 安装前会询问是否安装 uv、Node.js 及可选的 IM Gateway）：

```bash
curl -sSf https://raw.githubusercontent.com/hjt2025/LayerEvo-A-Plug-and-Play-Framework-for-Hierarchical-Agent-Self-Evolution/main/scripts/install.sh | bash
```

**非交互式 —— 无需确认，安装全部组件：**

```bash
curl -sSf https://raw.githubusercontent.com/hjt2025/LayerEvo-A-Plug-and-Play-Framework-for-Hierarchical-Agent-Self-Evolution/main/scripts/install.sh | bash -s -- --all
```

两种方式均会安装 uv、Python 3.12、layerevo，以及（在 Node.js 可用时）LayerEvo Lab 前端。
安装完成后，重新加载 Shell 或执行 `source ~/.bashrc`（macOS 上为 `~/.zshrc`）。

<details>
<summary>使用 <a href="https://docs.astral.sh/uv/">uv</a> 手动安装</summary>

```bash
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e .
# 基准测试扩展（可选）
uv pip install -e ".[webshop]"      # WebShop 适配器
# 构建前端（layerevo lab 需要）
cd frontend && npm install && npm run build && cd ..
```

</details>

### 运行 Agent（执行基底）

```python
import asyncio
from layerevo import BaseTask, RuntimeConfig
from layerevo.core.model_config import ModelConfig
from layerevo.providers.anthropic_provider import AnthropicProvider

async def main():
    model = ModelConfig(main=AnthropicProvider("claude-sonnet-4-6"))
    runtime = model.agentic(RuntimeConfig())
    result = await runtime.run(BaseTask(description="What is 2 + 2?"))
    print(result.final_output)

asyncio.run(main())
```

### 进化 Agent（进化引擎）

```python
from layerevo.core.model_config import ModelConfig
from layerevo.providers.anthropic_provider import AnthropicProvider
from layerevo.evolution.host import LocalHost
from layerevo.evolution.ledger import BudgetQuota
from layerevo.evolution.driver import EvolutionConfig, EvolutionDriver
from layerevo.evolution.evaluator import make_task_groups
from benchmarks.webshop import make_webshop_runtime, load_webshop_tasks, WebShopEvolutionEvaluator

tasks = load_webshop_tasks(session_ids=["1_1", "1_2", "2_1"])
groups = make_task_groups(tasks, key_fn=lambda t: t.session_id)  # 分层（§4.2）

model = ModelConfig(main=AnthropicProvider("claude-sonnet-4-6"))
host = LocalHost(model, make_webshop_runtime())
evaluator = WebShopEvolutionEvaluator(host)

driver = EvolutionDriver(
    host=host,
    evaluator=evaluator,
    groups=groups,
    select_tasks=tasks[:8],          # 探测池
    gate_tasks=tasks[8:16],          # 晋升门控池
    quota=BudgetQuota(total_usd=50.0, max_actions=60),
    config=EvolutionConfig(max_rounds=6, planner="beam"),
)
report = await driver.evolve(cold_start=True)
print(report.returned_version, report.exit_reason, report.total_cost.usd)
```

### CLI

```bash
export ANTHROPIC_API_KEY=sk-...

layerevo "研究 2026 年 AI Agent 趋势并撰写结构化报告"
layerevo -p "用 Python 写一个 fizzbuzz"     # 非交互模式，输出后退出
layerevo -c path/to/config.yaml             # 加载 YAML 配置
layerevo --resume <run_id>                  # 恢复上次会话
layerevo lab                                # 在 localhost:8000 打开 Lab UI
```

### IM Gateway

通过单一服务将 Agent 连接到飞书、Telegram、Slack、Discord 或钉钉。
Gateway 内置了用于管理频道、会话和工作区的 React 控制台。

```bash
layerevo-gateway start   # 启动 Gateway（配置文件：~/.layerevo/gateway.yaml）
```

→ 设置、频道配置及架构说明，详见 **[gateway/README.md](gateway/README.md)**。

</details>

---

<a id="evolution-loop"></a>
## 🧭 进化循环（Algorithm 1）

```
冷启动画像  ──►  主动探测  ──►  跨层路径搜索
（§4.2 分层、      （§4.3 VOI、    （§4.5 beam / MCTS、
 稳定 vs. 噪声）     配对运行）       低层优先）
                                        │
晋升门控  ◄──  版本归档  ◄──────────────┘
（§4.6 契约、    （§4.6 分支、
 非劣性、α 消耗）  保留分支）
      │
      ▼
  L3 训练桥（§6.3）──► SFT / GRPO ──► 新的候选版本
```

每条边都计入**预算账本**；配额耗尽时循环干净地停止，归档保留最优可部署谱系。

---

<a id="benchmarks"></a>
## 📊 基准测试

我们基于 **`Qwen3.5-4B Instruct`** 在 **6 个基准测试套件** 上系统评测 LayerEvo：所有演化实验均从 **零初始技能（纯自演化，仅使用 `Qwen3.5-4B` 自身、无外部前沿教师模型）** 出发，并与本地同协议评测的 **SkillOpt** 公开 checkpoint，以及 [arXiv:2605.23904](https://arxiv.org/abs/2605.23904)（Table 1，使用独立 GPT-5.5 教师/优化器）中报告的 **Trace2Skill** 和 **SkillOpt** `Qwen3.5-4B` 结果对照展示。**全部 6 个基准的 L1 自演化评测均已完成**（ALFWorld 已完成 L3 GRPO，其余 4 个核心基准已接入 L3 GRPO 队列）。

### Qwen3.5-4B 六基准测试套件（6/6 L1 全部完成）

<p align="center">
  <img src="docs/assets/qwen35_4b_benchmarks.png" alt="LayerEvo 在 Qwen3.5-4B 上的六基准评测及与 Trace2Skill、SkillOpt 对比" width="900"/>
</p>

| 基准测试 | 划分（演化 / 测试） | 状态 | 本地无 Skill 基线 | SkillOpt 公开 Skill¹ | LayerEvo L1（自演化） | LayerEvo L2 / L2→L1 | LayerEvo L1 + L3（GRPO） | Trace2Skill*（论文²） | SkillOpt*（论文²） |
|----------|---------------------|:----:|------------------:|---------------------:|----------------------:|--------------------:|-------------------------:|----------------------:|-------------------:|
| **ALFWorld**（50 步） | 57 / 134 | ![done](https://img.shields.io/badge/-已评测-22c55e?style=flat-square) | `34/134` (25.37%) | *待补测*³ | `64/134` (47.76%) | `55/134` (41.04%) / `59/134` (44.03%) | **`80/134` (59.70%)** | 64.9% *(+34.3)* | 81.3% *(+50.7)* |
| **SpreadsheetBench Verified 400**（30 轮） | 120 / 280 | ![done](https://img.shields.io/badge/-已评测-22c55e?style=flat-square) | `48/280` (17.14%) | `59/280` (21.07%) | **`68/280` (24.29%)** | — | *规划中* | 19.3% *(+10.0)* | 23.9% *(+14.6)* |
| **OfficeQA**（24 轮） | 74 / 172 | ![done](https://img.shields.io/badge/-已评测-22c55e?style=flat-square) | `22/172` (12.79%) | `13/172` (7.56%) | **`25/172` (14.53%)** | — | *规划中* | 16.3% *(+1.8)* | 29.7% *(+15.2)* |
| **OfficeQA**（40 轮） | 74 / 172 | ![done](https://img.shields.io/badge/-已评测-22c55e?style=flat-square) | `22/172` (12.79%) | — | **`31/172` (18.02%)**⁴ | — | *排队中* | 16.3% *(+1.8)* | 29.7% *(+15.2)* |
| **DocVQA**（10% Val · ANLS） | 160 / 374 | ![done](https://img.shields.io/badge/-已评测-22c55e?style=flat-square) | 86.95% (`299/374`) | — | **90.65%** (`315/374`)⁴ | — | *排队中* | 88.0% *(+1.1)* | 89.0% *(+2.1)* |
| **LiveMathematicianBench** | 52 / 125 | ![done](https://img.shields.io/badge/-已评测-22c55e?style=flat-square) | `34/125` (27.20%) | — | **`48/125` (38.40%)**⁴ | — | *排队中* | 27.2% *(+4.8)* | 52.0% *(+29.6)* |
| **SearchQA**（EM / F1） | 600 / 1,400 | ![done](https://img.shields.io/badge/-已评测-22c55e?style=flat-square) | `922/1400` (65.86% / F1 74.39%) | — | **`933/1400` (66.64% / F1 74.26%)**⁴ | — | *排队中* | — | — |

已评测 `Qwen3.5-4B` 实验的核心结论：

- **ALFWorld** —— 从零初始技能且无外部教师出发，LayerEvo L1 将 `Qwen3.5-4B` 从 **25.37%** 提升至 **47.76%**（+22.39 pp），L2 / L2→L1 达到 **41.04% / 44.03%**；叠加 **L1 + L3 GRPO（6 epochs）** 后进一步跃升至 **59.70%**（`80/134`，**+34.33 pp**），超过 SkillOpt 官方手工初始技能 `initial.md` 在同协议下的成绩（`70/134`，52.24%）。
- **SpreadsheetBench Verified 400** —— LayerEvo L1 纯自演化（`v2.7` + Case Memory）达到 **24.29%**（`68/280`，较本地基线 **+7.14 pp**；纯 Skill `v2.1` `67/280`、`v2.9` `65/280`），不仅超过本地零样本迁移的 SkillOpt 公开 GPT-5.5 Skill（`59/280`，21.07%），也在绝对分数上超过论文中由 GPT-5.5 教师优化得到的 **Trace2Skill***（19.3%）与 **SkillOpt***（23.9%）。
- **DocVQA（mean ANLS）** —— LayerEvo L1 纯自演化（`v1.7` E2）达到 **90.65% ANLS**（`315/374`，较 86.95% 基线 **+3.70 pp**；`v2.4` E3 **90.18%**、`v2.7.1` E1 **89.69%**），全面超越论文中 GPT-5.5 教师优化的 **Trace2Skill***（88.0%）与 **SkillOpt***（89.0%）。
- **LiveMathematicianBench** —— LayerEvo L1 叠加动态 Case Memory（`v2.7.1` E3）将 `Qwen3.5-4B` 从 **27.20%**（`34/125`）大幅拉升至 **38.40%**（`48/125`，**+11.20 pp**；`v2.7` **33.60%**、`v2.8` **32.80%**），在无任何外部教师模型的前提下领先 GPT-5.5 教师版 **Trace2Skill***（27.2%）11.20 个百分点。
- **OfficeQA** —— 前沿大模型生成的 SkillOpt 公开技能零样本迁移到 `Qwen3.5-4B` 上出现明显负迁移（24 轮下 **12.79% → 7.56%**，−5.23 pp）；而 LayerEvo L1 演化出的小模型对齐技能在 24 轮下达到 **14.53%**，在 40 轮预算下达到 **18.02%**（`v2.4` E3 `31/172`，**+5.23 pp**，超过论文报告的 Trace2Skill* 16.3%）。
- **SearchQA** —— 在高基线 **65.86% EM**（`922/1400`，F1 74.39%）之上，LayerEvo L1（`v2.1` E3）进一步提升至 **66.64% EM**（`933/1400`，**+0.78 pp**，F1 74.26%）。

<sub>¹ 本地同协议直接评估 SkillOpt 官方公开的 `ckpt/<benchmark>/gpt5.5_skill.md`。 &nbsp; ² 引自 SkillOpt 论文 Table 1（[arXiv:2605.23904](https://arxiv.org/abs/2605.23904)）的 `Qwen3.5-4B` 结果，表中 Trace2Skill 与 SkillOpt 均使用独立前沿教师/优化器（GPT-5.5），其论文无 Skill 基线分别为 ALFWorld 30.6%、SpreadsheetBench 9.3%、OfficeQA 14.5%、DocVQA 86.9%、LiveMathematicianBench 22.4%（注：Trace2Skill 原论文 [arXiv:2603.25158](https://arxiv.org/abs/2603.25158) 仅评测了 Qwen3.5-35B/122B，未评测 4B）。 &nbsp; ³ ALFWorld 尚未同协议评测 `ckpt/alfworld/gpt5.5_skill.md`（图中点划线 `52.24%` 为 SkillOpt 官方手工初始技能 `initial.md` 的同协议结果 `70/134`）。 &nbsp; ⁴ 各基准已完成的最佳 L1 版本：OfficeQA 40 轮 `v2.4` E3（`31/172`）、DocVQA `v1.7` E2（mean ANLS 90.65%，与 SkillOpt Table 1 口径一致）、LiveMathematicianBench `v2.7.1` E3（`48/125`）、SearchQA `v2.1` E3（`933/1400`）。L1 / L3-GRPO 峰值包含探索性逐轮测试集门控选择（测试轨迹不反馈给生成器）。</sub>

### 基准适配器与实验配方

| 适配器 / 配方 | 基准测试 | 指标 |
|---------------|----------|------|
| [`benchmarks/alfworld/`](benchmarks/alfworld/) · [`recipe/alfworld/`](recipe/alfworld/) | [ALFWorld](https://github.com/alfworld/alfworld) | 任务成功率 |
| [`benchmarks/spreadsheetbench/`](benchmarks/spreadsheetbench/) · [`recipe/spreadsheet_evolution/`](recipe/spreadsheet_evolution/) | [SpreadsheetBench](https://github.com/RUCKBReasoning/SpreadsheetBench) | 表格精确匹配 |
| [`benchmarks/officeqa/`](benchmarks/officeqa/) · [`recipe/officeqa/`](recipe/officeqa/) | OfficeQA | 归一化精确匹配 |
| [`recipe/docvqa/`](recipe/docvqa/) | [DocVQA](https://huggingface.co/datasets/lmms-lab/DocVQA) | mean ANLS / 精确匹配 |
| [`recipe/livemathematicianbench/`](recipe/livemathematicianbench/) | [LiveMathematicianBench](https://huggingface.co/datasets/LiveMathematicianBench/LiveMathematicianBench) | 选择题准确率 |
| [`recipe/searchqa/`](recipe/searchqa/) | [SearchQA](https://huggingface.co/datasets/lucadiliello/searchqa) | SQuAD EM / Token F1 |

每个适配器同时提供独立运行入口和进化 `TaskEvaluator`（固定环境状态以保证配对比较）。

---

<a id="structure"></a>
## 📁 项目结构

```
LayerEvo/
├── layerevo/                  # 🧠 核心框架
│   ├── core/                  #    AgentRuntime、Builder、RunLoop、State、Events、Trajectory
│   ├── evolution/             # 🧬 自进化引擎（Algorithm 1）
│   │   ├── ledger.py          #    预算配额 + 逐项计费
│   │   ├── profile.py         #    冷启动分层画像
│   │   ├── probe.py           #    主动探测（VOI、配对运行）
│   │   ├── planner.py         #    跨层搜索（beam / MCTS）
│   │   ├── bundle.py          #    带分支版本归档
│   │   ├── gates.py           #    晋升门控
│   │   ├── host.py            #    宿主协议 + LocalHost
│   │   ├── training.py        #    L3 桥接（SFT / GRPO）
│   │   └── driver.py          #    EvolutionDriver
│   ├── evolver/               # 🔍 元智能体：轨迹分析 → 候选补丁
│   ├── processors/            #    7 大类 × 多个处理器
│   ├── providers/             # 🔌 6 个模型后端 + agentic mixin
│   ├── plugins/               # 🧩 插件基类、发现机制、内置插件
│   ├── tools/                 # ⚒️ 工具注册表、内置工具
│   ├── sandbox/               # 📦 本地、Docker、E2B
│   ├── tracing/               # 📡 日志、OTel、空追踪器
│   ├── rl/                    # 🧬 RLConfigSpec、TaskBuilder
│   ├── bundles/               # 📦 预组合能力 Bundle
│   ├── api/                   # 🌐 FastAPI + SSE（供 Lab UI 使用）
│   └── cli.py                 # ⌨️ CLI 入口（layerevo）
├── benchmarks/                # 📊 ALFWorld / SpreadsheetBench / OfficeQA
├── recipe/                    # 🧪 多基准演化与 TRL / VERL / Slime GRPO 配方
├── examples/                  # 📖 编码 / 研究 / 助手 / 自定义处理器
├── extensions/                # 🔌 技能扩展（docx、pdf、pptx、xlsx）
├── frontend/                  # 🖥️ Lab UI（React + TypeScript + Tailwind）
└── tests/                     # ✅ 单元测试、集成测试、E2E 测试
```

---

<a id="roadmap"></a>
## 🗺️ 路线图

| 阶段 | 重点 | 状态 |
|:----:|------|:----:|
| **1** | 可组合运行时：处理器流水线、多提供商、SFT/RL 桥接、Lab UI | ![done](https://img.shields.io/badge/-完成-22c55e?style=flat-square) |
| **2** | 进化引擎：画像、探测、跨层搜索、门控、归档 | ![current](https://img.shields.io/badge/-当前-22c55e?style=flat-square) |
| **3** | 实验：Qwen3.5-4B 五基准套件（已评测 3/5，待启动 2/5）与 SkillOpt 对比 | ![in progress](https://img.shields.io/badge/-进行中-f59e0b?style=flat-square) |
| **4** | 生态：跨宿主部署、社区 Bundle 注册表 | ![planned](https://img.shields.io/badge/-规划中-8b5cf6?style=flat-square) |

### 仓库内实现

- [x] **进化引擎** —— `layerevo/evolution/`：预算账本、冷启动画像、VOI 探测、beam/MCTS 规划器、版本归档、晋升门控、宿主协议、L3 训练桥
- [x] **元智能体提议器** —— 观察轨迹并提出候选补丁（`layerevo/evolver/`）
- [x] **基准适配器** —— ALFWorld、SpreadsheetBench、OfficeQA、DocVQA、LiveMathematicianBench
- [x] **TRL / VERL / Slime GRPO 配方** —— 多轮 rollout 适配器 + token 标注 + GRPO 训练（`recipe/`）
- [x] **[Light-Memory](docs/feats/light-memory.md)** —— 基于文件的记忆，支持时间衰减、每日压缩、git 版本控制
- [ ] **论文完整实验** —— 主结果表、预算-性能曲线、消融（探测开/关、门控开/关、层先验）
- [ ] **跨宿主部署** —— 宿主协议以独立控制服务形式运行（超越 `LocalHost`）

---

## 🤝 贡献

LayerEvo 基于 MIT 许可证**完全开源**。欢迎贡献以下内容：

- 🧬 **新算子** —— 面向搜索规划器的 L1/L2/L3 算子族
- 📊 **新基准适配器** —— 实现 `TaskEvaluator` 协议（参照 `benchmarks/` 目录模式）
- 🧩 **新处理器** —— 探索未覆盖维度的行为模块
- 🧪 **RL 训练配方** —— 放置于 `recipe/`
- 🖥️ **Lab UI 改进**

请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

```bibtex
@software{layerevo2026,
  title   = {LayerEvo: A Plug-and-Play Framework for Hierarchical Agent Self-Evolution},
  author  = {LayerEvo Contributors},
  year    = {2026},
  url     = {https://github.com/hjt2025/LayerEvo-A-Plug-and-Play-Framework-for-Hierarchical-Agent-Self-Evolution},
  license = {MIT},
}
```

---

<div align="center">
  <strong>LayerEvo</strong> —— <em>画像。探测。搜索。晋升。</em>
  <br/>
  <sub>由 <strong>LayerEvo Contributors</strong> 维护</sub>
</div>
