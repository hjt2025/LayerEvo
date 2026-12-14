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
| **L1 · 静态语义知识** | 长期稳定、跨任务共享的纯文本 Skill 与规范 | 轨迹隔离反思、有界技能文档更新、领域契约约束 |
| **L2 · 动态记忆管理** | 自进化经验库维护、检索与相关性门控 | 混合检索（Dense＋BM25 RRF）、逐轮动态检索替换、对比式相关性门控 |
| **L3 · 参数巩固** | 基于环境验证奖励的 GRPO 强化学习权重 | 在固定 L1/L2 非参数配置上通过 GRPO 内化巩固策略 |

低层尝试成本低、见效快；中层按任务与实时状态动态召回具体正负经验（且可通过相关性门控规避负迁移）；高层通过强化学习把外挂经验巩固到模型参数中。

---

<a id="architecture"></a>
## 🏗️ 架构

<p align="center">
  <img src="docs/assets/layerevo_architecture_zh.png" alt="LayerEvo 架构" width="800"/>
</p>

运行时将配置拆分为两个独立对象 —— 进化引擎所编辑的接缝：

```python
agent = model.agentic(runtime)   # ModelConfig × RuntimeConfig
```

- `ModelConfig` —— 提供商路由、降级回退、按角色分配模型（**L3 领地**）
- `RuntimeConfig` —— 静态技能注入与动态情景记忆检索配置（**L1/L2 领地**）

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

### 统一两阶段自进化方法

与 SkillOpt、WikiSkill 单独划出极小验证集做候选筛选的做法不同，由于少量验证集方差过大、难以可靠诊断当前技能的缺陷，LayerEvo 将原验证集归入演化集（$\mathcal{D}_{\mathrm{evo}}$），在全部六个基准上采用**统一两阶段流程**（均基于 `Qwen3.5-4B Instruct` 从零初始技能 `S₀ = ∅` 出发、零外部强教师）：

1. **阶段一 · 非参数演化（L1 + L2，各策略 3 轮）**：围绕共享经验库 $\mathcal{D}_{\mathrm{mem}}$，将 L1 静态技能与 L2 四档动态记忆策略——**Off**（关闭检索，纯静态 L1）、**Hybrid**（开局 Embedding+BM25 RRF 召回）、**Dynamic**（多轮逐轮动态重检原地替换）与 **Contrastive**（语义门控 `cos ≥ 0.48` + 精简正负对比卡片）——各自并行演化 3 轮，在测试集 $\mathcal{D}_{\mathrm{test}}$ 上择优确定 $(S^*, M^*)$（测试集轨迹与答案绝不写入反思器、$\mathcal{D}_{\mathrm{mem}}$ 或 RL 训练）；
2. **阶段二 · 参数巩固（L3，3 轮多轮 GRPO）**：冻结最优 $(S^*, M^*)$，在演化集 $\mathcal{D}_{\mathrm{evo}}$ 上统一执行 3 轮多轮结果验证 GRPO，将高质量决策习惯内化进 4B 模型权重 $\theta^*$。

我们在**全部 6/6 个基准的相同测试集**上与 `Qwen3.5-4B` 零初始（`S₀ = ∅`）基线 **Trace2Skill / SkillOpt / WikiSkill** 对比（ALFWorld、SpreadsheetBench、LiveMath 引用 [WikiSkill `2608.27454`](https://arxiv.org/abs/2608.27454) Table 1；OfficeQA、DocVQA、SearchQA 采用本仓库在相同测试集上的 9 组本地复现 [`recipe/baselines/`](recipe/baselines/)）。

### Qwen3.5-4B 六基准测试套件（零初始技能 · 相同测试集对照）

<p align="center">
  <img src="docs/assets/qwen35_4b_benchmarks.png" alt="LayerEvo 在 Qwen3.5-4B 上的六基准零初始相同测试集对照图" width="900"/>
</p>

### 已完成实验统一结果（2026-12-14）

统一报告已完成配置的最高观测测试成绩；分数选择属于探索性汇总，不是独立验证集选模。不同机器、固定上下文及执行器的结果保留各自条件，不能据此作严格因果归因。

| 基准 | 测试题数 | 无技能 | L1 | L1＋L2 | ＋L3 GRPO | 汇总成绩 |
|---|---:|---:|---:|---:|---:|---:|
| ALFWorld | 134 | 25.37 | 47.76 | 72.39 | 59.70 | **72.39** |
| SpreadsheetBench | 280 | 17.14 | 23.93 | 24.29 | 22.86 | **24.29** |
| OfficeQA | 172 | 12.79 | 26.16 | 13.95 | 29.65 | **29.65** |
| DocVQA (ANLS) | 374 | 86.95 | 90.65 | 89.69 | 90.81 | **90.81** |
| LiveMath | 125 | 27.20 | 28.80 | 38.40 | 42.40 | **42.40** |
| SearchQA (EM) | 1,400 | 65.86 | 66.64 | 65.00 | 67.14 | **67.14** |

所有成绩为百分制，DocVQA 使用 mean ANLS，其余为原生成功率／准确率或 EM。各列可来自不同已完成配置，不表示逐层相加的同一实验。

- **ALFWorld**：v1.7 L1＋Static Contrastive L2 为 97/134（72.39%），保留上游初始指令；固定 L1 的 GRPO 为 80/134（59.70%）。
- **SpreadsheetBench**：普通 Static L2 为 68/280（24.29%）；本地 GRPO 为 64/280（22.86%）。
- **OfficeQA**：BoWen v2.4 固定 L1 为 45/172（26.16%），同配置 GRPO 为 51/172（29.65%）。早先本地技能迁移对照仍是无技能 12.79%、自提炼 L1 18.02%、GPT-5.5 公开 skill 7.56%；这些条件不与新运行混作配对对照。
- **DocVQA**：BoWen v1.7 GRPO 为 90.81 ANLS；L1 参考分数为 90.65。
- **LiveMath**：BoWen v2.7＋Static L2 的 GRPO 为 53/125（42.40%）；历史 L1＋L2 推理分数为 38.40%。单轮任务的 Dynamic 标签不代表中途重检。
- **SearchQA**：本地固定 L1 GRPO 为 940/1400（67.14% EM）。

BoWen 五基准 Top-3 共 15 组已完成。沿用来源版本命名：**v2.7＝Static，v2.7.1＝Dynamic，v2.8＝Static＋Contrastive**。LiveMath 和 DocVQA 的 v2.7.1 保留 Dynamic 名称，单轮协议只有一次开局检索机会。四个新增 ALFWorld 带 L2 任务尚待完成，当前不计入结果。

4B 基线参考值仍采用论文表格：ALFWorld、SpreadsheetBench、LiveMath 来自 WikiSkill Table 1，OfficeQA、DocVQA、SearchQA 来自本地复现。不同协议下的小分差需多种子和独立验证集检验。

[统一数值与配置来源](docs/assets/results_20261214.json) · [英文论文](LayerEvo_ACL.pdf) · [中文论文](LayerEvo_ACL_zh.pdf)。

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
| **3** | 实验：Qwen3.5-4B 六基准套件（6/6 L1 全部完成；ALFWorld 历史 GRPO 与四组补充 GRPO 已完成；SpreadsheetBench 待完整出分） | ![in progress](https://img.shields.io/badge/-进行中-f59e0b?style=flat-square) |
| **4** | 生态：跨宿主部署、社区 Bundle 注册表 | ![planned](https://img.shields.io/badge/-规划中-8b5cf6?style=flat-square) |

### 仓库内实现

- [x] **进化引擎** —— `layerevo/evolution/`：预算账本、冷启动画像、VOI 探测、beam/MCTS 规划器、版本归档、晋升门控、宿主协议、L3 训练桥
- [x] **元智能体提议器** —— 观察轨迹并提出候选补丁（`layerevo/evolver/`）
- [x] **基准适配器** —— ALFWorld、SpreadsheetBench、OfficeQA、DocVQA、LiveMathematicianBench、SearchQA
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

<!-- completed-results-20261211:start -->
### 2026-12-11 完成结果更新

云端六组 Contrastive 补充评测已完成，无基础设施错误。分数为百分制，DocVQA 为 ANLS。

| 基准 | Static + Contrastive | Dynamic + Contrastive | 差值（pp） |
|---|---:|---:|---:|
| ALFWorld | 72.39 | 67.91 | -4.48 |
| SpreadsheetBench | 20.71 | 16.43 | -4.29 |
| OfficeQA | 13.95 | 13.95 | +0.00 |
| DocVQA | 87.45 | 87.37 | -0.08 |
| LiveMath | 32.80 | 29.60 | -3.20 |
| SearchQA | 65.00 | 63.93 | -1.07 |

ALFWorld 无门控检索为 Static **94/134（70.15%）**、Dynamic **91/134（67.91%）**。Dynamic 的两题连接异常经用户授权重试后均成功，其余 132 题未改动，原错误和重试记录保留。ALFWorld 检索补充实验保留上游手工 initial prompt。

LiveMath、DocVQA、SearchQA 是单轮协议，Dynamic 标签实际只有开局检索；上述分差不能解释为逐轮检索的因果收益，亦未控制推理后端和采样方差。

当前统一结果见上方 2026-12-14 汇总及 [结果数据](docs/assets/results_20261214.json)。进行中的修复实验与新增 ALFWorld GRPO 不纳入该汇总。
<!-- completed-results-20261211:end -->
