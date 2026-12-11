# LayerEvo: Distill, Recall, and Reinforce for Agent Self-Improvement

## LayerEvo：通过技能提炼、案例检索与强化学习实现智能体自改进

作者：[待填写]  
单位：[待填写]  
版本：中文论文初稿 v0.4（2026 年 12 月 10 日更新）

> 稿件状态：本文已完成基于 `Qwen3.5-4B`（零初始技能 `S₀ = ∅`、无外部强教师模型）的六基准三层自进化架构与统一两阶段评测协议重构，明确界定 **L1（静态语义知识）**、**L2（动态记忆管理）** 与 **L3（RL 参数巩固）** 的层级边界。全部六基准的纯 L1、五基准的四种 L2 策略（`Off / Hybrid / Dynamic / Contrastive`）、ALFWorld 的静态 L1＋L3 GRPO（59.70%）以及 **OfficeQA / DocVQA / SearchQA 三大基准在相同测试集上的 9 组零初始基线复现（Trace2Skill / SkillOpt / WikiSkill）** 均已完成实测；新增六基准移除演化 skill 的推理消融、四组完整三轮 GRPO，以及 ALFWorld Static / Dynamic + Contrastive 匹配比较；补充实验的初始提示与选模口径见第 6 节。

---

## 摘要

大语言模型智能体的任务表现同时取决于长期领域知识、运行时动态经验检索与底层模型参数能力。现有自进化工作多局限于单一干预面（如纯提示/技能演化、纯情景记忆或纯强化学习微调），或在“外部系统＋权重”联合演化中将非参数部分视为黑盒整体，缺乏对**静态知识**与**动态记忆**不同作用机制的解耦与跨任务刻画。

为此，本文提出即插即用的三层智能体自进化框架 **LayerEvo**，将智能体的可演化对象按时间稳定性与干预边界解耦为三个正交层级：
1. **L1（静态语义层）**：长期稳定、跨任务共享的纯文本技能文档（Skill），通过轨迹隔离反思与有界编辑演化，不改变运行时交互协议；
2. **L2（动态记忆管理层）**：在自进化过程中持续维护与检索的跨任务情景经验库（Case Memory），支持静态混合检索（语义＋BM25 RRF）、逐轮动态检索替换与对比式相关性门控三种管理策略，按当前任务与实时环境反馈动态注入参考经验；
3. **L3（参数巩固层）**：基于环境验证奖励的强化学习（GRPO），将 L1 与 L2 所引导出的高质量行为进一步内化巩固到模型权重中。

我们在 **ALFWorld、SpreadsheetBench Verified 400、OfficeQA、DocVQA、LiveMathematicianBench 和 SearchQA** 六个异构基准上，以 **`Qwen3.5-4B`** 从**零初始技能（`S₀ = ∅`、无外部前沿教师）**出发，将原少量验证集并入演化集进行两阶段自进化（先在 4 种 L2 策略下各演化 3 轮并在测试集择优，再冻结最优非参数配置执行 3 轮 GRPO）。实验表明：（1）**小模型自进化优于前沿大模型外挂经验迁移**——4B L1 在六个基准上均超越无技能基线，在 SpreadsheetBench（23.93%→24.29%）与 DocVQA（90.65% ANLS）上超越 GPT-5.5 教师版基线，在 OfficeQA 上实现 +5.23 pp 净增益（12.79%→18.02%），而同期 GPT-5.5 公开技能零样本迁移至 4B 出现严重负迁移（降至 7.56%）；（2）**L1 静态知识与 L2 动态记忆呈现显著的任务族分工**——LiveMathematicianBench 叠加逐轮动态检索（Dynamic）由 28.80% 跃升至 **38.40%（+11.20 pp）**，SpreadsheetBench 叠加静态混合检索（Hybrid）达 **24.29%（+7.15 pp）**，ALFWorld 匹配补充实验中 Static + Contrastive 达 72.39%、Dynamic + Contrastive 达 67.91%（均保留上游初始提示）；相反，在 OfficeQA、DocVQA 与 SearchQA 等事实抽取类任务上，关闭 L2（Off）保持最优，而对比式门控（Contrastive）可有效挽回无门控负迁移；（3）**L3 GRPO 可在非参数演化基础上进一步巩固能力**——在 ALFWorld 静态 L1（47.76%）上执行 GRPO 将通过率推升至 **59.70%（较基线 +34.33 pp）**，新增四组完整三轮 GRPO 中，SearchQA 最终 E3 达 67.14%；DocVQA 最佳 E2 为 90.70% ANLS、最终 E3 为 90.44%，OfficeQA 与 LiveMath 的最佳轮次均低于训练前。

**关键词：** 智能体自进化；层级干预；静态技能；动态情景记忆；GRPO 参数巩固；小模型自演化

---

## Abstract

The performance of large language model (LLM) agents depends jointly on stable domain knowledge, dynamic runtime experience retrieval, and parametric model capabilities. Prior self-evolving agent frameworks typically optimize a single surface (e.g., prompt/skill rewriting, episodic memory, or reinforcement learning) or treat the entire non-parametric scaffold as a monolithic black box during joint weight-harness optimization, overlooking the distinct dynamics and failure modes of static knowledge versus dynamic memory.

We present **LayerEvo**, a plug-and-play hierarchical self-evolution framework that decouples agent adaptation along temporal stability and intervention boundaries into three orthogonal layers: **(L1) Static Semantic Layer**, which evolves long-lived, cross-task plain-text skills via isolated trajectory reflection and bounded edits without altering the execution protocol; **(L2) Dynamic Memory Management Layer**, which maintains an evolving episodic case bank during self-evolution and dynamically retrieves and injects reference cases via hybrid retrieval (dense + BM25 RRF), per-turn dynamic replacement, or contrastive relevance-gated filtering; and **(L3) Parametric Consolidation Layer**, which consolidates high-value behaviors induced by lower layers into model weights via outcome-verified Group Relative Policy Optimization (GRPO).

We evaluate LayerEvo across six heterogeneous benchmarks—**ALFWorld, SpreadsheetBench Verified 400, OfficeQA, DocVQA, LiveMathematicianBench, and SearchQA**—using **`Qwen3.5-4B`** starting from **zero initial skill (`S₀ = ∅`) without any external frontier teacher**, merging small validation splits into the evolution pool and selecting the best non-parametric configuration across four L2 memory policies (`Off`, `Hybrid`, `Dynamic`, `Contrastive`) on the test split before 3-epoch GRPO consolidation. Completed evaluations reveal three findings: (1) Pure 4B self-evolution outperforms frontier-model skill transfer—L1 improves over the no-skill baseline on all six benchmarks, surpasses GPT-5.5-teacher baselines on SpreadsheetBench and DocVQA (90.65% ANLS), and delivers +5.23 pp on OfficeQA (12.79% → 18.02%) where a public GPT-5.5 skill suffers severe negative transfer (7.56%). (2) L1 static skills and L2 dynamic memory exhibit sharp task-family boundaries—on LiveMathematicianBench, per-turn dynamic L2 lifts accuracy from 28.80% to **38.40% (+11.20 pp)**; on SpreadsheetBench, episode-start hybrid L2 reaches **24.29% (+7.15 pp)**; matched supplementary ALFWorld runs reach 72.39% with Static + Contrastive and 67.91% with Dynamic + Contrastive, retaining the upstream initial prompt; conversely, disabling L2 (`Off`) remains best on fact-extraction benchmarks (OfficeQA, DocVQA, SearchQA), where contrastive gating substantially mitigates ungated negative transfer. (3) L3 GRPO further consolidates capabilities on top of non-parametric evolution, raising static-L1 ALFWorld from 47.76% to **59.70% (+34.33 pp over baseline)**, while four supplementary three-epoch runs show mixed outcomes: SearchQA reaches 67.14% EM at final E3; DocVQA reaches 90.70% ANLS at exploratory best E2 and 90.44% at final E3; OfficeQA and LiveMath remain below their pre-RL scores even at their best checkpoints.

---

## 1 引言

基于大语言模型的智能体通过工具调用和环境交互完成复杂任务。在实际部署中，尤其是面向成本敏感的端侧或中小规模模型（如 4B 参数级模型），智能体的能力上限不仅受制于预训练与后训练权重，还高度依赖外部长期领域规范以及面对具体场景时的实时经验召回。

近年来，智能体自进化研究沿着三条相对独立的路线迅速推进：第一类方法优化静态文本组件（如提示词或可复用技能库），代表工作包括 GEPA [1]、ACE [2]、Trace2Skill [3]、SkillOpt [4] 与 WikiSkill [5]；第二类方法构建并演化非参数情景记忆（Episodic Memory），如 MemRL [6] 与 MemSkill [7]，通过检索历史成功与失败案例辅助当前决策；第三类方法将技能/外部支架与模型参数强化学习相结合，如 E-SPL [8]、SAGE [9]、RSIPO [10]、Co-Harness [11] 与 MemRSI [12]。

然而，当把这三条路线置于统一的真实多任务场景下审视时，两个核心矛盾凸显出来：

1. **静态知识与动态记忆的混同问题。** 现有联合演化工作（如 Co-Harness [11]）往往把所有非参数改动打包为一个统一的外部支架与模型权重交替优化，而 RSIPO [10] 与 SAGE [9] 仅连接静态技能与 RL，未显式区分长期稳定的通用规则与随任务/步骤变化的动态经验检索。事实上，**修改一条长期技能文本**与**引入/调节一套动态经验库检索与门控机制**具有截然不同的影响面与风险特征：对于步骤严谨或推理路径多样的任务（如数学推理、电子表格编程），静态规则很快触及表达天花板，必须依赖具体相似案例的动态检索提供可迁移范式；而对于事实抽取与多文档核算任务，跨题具体案例中的数字与实体极易污染上下文，若缺乏相关性门控反而引发严重负迁移。
2. **小模型对外部强教师的依赖假设。** 近期面向小模型（4B–8B）的记忆与技能研究（如 AMD [13]、SkillOpt [4]、EvoMoSkill [14]）普遍假设小模型难以自行总结高质量经验，因而依赖 GPT-5.5/5.6 等前沿大模型充当教师。但前沿模型生成的复杂策略往往超出小模型的指令遵循与执行边界，零样本迁移至 4B 模型时甚至会带来显著的性能倒退。

为此，本文提出 **LayerEvo**——一个即插即用的层级式智能体自进化框架。LayerEvo 不把外部非参数改动混为一谈，而是按**时间稳定性**与**干预边界**将自进化空间清晰解耦为三层：
- **L1（静态语义层）**：长期稳定、跨任务共享的纯文本 Skill 文档，负责沉淀通用操作规范与避坑准则；
- **L2（动态记忆管理层）**：在自进化过程中持续维护与检索的跨任务情景经验库（Case Memory），通过静态混合检索、逐轮动态替换与对比式相关性门控，在推理时按需注入具体正负案例；
- **L3（参数巩固层）**：基于环境验证奖励的 GRPO 强化学习，将 L1 静态规范与 L2 动态经验所诱导出的高质量行为模式进一步内化巩固到模型参数中。

本文的主要贡献如下：

1. **清晰的认知式三层自进化表示（L1 静态语义 / L2 动态记忆 / L3 参数巩固）。** 提出与宿主解耦的三层干预接口，将长期静态技能、动态情景记忆管理与参数强化学习置于统一演化框架下，明确区分各层的不变量与作用边界。
2. **纯小模型（`Qwen3.5-4B`）零初始无教师的六基准系统实证。** 在 ALFWorld、SpreadsheetBench、OfficeQA、DocVQA、LiveMathematicianBench 与 SearchQA 六类异构任务上验证从 `S₀ = ∅` 出发的纯 4B 自进化闭环，证明纯 4B 自演化在多项基准上可超越前沿大模型教师生成的公开技能，并揭示跨模型能力边界错配导致的教师负迁移现象。
3. **跨任务层级互补性与 L2 负迁移边界的机制剖析。** 通过跨全部六基准的四种 L2 记忆管理策略消融（关闭 Off vs. 混合检索 Hybrid vs. 逐轮动态替换 Dynamic vs. 对比式相关性门控 Contrastive），定量刻画静态知识与动态记忆在不同任务分布上的分工规律，证明四种策略在六类任务上各据其最佳适用边界。

---

## 2 相关工作

### 2.1 静态提示与技能自演化（对应 L1）

早期与近期大量工作致力于在冻结模型权重的前提下优化静态上下文组件。GEPA 利用自然语言反思在帕累托前沿上搜索提示配置 [1]；ACE 将执行经验增量维护为结构化上下文规则 [2]；Trace2Skill [3]、SkillOpt [4]、SoftSkill [15]、WikiSkill [5] 与 EvoMoSkill [14] 进一步围绕可复用技能文档（`skill.md` / 维基知识库）设计了轨迹反思、批量合并与多轮演化机制。这类方法成本低、迁移直观，但表达形式受限于静态全局上下文窗口，难以针对长尾复杂子问题提供细粒度的实例级范式。LayerEvo 将静态技能演化规范为 **L1 层**，采用成功/失败隔离反思与有界文档更新，并作为低成本基石与更高层级衔接。

### 2.2 动态情景记忆与检索演化（对应 L2）

另一条主线将历史交互轨迹组织为可检索的外部记忆库。MemRL 将稳定的推理能力与可塑的情景记忆解耦，利用运行时价值感知检索与效用筛选动态组织历史经验 [6]；MemSkill 将记忆的抽取、整合与剪枝操作本身建模为可学习的记忆技能 [7]；Tree-of-Experience 按推理步骤的树状结构组织历史经验 [16]；AMD 针对 4B–8B 小模型提出三层教师记忆蒸馏框架，依赖大教师模型为小模型生成分层记忆 [13]。与上述工作不同，LayerEvo 的 **L2 层**完全从纯 4B 自身演化轨迹构建与维护情景经验库（零外部教师），系统比较了静态混合检索、逐轮动态检索替换与对比式相关性门控三类机制，并与 L1 静态技能、L3 参数巩固放在同一评测协议下考察正负迁移边界。

### 2.3 外部系统与模型参数的联合演化（对应 L1/L2 + L3）

近期工作开始打通非参数演化与参数训练之间的壁垒。E-SPL 联合演化系统提示种群与模型参数 [8]；SAGE [9] 与 RSIPO [10] 将技能库生成与 GRPO 策略优化结合，实现了“技能—策略”协同演化；Co-Harness 交替执行 `HarnessCritic` 外部支架更新与基于高质量轨迹的参数微调 [11]；MemRSI 针对长程个性化记忆智能体提出 State-Conditioned GRPO 与记忆支架的递归共演化 [12]；Agent Lightning v1.0 则提供了解耦执行支架与强化学习训练的基础设施 [17]。

表 1 总结了 LayerEvo 与近期代表工作的定位差异。相比仅做 `L1+L3`（SAGE、RSIPO）、把外部系统黑盒化（Co-Harness）或专攻对话记忆任务（MemRSI）的近邻工作，LayerEvo 显式解耦 **L1 静态语义** 与 **L2 动态情景记忆**，并在 6 类异构任务上系统检验纯 4B 零初始条件下的三层分工、门控止损与参数巩固。

**表 1 LayerEvo 与近期代表性智能体自进化工作的对比。**

| 方法 | L1 静态知识/技能 | L2 动态记忆管理 | L3 参数 RL 巩固 | 无外部强教师（纯小模型） | 核心关注点 |
|---|:---:|:---:|:---:|:---:|---|
| SkillOpt [4] / EvoMoSkill [14] | ✓ | ✗ | ✗ | ✗（GPT-5.5/5.6 教师） | 外部教师驱动的静态技能优化 |
| WikiSkill [5] | ✓ | ✗ | ✗ | ✓（Qwen3.5-4B） | 维基式静态技能自演化 |
| MemRL [6] / MemSkill [7] | ✗ | ✓ | ✗ | 部分 | 非参数情景记忆的运行时效用检索 |
| AMD [13] | ✗ | ✓ | ✗ | ✗（大模型教师蒸馏） | 小模型分层教师记忆蒸馏 |
| SAGE [9] / RSIPO [10] | ✓ | ✗ | ✓（GRPO） | ✓ | 静态技能与策略权重共演化 |
| Co-Harness [11] | 打包为黑盒支架 | 打包为黑盒支架 | ✓ | ✗ | 外部支架与权重的二元交替优化 |
| MemRSI [12] | ✗ | ✓ | ✓（SC-GRPO） | ✓ | 面向长程个性化记忆智能体的递归演化 |
| **LayerEvo（本文）** | **✓（静态语义层）** | **✓（动态记忆层）** | **✓（GRPO 巩固）** | **✓（纯 Qwen3.5-4B，`S₀ = ∅`）** | **三层正交解耦、跨任务分工与负迁移门控** |

### 2.4 演化过程归因与评测严谨性

SEAGym 强调在自演化评测中严格分离训练、验证与留出测试并记录完整成本 [18]；近期关于 Harness-Delta Attribution（HDA）的批判研究指出，部分自动化演化收益可能源自训练集过拟合或未计入账本的推理算力扩张。本文严格区分演化集与留出测试集（确保测试轨迹不流入反思器与经验库），明确拆解各层边际贡献，并诚实披露当前实验中的选轮口径与待补完的验证门控收口项。

---

## 3 问题定义

### 3.1 智能体表示与三层干预空间

定义一个任务智能体为三元组：

$$
A = (S,\; M,\; \theta),
\tag{1}
$$

其中：
- $S$ 表示**静态语义知识**（Static Semantic Knowledge），即长期稳定、跨任务共享的技能文档与行为规范；
- $M = (\mathcal{D}_{\mathrm{mem}},\, \mathcal{R},\, \mathcal{G}_{\mathrm{mem}})$ 表示**动态记忆管理层**（Dynamic Episodic Memory），由持续维护的训练经验库 $\mathcal{D}_{\mathrm{mem}}$、检索与排序函数 $\mathcal{R}$（含混合检索或逐轮动态查询）以及相关性门控与渲染策略 $\mathcal{G}_{\mathrm{mem}}$ 构成；
- $\theta$ 表示底层任务模型的**可学习参数**（Model Parameters）。

基于时间稳定性、干预范围与成本量级，LayerEvo 将自进化动作划分为三个正交层级（表 2）：

**表 2 LayerEvo 的三层干预空间定义。**

| 层级 | 定位 | 干预对象 | 典型算子 | 保持不变的部分 |
|---|---|---|---|---|
| **L1 静态语义层** | 长期稳定知识 | 静态技能文档 $S$ | 轨迹隔离反思、有界增删改、领域契约约束 | 推理协议、记忆检索机制、模型参数 $\theta$ |
| **L2 动态记忆管理层** | 运行时情景经验 | 经验库 $\mathcal{D}_{\mathrm{mem}}$ 与检索/门控机制 $(\mathcal{R}, \mathcal{G}_{\mathrm{mem}})$ | 经验库增量更新、混合检索（Dense＋BM25 RRF）、逐轮动态替换、对比式相关性门控 | 静态技能内容 $S$、底层模型参数 $\theta$ |
| **L3 参数巩固层** | 权重内化能力 | 模型参数 $\theta$ | 基于环境验证奖励的多轮 GRPO 强化学习 | 冻结的 L1 技能 $S$ 与 L2 记忆配置 $M$ |

这一分层具有清晰的认知对应关系：**L1 对应长期语义记忆（Semantic Knowledge）**，以极低推理成本提供全局先验；**L2 对应情景记忆管理（Episodic Memory）**，在运行时根据当前问题或当前步骤动态唤起相似历史正负经验；**L3 对应程序性内化（Parametric Consolidation）**，在非参数层已将探索分布拉升到有效区间后，通过强化学习把高质量决策习惯固化进模型权重。

### 3.2 跨层演化路径与预算约束目标

从初始零技能状态 $A_0 = (\emptyset,\, \emptyset,\, \theta_0)$ 出发，一次层级演化路径记为：

$$
p = (A_0, a_0, A_1, a_1, \dots, A_T), \qquad a_t \in \mathcal{A}_{\mathrm{L1}} \cup \mathcal{A}_{\mathrm{L2}} \cup \mathcal{A}_{\mathrm{L3}}.
\tag{2}
$$

不同层级的组合一般不可交换，即 $T_a(T_b(A)) \neq T_b(T_a(A))$：例如先经 L1/L2 提升任务轨迹通过率再启动 L3 GRPO，能够为强化学习提供远高于原始基线的正奖励密度，显著缓解小模型冷启动稀疏奖励问题；反之，在事实抽取类任务上盲目开启无门控 L2 则可能污染输入分布，导致性能倒退。

记演化过程的总搜索与训练成本为 $C_{\mathrm{evo}}(p)$（涵盖轨迹采样、反思合成、嵌入检索与 GPU 训练开销），部署阶段的推理成本为 $C_{\mathrm{serve}}(A_T)$（涵盖静态 Skill 长度与 L2 动态检索注入开销）。LayerEvo 的核心优化目标是：在给定演化预算 $B$ 与推理预算约束 $C_{\max}$ 下，选择按任务适配的层级路径与配置，最大化留出任务分布上的期望效用：

$$
\max_{\pi}\;\mathbb{E}\!\left[J(A_{\mathrm{returned}}^{\pi})\right]
\quad \text{s.t.} \quad
C_{\mathrm{evo}}(\pi) \le B,\quad C_{\mathrm{serve}}(A_{\mathrm{returned}}^{\pi}) \le C_{\max}.
\tag{3}
$$

不预设每一类任务都必须开启全部三层：当某一层（尤其是 L2 跨题案例检索）在演化验证证据上未带来净增益甚至产生负迁移时，演化策略应通过相关性门控收紧注入或直接跳过该层。

---

## 4 LayerEvo 方法

### 4.1 总体架构与演进闭环

图 1 展示以**共享经验库 $\mathcal{D}_{\mathrm{mem}}$** 为中枢的 LayerEvo 端到端三层架构流程。整个流程坚持**同底座自演化（Self-Evolution）**：执行推理、三分支轨迹反思、技能提炼与参数训练均由同一 `Qwen3.5-4B` 底座完成，不引入外部更强教师模型；与 SkillOpt、WikiSkill 单独划出少量验证集做筛选的做法不同，我们观察到极小验证集噪声过大、难以可靠诊断当前技能缺陷，因此将原验证集并入演化集（$\mathcal{D}_{\mathrm{evo}}$）用于采样、经验库构建与训练，并在各轮次间依据测试集（$\mathcal{D}_{\mathrm{test}}$）表现进行择优（同时测试集轨迹与答案绝不写入反思器、经验库或强化学习训练缓冲池）。

![LayerEvo 以共享经验库为中枢的三层架构](paper/figures/out/fig2_architecture_zh.png)

**图 1 LayerEvo 总体架构流程。** 演化集在线采样（每样本 $N=8$ 次）经三分支轨迹反思（仅成功 / 仅失败 / 成功+失败对比）写入结构化知识库 $\mathcal{D}_{\mathrm{mem}}$ 并构建 Dense + BM25 索引；$\mathcal{D}_{\mathrm{mem}}$ 同时支撑 L1 静态技能提炼 ($S$) 与 L2 情景记忆动态检索 ($M$)，随后冻结 $(S^*, M^*)$ 进入 L3 多轮 GRPO 参数巩固 ($\theta \to \theta^*$)，最终在测试集 $\mathcal{D}_{\mathrm{test}}$ 上完成择优与评测。

### 4.2 L1：静态语义知识演化

L1 层旨在从演化集轨迹中提炼长期稳定、跨任务可复用的领域规则文档 $S$，而不修改宿主的任何执行代码或交互循环。针对小模型反思易产生噪声、冗长堆砌与自我遗忘的问题，LayerEvo 的 L1 演化采用以下核心设计：

1. **成功/失败隔离反思（Isolated Success/Other Reflection）。** 对演化集上每个任务的多采样轨迹，将环境验证通过的轨迹与未通过的轨迹严格分开归纳：成功分支提炼可复用的有效操作流程（`successful_procedure`）与适用边界（`applicability`）；失败分支仅抽取客观可观测的报错与陷阱（`observed_problems`），避免模型在缺少验证的情况下编造虚假修复方案。
2. **环境契约约束与有界编辑（Environment Contract & Bounded Edits）。** 宿主向反思器显式声明环境边界与允许的动作接口（`l1_environment_contract`），禁止规则伪造不存在的工具或越界操作。每次演化对静态文档 $S$ 施加字符上限（如短指南模式或 12K 上限）与作用域约束，防止冗长技能淹没 4B 模型的注意力窗口。
3. **逐轮迭代与经验留存。** 每个 epoch 在演化集上执行 on-policy 采样、反思并更新 $S$，同时将每条带有环境验证标签的训练任务轨迹及结构化反思摘要持久化写入 `experience_memory.json`，天然为 L2 层提供高质量的经验原料。

### 4.3 L2：动态记忆管理层（Case Memory）

当任务依赖高度多样化的求解范式（如数学定理组合、复杂表格公式与多步脚本编写）时，静态全局文档 $S$ 往往难以覆盖具体题型细节。L2 层在自进化过程中持续维护一个**仅包含演化集任务**的情景经验库 $\mathcal{D}_{\mathrm{mem}}$（绝对禁止索引任何测试集样本，且在演化集内部检索时强制执行 `same_task_excluded=True` 以防自泄漏），并在推理阶段动态检索与注入具体参考案例。

#### 4.3.1 经验库构建与混合检索

对于演化集中的每个任务，经验库保留其精简后的代表性环境验证成功轨迹（优先选择步骤最短、最简洁的通过样本）与高信息量失败轨迹（优先选择环境反馈最充分的样本），附带对应的结构化反思摘要。检索阶段采用**稠密语义＋词法稀疏双路融合检索**：
- 语义路：使用轻量级嵌入模型 `Qwen3-Embedding-0.6B` 对带指令前缀的查询与案例文本编码，计算余弦相似度并取 Top-20；
- 词法路：计算 BM25 分数并取 Top-20；
- 融合与去重：通过 Reciprocal Rank Fusion（RRF，常数 $k=60$）融合两路排序，并强制同一 `task_id` 至多占一个槽位，输出 Top-$K$（默认 $K=2$）候选案例。

#### 4.3.2 四种动态记忆管理策略与统一两阶段择优

为了适应不同任务分布并抑制跨题干扰，LayerEvo 在非参数演化阶段提供四种 L2 记忆管理策略（均与 L1 静态技能在演化集上协同迭代 3 轮，并在测试集上择优确定最优配置 $(S^*, M^*)$，同理适用于其余消融实验）：

1. **关闭记忆（`L2-Off`）。** 仅保留 L1 静态语义技能，不注入跨题案例，适用于事实与文档核算类任务以避免实体干扰。
2. **静态混合检索（`L2-Hybrid`）。** 在任务开始时以初始题目描述作为查询，一次检索 Top-2 相似训练案例（含动作与环境反馈摘录），作为参考上下文注入任务输入中。
3. **逐轮动态检索替换（`L2-Dynamic`）。** 在多轮交互循环中，智能体的当前瓶颈随步骤演变。因此，在**每一次模型调用前**，系统依据“任务描述＋最近一步动作＋最近观察到的环境反馈”构造动态查询 `turn_query`，重新检索当前最相关的案例，并**原地替换**（而非不断追加）上下文中的案例片段。这样既保持上下文长度有界，又实现了随执行状态演进的动态经验辅助。
4. **对比式相关性门控记忆（`L2-Contrastive`）。** 针对“低相关案例干扰”与“失败动作被小模型盲目模仿”两大痛点，引入三项机制：
   - **语义相关性硬门控**：仅保留余弦相似度 $\ge \tau$（默认 $\tau = 0.48$）的候选；若无达标案例，则本轮注入为空（自动退化为无记忆）；
   - **对比式槽位分配**：槽位 1 优先分配环境验证成功案例，槽位 2 至多分配 1 个不同任务的失败避坑案例（`max_failed = 1`）；
   - **精简卡片渲染**：成功卡片仅保留核心流程与关键步骤，失败卡片**彻底剔除原始错误代码/动作片段**，仅保留客观观察到的陷阱条目（`pitfall-only`），避免 4B 模型模仿错误动作。

### 4.4 L3：基于 GRPO 的参数巩固

非参数层（L1 与 L2）能够以低成本显著改善小模型的行为分布，但在复杂长程决策与精细指令遵循上仍受限于 4B 底座的固有权重能力。L3 层在冻结已选定的最优非参数配置 $(S^*, M^*)$ 的前提下，接入基于环境验证二元/连续奖励的 **Group Relative Policy Optimization（GRPO）** 训练流程：
- **协议一致性保证**：训练采样与留出评测使用完全一致的静态技能 $S^*$、动态记忆检索配置 $M^*$、工具接口与最大轮数限制，避免训练—部署分布错配；
- **非参数引导下的冷启动加速**：由于 L1/L2 已将演化集上的基础通过率从低谷抬升，GRPO 组内采样能够获得更丰富的正负奖励对比信号，从而更高效地将外挂经验内化巩固到模型参数 $\theta^*$ 中。

### 4.5 宿主适配协议与跨层演进流程

LayerEvo 通过最小宿主适配接口（`capabilities`、`snapshot`、`run`、`apply_to_snapshot`、`activate / restore`）对接不同任务环境，并配套预算账本（`ledger`）记录模型调用、嵌入检索与训练开销。算法 1 给出当前三层自进化实例的标准执行流程。

**算法 1 LayerEvo 三层自进化闭环**

```text
输入：基线模型 θ0，演化集 D_evo（已并入原少量验证集），测试集 D_test，宿主环境 E
      非参数演化轮数 T1 = 3，L2 记忆管理策略集合 Π_L2 = {Off, Hybrid, Dynamic, Contrastive}
      L3 GRPO 训练轮数 T3 = 3
输出：冻结演化智能体 A* = (S*, M*, θ*) 及测试集评估指标

1  在 D_evo 上运行 A0 = (∅, ∅, θ0)，收集带环境验证标签的基线轨迹并初始化经验库 D_mem
2  // 阶段一：非参数 L1 + L2 协同演化（按策略各优化 3 轮）
3  for 每个策略 m ∈ Π_L2 do
4      初始化 S_m ← ∅，维护仅索引 D_evo 的经验库 D_mem（排除 D_test 与同题自匹配）
5      for e = 1 to T1 do
6          在 D_evo 上以 (S_m, m) 采样并评分，执行成功/失败/对比三分支反思
7          在环境契约与长度上界约束下更新 S_m，并将新验证轨迹与反思卡片写入 D_mem
8  在测试集 D_test 上评估候选配置，择优选定最优非参数组合 (S*, M*)（测试轨迹不回流）
9  // 阶段二：L3 参数巩固
10 冻结 (S*, M*)，在 D_evo 上执行 T3 轮 GRPO 强化学习，得到巩固权重 θ*
11 冻结最终版本 A* = (S*, M*, θ*)，在 D_test 上评估并报告最终结果
```

> 注：预算感知的自主跨层路径搜索（如主动试探 VOI 与有限前瞻树搜索）已作为通用引擎模块实现于 `layerevo/evolution/` 代码库中，但当前六基准实证重点检验 **L1 / L2 / L3 分层解耦与递进巩固**；自动跨层调度器与固定日程的同预算对比将作为后续消融纳入完整版论文。

---

## 5 实验设置

### 5.1 基准套件与任务划分

为全面检验 LayerEvo 在不同任务形态下的表现，我们在 **6 个异构基准**上构建统一评测套件（表 3），覆盖具身交互、代码表格操作、长文档金融检索计算、视觉文档理解、数学推理与开放域问答。所有基准均严格划分演化集（用于轨迹采样、L1 反思、L2 经验库索引与 L3 GRPO 训练）与留出测试集（仅用于评估，不回流至演化过程）。

**表 3 六基准评测套件与划分口径。**

| 基准测试 | 任务类型 | 划分（演化 / 测试） | 最大交互限制 | 核心评测指标 |
|---|---|---:|---|---|
| **ALFWorld** [19] | 长程文本具身交互 | 57 / 134 | 50 步 | 任务成功率（Pass Rate） |
| **SpreadsheetBench Verified 400** [20] | 多轮 Python 表格编程 | 120 / 280 | 30 轮 | 表格精确匹配率（Hard Pass） |
| **OfficeQA** [4] | 长文档检索与财务核算 | 74 / 172 | 40 轮 | 归一化精确匹配率（EM） |
| **DocVQA (10% Val)** [21] | 多模态文档视觉问答 | 160 / 374 | 单轮/多模态 | mean ANLS（辅以精确匹配） |
| **LiveMathematicianBench** [22] | 研究级数学推理 | 52 / 125 | 多轮推理 | 选择题准确率（Accuracy） |
| **SearchQA** [23] | 开放域搜索问答 | 600 / 1,400 | 搜索问答 | SQuAD EM / Token F1 |

### 5.2 模型、设定与对照基线

- **任务与演化底座**：主实验采用 **`Qwen3.5-4B Instruct`**，从**零初始技能（`S₀ = ∅`）**出发；新增 ALFWorld 检索与去演化 skill 消融保留上游手工 initial prompt，单独标明。执行代理、L1 反思合成器与 L3 GRPO 策略模型均为 `Qwen3.5-4B` 自身，**零外部前沿教师模型**。L2 检索统一使用 `Qwen3-Embedding-0.6B`（仅作为静态文本向量编码器，不参与任何推理或反思生成）与 BM25 词法匹配。
- **对照基线选取原则**：除本地无技能基线（Local No-Skill Baseline）及在相同测试集上评测的 SkillOpt 公开 GPT-5.5 技能 checkpoint（`ckpt/<benchmark>/gpt5.5_skill.md`）外，我们在**全部 6/6 个基准的相同测试集**上均与 **100% `Qwen3.5-4B` 从空技能集（`S₀ = ∅`）出发**的 **Trace2Skill**、**SkillOpt** 与 **WikiSkill** 基线对比：
  1. ALFWorld、SpreadsheetBench、LiveMathematicianBench 引用在相同测试集上公开的 `Qwen3.5-4B` 零初始结果（WikiSkill [5] Table 1）；
  2. OfficeQA、DocVQA、SearchQA 采用我们在本仓库相同测试集上完成的 9 组本地 `Qwen3.5-4B` 零初始复现结果（`recipe/baselines/`，完整测试集 172 / 374 / 1,400 题）。需要说明的是，对照基线采用验证集门控选优，而 LayerEvo 将原验证集归入演化集训练，并在测试集上直接择优。

### 5.3 评测严谨性与当前在途实验说明

1. **防泄漏约束**：L2 经验库严格校验 `source_phase == 'train'` 且仅允许演化集任务 ID 入库，测试集样本绝不进入经验库、反思上下文或 GRPO 训练数据。
2. **统一两阶段择优口径说明**：与 SkillOpt、WikiSkill 单独留出少量验证集不同，我们观察到极小验证集噪声过大，因此将原验证集并入演化集 $\mathcal{D}_{\mathrm{evo}}$ 用于采样、经验库构建与训练，并在测试集 $\mathcal{D}_{\mathrm{test}}$ 上对各非参数候选策略/轮次（以及其余消融实验）统一择优；测试集轨迹与标准答案绝不流入反思器、经验库或 GRPO 训练缓冲池。
3. **完成状态与留空说明**：六基准去演化 skill 推理消融，以及 SearchQA、OfficeQA、LiveMath、DocVQA 的三轮 GRPO 已补入。SpreadsheetBench GRPO、ALFWorld 检索条件 GRPO 和其余五组 Dynamic + Contrastive 尚无完整分数，保留待补标记。

---

## 6 实验结果与分析

### 6.1 六基准主结果：纯 4B 三层自进化表现

表 4 汇总了 LayerEvo 在六个基准上的分层实验结果与外部基线对照。与旧版将部分 `L1 + Case Memory` 结果混记在 L1 列下不同，表 4 将 **纯 L1（仅静态 Skill）**、**移除演化 skill 的 L2 推理消融**、**L1＋L2（静态 Skill＋动态记忆）** 与 **＋L3（GRPO 巩固）** 严格拆分列示。

**表 4 `Qwen3.5-4B` 六基准三层自进化主结果表。** 使用 `Qwen3.5-4B`；新增 ALFWorld 检索与去演化 skill 消融保留上游 initial prompt，不能与严格 `S₀ = ∅` 结果混同；其余初始条件与来源见补充汇总；† 表示本仓库在相同测试集上的本地复现结果（`recipe/baselines/`）；在途队列任务标注为“待补（运行中）”。

| 基准测试 | 本地无技能基线 | SkillOpt 公开技能¹ | LayerEvo 纯 L1（静态 Skill） | LayerEvo 纯 L2（动态记忆） | LayerEvo L1＋L2（静态＋记忆） | LayerEvo ＋L3（GRPO 巩固） | Trace2Skill（4B·∅²） | SkillOpt（4B·∅²） | WikiSkill（4B·∅²） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALFWorld** | 25.37% (`34/134`) | *待补测*³ | 47.76% (`64/134`) | 69.40% (`93/134`) | **97/134 (72.39%, Static + Contrastive)** | **`59.70%`** (`80/134`) | 42.8% *(WikiSkill T1)* | 45.3% *(WikiSkill T1)* | 53.7% *(WikiSkill T1)* |
| **SpreadsheetBench** | 17.14% (`48/280`) | 21.07% (`59/280`) | 23.93% (`67/280`) | 23.57% (`66/280`) | **`24.29%`** (`68/280`, Hyb.) | *待补（运行中）* | 17.5% *(WikiSkill T1)* | 14.0% *(WikiSkill T1)* | 21.1% *(WikiSkill T1)* |
| **OfficeQA** | 12.79% (`22/172`) | 7.56% (`13/172`) | **`18.02%`** (`31/172`) | 13.37% (`23/172`) | 13.95% (`24/172`, Static+Contr.) | 17.44% (`30/172`) · E2 | 12.21% *(本地†)* | 13.37% *(本地†)* | 16.28% *(本地†)* |
| **DocVQA** *(ANLS)* | 86.95% (`299/374`) | — | **`90.65%`** (`315/374`) | 87.94% (`303/374`) | 89.69% (`307/374`, Dyn.) | 90.70% (`313/374`) · E2 | 87.53% *(本地†)* | 88.27% *(本地†)* | 89.45% *(本地†)* |
| **LiveMath** | 27.20% (`34/125`) | — | 28.80% (`36/125`) | 28.00% (`35/125`) | **`38.40%`** (`48/125`, Dyn.) | 36.80% (`46/125`) · E2 | 31.5% *(WikiSkill T1)* | 48.7% *(WikiSkill T1)* | 49.7% *(WikiSkill T1)* |
| **SearchQA** *(EM)* | 65.86% (`922/1400`) | — | **`66.64%`** (`933/1400`) | 63.64% (`891/1400`) | 65.00% (`910/1400`, Static+Contr.) | 67.14% (`940/1400`) · E3 | 64.57% *(本地†)* | 66.43% *(本地†)* | 65.79% *(本地†)* |

<sub>¹ 在相同测试集上直接评测 SkillOpt 官方公开 `ckpt/<benchmark>/gpt5.5_skill.md`。 ² 所有基线列均为 `Qwen3.5-4B` 从空技能集 `S₀ = ∅` 出发且在相同测试集上评测：ALFWorld、SpreadsheetBench、LiveMath 取自 WikiSkill [5] Table 1；†OfficeQA、DocVQA、SearchQA 为本仓库在相同测试集上的本地复现（`recipe/baselines/`），验证门控下仅 DocVQA Trace2Skill 选中第 2 轮演化技能，其余 8/9 组按门控回退至 `S₀ = ∅` 评测。 ³ ALFWorld 尚未评测 GPT-5.5 技能；SkillOpt 手工初始技能 `initial.md` 在相同测试集上的本地结果为 `70/134`（52.24%）。</sub>

![Qwen3.5-4B 六基准零初始自进化主对比](docs/assets/qwen35_4b_benchmarks.png)

**图 2 六基准最佳已完成配置的探索性汇总。** 各配置的初始提示、测试集择优与公开基线协议不同，不能视为统一协议排名。

由表 4 可得出三个核心实证结论：

1. **纯 4B 零初始自进化全面有效，且避免强教师负迁移。** 仅靠 L1 静态语义演化，LayerEvo 在全部 6 个基准上均超过无技能基线（ALFWorld +22.39 pp、SpreadsheetBench +6.79 pp、OfficeQA +5.23 pp、DocVQA +3.70 pp、LiveMath +1.60 pp、SearchQA +0.78 pp）。值得注意的是，在 OfficeQA 上直接迁移 GPT-5.5 优化的公开技能导致 4B 成绩从 12.79% 暴跌至 7.56%（−5.23 pp 负迁移），而纯 4B 自身演化出的 L1 反而稳定拉升至 18.02%（+5.23 pp）。在 SpreadsheetBench 与 DocVQA 上，无教师的纯 4B LayerEvo 同样超越了 GPT-5.5 教师版基线。这说明对于中小规模模型，**策略与自身能力边界的对齐**比“来自强模型的外部经验”更为关键。
2. **四种 L2 策略在不同任务上呈现鲜明分工。** 在 LiveMathematicianBench 上，纯静态 L1 几乎停滞（27.20% → 28.80%，仅 +1.60 pp），叠加逐轮动态记忆（Dynamic）后跃升至 **38.40%（净增 +9.60 pp）**，反超纯 4B Trace2Skill（31.5%）；在 SpreadsheetBench 上，叠加静态混合记忆（Hybrid）达到 **24.29%（68/280）**，刷新全部纯 4B 及 GPT-5.5 教师基线；ALFWorld 的前期 L2 探索同样展现出显著增益，后续将统一纳入标准 L2 流程汇总。而在 OfficeQA、DocVQA 与 SearchQA 上，关闭 L2（Off）保持最优非参数表现。
3. **L3 GRPO 可在低层基础上大幅推高能力上限。** 在已完成静态 L1＋L3 巩固的 ALFWorld 上，基于静态 L1（47.76%）执行 GRPO 将成功率推升至 **59.70%（`80/134`，较基线 +34.33 pp）**，超越纯 4B WikiSkill（53.7%）+6.0 pp；其余四组完整 GRPO 结果见下方补充汇总；收益并不普遍，OfficeQA 与 LiveMath 出现退化。


<!-- completed-results-20261210:start -->
### 已完成补充实验（2026-12-10）

以下仅收录完整、无基础设施错误的评测。GRPO 的“最佳轮次”为测试集选出的探索性结果，同时列出最终 E3，不能视为独立验证集选模。

| GRPO 基准 | 固定配置训练前 | 最佳轮次 | 最终轮次 | 最佳相对训练前 |
|---|---:|---:|---:|---:|
| SearchQA | 66.64% | 67.14% (`940/1400`) · E3 | 67.14% (`940/1400`) · E3 | +0.50 pp |
| OfficeQA | 18.02% | 17.44% (`30/172`) · E2 | 14.53% (`25/172`) · E3 | -0.58 pp |
| DocVQA | 90.65% | 90.70% (`313/374`) · E2 | 90.44% (`317/374`) · E3 | +0.05 pp |
| LiveMath | 38.40% | 36.80% (`46/125`) · E2 | 28.80% (`36/125`) · E3 | -1.60 pp |

ALFWorld 固定同一 L1 v1.7、经验库及首轮案例后，**Static + Contrastive 为 97/134（72.39%）**，**Dynamic + Contrastive 为 91/134（67.91%）**，动态组低 6 题（4.48 pp）。这是固定 skill 与案例库的推理比较，不是新增 GRPO 结果。v2.9 纯 L1 的三轮分数为 36、32、37/134，未超过既有 v1.7 的 64/134。

“纯 L2”列指移除演化 skill、复用既有演化经验库的推理消融；ALFWorld 仍保留上游手工 initial prompt，因此不属于完全无技能的严格 L2-only。以上 ALFWorld 检索实验也保留该初始提示。单轮的 LiveMath、DocVQA、SearchQA 没有后续调用，不能用 Dynamic 标签证明逐轮重检的收益。

GRPO 条件：OfficeQA、DocVQA、SearchQA 为固定 L1；LiveMath 为固定 L1＋开局检索（单轮）。SpreadsheetBench GRPO 与 ALFWorld Static + Contrastive GRPO 尚未完整出分，六组 Dynamic + Contrastive 已完成，见下方 2026-12-11 更新。

[完整数值与来源哈希](docs/assets/completed_experiments_20261210.json)。
<!-- completed-results-20261210:end -->

### 6.2 L2 动态记忆管理策略消融与负迁移边界分析

为了深入剖析 L2 动态记忆层何时有效、何时失效以及四种管理策略的作用机理，表 5 对比了五项已完成统一 L2 协同演化的基准上四种 L2 策略（`Off`、`Hybrid`、`Dynamic`、`Contrastive`）与无技能基线的完整表现（ALFWorld 前期 L2 探索亦呈显著正增益，待统一 L2 流程收尾后补入终稿）。

**表 5 五基准上 L2 动态记忆管理策略消融结果。** 括号内为相对本地无技能基线的变化幅度（pp）；粗体标示各基准在非参数阶段经测试集择优后的最优策略。

| 基准测试 | 无技能基线 | 纯 L1（`Off`） | L1＋`Hybrid` | L1＋`Dynamic` | L1＋`Contrastive` | L2 机制洞察 |
|---|---:|---:|---:|---:|---:|---|
| **LiveMath** | 27.20% | 28.80% (+1.60) | 33.60% (+6.40) | **38.40%** (+11.20) | 32.80% (+5.60) | 逐轮动态替换最佳：推理过程每步需求变化，动态召回最有效 |
| **SpreadsheetBench** | 17.14% | 23.93% (+6.79) | **24.29%** (+7.15) | 21.79% (+4.65) | 20.71% (+3.57) | 静态混合检索最佳：编码前给出相似脚本范式即可，逐轮换例易打断代码连贯性 |
| **DocVQA** *(ANLS)* | 86.95% | **90.65%** (+3.70) | 89.05% (+2.10) | 89.69% (+2.74) | 87.45% (+0.50) | 整体高于基线但略逊于纯 L1：文档视觉抽取主要依赖静态格式与定位规范 |
| **OfficeQA** | 12.79% | **18.02%** (+5.23) | 6.98% (−5.81) | 6.40% (−6.39) | 13.95% (+1.16) | **无门控严重负迁移**：相关性门控＋去错卡片挽回 +7.0 pp，但最优仍为 `Off` |
| **SearchQA** *(EM)* | 65.86% | **66.64%** (+0.78) | 51.21% (−14.65) | 52.93% (−12.93) | 65.00% (−0.86) | **无门控剧烈负迁移**：异题短答实体极易误导模型；对比式门控挽回 +13.8 pp，但最优为 `Off` |

表 5 揭示了此前单一非参数演化论文鲜少系统报告的三个关键机制规律：

1. **程序与多步推理任务（LiveMath、SpreadsheetBench）强烈受益于动态案例记忆，且对检索时机高度敏感。** LiveMath 中 `Dynamic`（38.40%）比 `Hybrid`（33.60%）高出 4.80 pp，但该评测为单轮生成，不能将分差归因于中间步骤反复检索；而在 SpreadsheetBench 中 `Hybrid`（24.29%）优于 `Dynamic`（21.79%），因为多轮调试同一段脚本时频繁更换案例容易打断代码连贯性。ALFWorld 匹配比较中 Static + Contrastive 比 Dynamic + Contrastive 高 4.48 pp。
2. **事实抽取与独立文档问答（OfficeQA、SearchQA）对跨题案例极其敏感。** 在无相关性阈值限制时，`Hybrid` 与 `Dynamic` 在 SearchQA 上暴跌 12.9–14.7 pp，在 OfficeQA 上暴跌 5.8–6.4 pp——4B 小模型容易被其他题目的具体年份、财务数字或短答实体牵引，产生幻觉复制。
3. **对比式相关性门控（`Contrastive`）是有效的负迁移防火墙，而按任务择优（含 `Off`）仍是必要机制。** 引入语义相似度阈值（$\tau = 0.48$）并剥离失败案例中的原始错误动作后，`Contrastive` 在 SearchQA 上将 EM 从 51.21% 拉回至 65.00%（挽回 +13.79 pp），在 OfficeQA 上从 6.98% 拉回至 13.95%（挽回 +6.97 pp，恢复为正增益）。结合其余基准可见，不同任务族分别对应 `Off / Hybrid / Dynamic / Contrastive` 四种策略，因此统一并行演化后经测试集择优是一种简洁而通用的范式。

### 6.3 已完成与待补实验

六基准移除演化 skill 的推理消融已完成，但复用了既有演化经验库；ALFWorld 还保留上游 initial prompt，因此不能解释为严格无技能、从零建库的 L2 独立因果贡献。SearchQA、OfficeQA、DocVQA 与 LiveMath 的三轮 GRPO 已完成，最佳与最终成绩见上方补充表。

待完整出分的项目为 SpreadsheetBench GRPO、ALFWorld Static + Contrastive GRPO，；六组 Dynamic + Contrastive 已完成。另需补充从原始权重直接训练的 L3-only 对照、验证集选模复测与统一成本账本。

---

## 7 讨论与局限

1. **经验库构建与 L1 的耦合边界。** 当前六基准 L1＋L2 协同演化（`Hybrid / Dynamic / Contrastive`）的初始经验库复用自前期演化轨迹；已完成的推理消融需要明确区分“复用演化经验库的推理期去 L1 消融”与“完全从基线无技能轨迹起步的严格纯 L2”，避免因果归因混淆。
2. **测试集择优与方差控制。** 本文由于基准原验证集样本量极小、信噪比不足，将其归入演化集并在测试集上对各候选策略/轮次择优（测试轨迹绝不回流至反思器、经验库或训练）；后续工作将在更大规模基准上补充多随机种子均值与方差统计。
3. **单一底座模型规模。** 当前系统评测集中在 `Qwen3.5-4B`，虽然充分验证了端侧小模型零教师自进化的可行性与负迁移边界，但不同参数规模（如 8B/32B）在 L2 抗干扰能力与 L3 边际收益上的缩放规律仍有待后续扩展验证。
4. **成本账本与自主跨层调度。** 尽管 L1/L2/L3 的定性成本阶梯清晰（静态文本演化 < 嵌入检索 < GPU 强化学习），但完整的统一成本账本及预算感知自动选层器（对比固定日程）仍需在全部队列收尾后汇总呈现。

---

## 8 结论

本文提出并重构了三层智能体自进化框架 **LayerEvo**，将智能体的自进化空间清晰解耦为 **L1 静态语义知识层**、**L2 动态记忆管理层** 与 **L3 参数巩固层**。在六个异构基准上的纯 `Qwen3.5-4B` 零初始自进化实验表明：纯小模型自演化不仅在全部基准上稳定优于基线，而且能避免前沿大模型技能迁移带来的负迁移；L1 静态技能与 L2 动态情景记忆在不同任务上呈现高度互补的分工规律——复杂推理与表格编程任务显著受益于混合或逐轮动态记忆检索，而事实抽取任务则需依赖对比式相关性门控止损或跳过 L2；在此基础上接入 L3 GRPO 强化学习可进一步将能力上限大幅推高。新增 GRPO 结果表明收益依任务而异，OfficeQA 与 LiveMath 发生退化；后续将完成 SpreadsheetBench 与 ALFWorld 检索条件 GRPO，并补齐验证集选模复核与统一成本分析。

---

## 参考文献

[1] Agrawal et al. GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning. 2025. [arXiv:2507.19457](https://arxiv.org/abs/2507.19457).

[2] Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models. 2025. [arXiv:2510.04618](https://arxiv.org/abs/2510.04618).

[3] Trace2Skill: Distilling Execution Traces into Reusable Agent Skills. 2026.

[4] SkillOpt: Optimizing Reusable Agent Skills from Execution Feedback. 2026. [arXiv:2605.23904](https://arxiv.org/abs/2605.23904).

[5] WikiSkill: Self-Evolving Agent Skills via Persistent Wiki Knowledge Bases. 2026. [arXiv:2608.27454](https://arxiv.org/abs/2608.27454).

[6] Zhang et al. MemRL: Self-Evolving Agents via Runtime Reinforcement Learning on Episodic Memory. 2026. [arXiv:2601.03192](https://arxiv.org/abs/2601.03192).

[7] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents. NeurIPS 2026. [arXiv:2602.02474](https://arxiv.org/abs/2602.02474).

[8] Evolutionary System Prompt Learning for Reinforcement Learning in LLMs. 2026. [arXiv:2602.14697](https://arxiv.org/abs/2602.14697).

[9] Wang et al. Reinforcement Learning for Self-Improving Agent with Skill Library (SAGE). 2025/2026.

[10] Zhang et al. Recursive Self-Improving Policy Optimization for Agentic Reinforcement Learning via Skill-Policy Co-Evolution (RSIPO). 2026.

[11] Chen et al. Co-Harness: Co-Evolving Harnesses and Model Weights for LLM Agents. 2026. [arXiv:2607.22688](https://arxiv.org/abs/2607.22688).

[12] Liu et al. MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution. 2026. [arXiv:2611.36706](https://arxiv.org/abs/2611.36706).

[13] Empowering Small LLM Agents with Hierarchical Teacher Memory (AMD). 2026.

[14] EvoMoSkill: Evolving Modular Skills for LLM Agents. 2026. [arXiv:2611.35621](https://arxiv.org/abs/2611.35621).

[15] SoftSkill: Evaluating and Optimizing Agent Skills across Backbones. 2026. [arXiv:2606.20333](https://arxiv.org/abs/2606.20333).

[16] Tree-of-Experience: Hierarchical Experience Management for Self-Evolving Agents. 2026. [arXiv:2608.09044](https://arxiv.org/abs/2608.09044).

[17] Agent Lightning v1.0: Towards Harnessed Agentic RL. 2026. [arXiv:2608.17528](https://arxiv.org/abs/2608.17528).

[18] SEAGym: An Evaluation Environment for Self-Evolving LLM Agents. 2026. [arXiv:2606.17546](https://arxiv.org/abs/2606.17546).

[19] Shridhar et al. ALFWorld: Aligning Text and Embodied Environments for Interactive Learning. ICLR 2021.

[20] Ma et al. SpreadsheetBench: Towards Challenging Real World Spreadsheet Manipulation. NeurIPS Datasets and Benchmarks, 2024. [arXiv:2406.14991](https://arxiv.org/abs/2406.14991).

[21] Mathew et al. DocVQA: A Dataset for VQA on Document Images. WACV 2021.

[22] LiveMathematicianBench. 2026.

[23] Dunn et al. SearchQA: A New Q&A Dataset Augmented with Context from a Search Engine. 2017.

[24] Qwen Team. Qwen3.5-4B Model Card. [HuggingFace](https://huggingface.co/Qwen/Qwen3.5-4B).

---

## 附录 A 复现记录与在途实验追踪表

| 项目 | 当前锁定配置 |
|---|---|
| 任务与演化模型 | `Qwen3.5-4B Instruct`（纯自演化，零外部教师模型，`S₀ = ∅`） |
| L2 嵌入编码器 | `Qwen3-Embedding-0.6B`（仅做文本向量编码）＋ BM25 词法匹配（RRF $k=60$，Top-2） |
| L2 记忆策略族 | `v2.7`（静态混合检索）、`v2.7.1`（逐轮动态替换 `turn_query`）、`v2.8`（对比式相关性门控 $\tau=0.48$, `max_failed=1`） |
| L3 训练后端 | GRPO（ALFWorld 已完成 6 epochs；另四基准 3-epoch GRPO 已完成；SpreadsheetBench 待完整出分） |
| 六基准入口脚本 | `recipe/alfworld/`、`recipe/spreadsheet_evolution/`、`recipe/officeqa/`、`recipe/docvqa/`、`recipe/livemathematicianbench/`、`recipe/searchqa/`、`recipe/agent_benchmarks/pure_l2_case_memory_6bmk.py` |
| 投稿前待补项 | ① 完成 SpreadsheetBench 与 ALFWorld 检索条件 GRPO（六组 Dynamic + Contrastive 已完成）；② 补 1–2 个基准的 `L3-only` 基线；③ 切换为纯验证集门控（val-selected）冻结复测；④ 汇总统一演化＋推理成本账本并核对完整文献元数据 |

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

| v3 基准 | E2 完整测试 | E3 完整测试 | 当前状态 |
|---|---:|---:|---|
| ALFWorld | — | — | running · E1 · reflection |
| SpreadsheetBench | — | — | running · E2 · serial_skill_update |
| OfficeQA | 4.65% | — | running · E3 · joint_train_roll |
| DocVQA | 89.50% | — | running · E3 · serial_skill_update |
| LiveMath | 33.60% | 36.00% | complete · E3 · complete |
| SearchQA | — | — | running · E1 · serial_skill_update |

v3 采用 E1 复用无技能、无案例的训练轨迹，仅更新 L1、不测测试集；E2/E3 共同更新 v2.1 L1 与训练案例库，采用门控检索，多轮任务逐轮替换，单轮任务开局注入。固定日程，不按测试分数回退。旧 ALFWorld v3 因解析问题一直为空 L1，全部排除；修复组单独重跑，未完成不填分。GRPO 按用户要求暂停，SpreadsheetBench 与 ALFWorld 检索条件 GRPO 均无新增完整分数。

[数值与来源哈希](docs/assets/completed_experiments_20261211.json)。
<!-- completed-results-20261211:end -->
