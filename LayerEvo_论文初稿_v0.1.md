# LayerEvo: A Plug-and-Play Framework for Hierarchical Agent Self-Evolution

## LayerEvo 即插即用的层级式智能体自进化框架

作者：[待填写]  
单位：[待填写]  
版本：中文论文初稿 v0.1，实验结果更新于 2026 年 10 月 12 日

> 稿件状态：本文报告 SpreadsheetBench 的 L1/L2 规则演化、L3 LoRA-SFT 及 Trace2Skill 适配复现结果。结果表标明历史与隔离输入协议，尚不构成统一预算下的严格消融。主动试探与前瞻式路径搜索仍是框架扩展方向。标题暂定，投稿前需完成名称查重与文献更新。

## 摘要

智能体的任务表现同时受模型、提示与执行流程影响。本文提出 LayerEvo 的层级干预表示，并以 SpreadsheetBench 的代码执行智能体为当前实验对象：先分析演化集上的基线轨迹，再从分析记录中分批采样，由模型生成可独立增删改的规则，经过宿主能力检查后累积为 L1 技能或 L2 执行策略。每个 epoch 的首个 batch 由模型选择修改层级，该 epoch 后续 batch 沿用所选层级；固定 L1、L1、L2、L2 顺序只作为消融设置。最终规则集冻结后才在留出任务上评估。本文给出任务划分、规则物化与评测口径，并报告 L1、L2、L3、L1＋L3 及 Trace2Skill 的探索性比较。在已完成的隔离输入对比中，一次 L3 和 L1＋一次 L3 均未超过对应的 L1 基线；不同历史协议之间的差异不作因果解释。主动试探和前瞻式路径搜索的收益尚不属于当前实验结论。

**关键词：** 智能体自进化；轨迹分析；规则合成；层级干预；SpreadsheetBench

## Abstract

Agent performance depends on model parameters, components, and execution structure. We describe LayerEvo as a hierarchy of intervention boundaries and study an L1/L2 rule-evolution workflow on a SpreadsheetBench code-execution agent. The workflow analyses baseline trajectories from the evolution split, samples batches of these analyses, and asks a model to synthesize independent rule edits. Host capability checks constrain the edits to executable L1 skills or L2 runtime policies. The model selects a layer in the first batch of each epoch; later batches retain that choice. A fixed L1, L1, L2, L2 schedule is an ablation. The final rules are frozen before held-out evaluation. We report exploratory comparisons of L1, L2, LoRA-SFT at L3, L1 plus L3, and a Trace2Skill reproduction, with evaluation protocols identified separately. In completed evaluations with isolated inputs, one L3 round and L1 plus one L3 round do not outperform the corresponding L1 baseline. Active probing and lookahead path search remain unverified extensions.

## 1 引言

基于大语言模型的智能体通过工具和环境交互完成任务。其表现不仅由模型决定，也受到工具接口、技能资源、执行流程和状态管理方式的影响。同一个模型可以在不同执行系统中表现出不同的效率与可靠性。智能体运行产生的轨迹同时记录了成功行为、失败模式和资源消耗，为自动改进这些系统提供了反馈。

近年来，研究者探索了多种利用反馈的改进方式。GEPA 从执行轨迹中反思并优化提示 [1]，ACE 通过增量更新上下文中的经验资源支持适应 [2]，AFlow 搜索代码表示的工作流 [3]，DGM 则在候选档案中演化智能体代码 [4]。进一步地，E-SPL 联合优化系统提示与模型参数 [5]，HarnessX 将 harness 演化与模型训练连接起来 [6]。这些工作表明，智能体具有多种可优化的干预对象，也提出了新的问题：面对一个具体智能体和任务分布，下一笔预算应投入哪类修改？

不同干预的价值具有状态依赖。一项工具说明修改可能以较低成本缓解接口误用，而长期状态丢失可能需要改变记忆机制；某些行为则需要通过参数训练获得更稳定的执行能力。这些情形不能由组件名称直接判定。例如，修改一条记忆内容与重设计记忆的写入检索机制具有不同的影响范围。即使作用于同一组对象，修改顺序也可能改变最终结果：先调整工具接口再训练模型，与先训练再改变接口，可能得到不同的行为适配和训练数据。

因此，层级式演化需要同时处理三个问题。首先，修改空间应当开放，能够容纳新增组件，又具有明确的干预边界。其次，新接入的智能体往往缺少可直接用于规划的经验，需要以有限样本建立初始能力与成本估计。最后，路径选择应考虑后续机会和完整搜索成本，而不仅比较当前一步的收益。固定的 L1→L2→L3 顺序可以作为启发式，但其有效性与适用条件需要检验。

为此，本文提出 LayerEvo 的层级干预表示，并先在 SpreadsheetBench 上实现轨迹分析与规则演化。当前实验把已评分基线轨迹逐条转为诊断；模型在每个 epoch 的首个 batch 选择层级，再在该层内合成、检查和累积 L1/L2 规则，最后冻结规则集进行留出评估。此外，独立训练桥已接入 L3 LoRA-SFT，用于比较只有 L3 与 L1＋L3 的效果；主动试探和前瞻式路径搜索仍属于后续扩展。

本文拟形成以下贡献：

1. **开放的层级干预表示。** 按照修改实际触及的边界组织局部组件、系统组织与模型参数操作，为不同宿主与新增组件提供一致的演化接口。
2. **轨迹驱动的规则演化实现。** 在 SpreadsheetBench 上逐条分析已评分轨迹，分批合成并检查可执行规则，由模型逐个 epoch 选择 L1 或 L2 修改。
3. **冻结评估与失败分析协议。** 将用于生成规则的任务与留出评估任务分开，比较模型选层、L1-only 和固定跨层日程，并分别记录规则落地失败与任务性能变化。

当前实验仍需补足独立演化重复和完整成本测量；本文不预设低层修改总是更有效，也不将模型逐 epoch 选层解释为具有前瞻的路径搜索。

## 2 相关工作

### 2.1 非参数智能体演化

GEPA 利用自然语言反思搜索提示配置 [1]，ACE 将经验组织为可持续更新的上下文资源 [2]。AFlow [3] 和 ADAS [7] 研究工作流或智能体设计的自动搜索；DGM 通过修改自身代码和维护候选档案探索后续改进 [4]。EvoAgentX 整合了多种 agent 与工作流优化算法 [8]。这些方法为局部与结构修改提供了可复用的内层优化器。

近期的 AHE 从可观测轨迹和组件证据出发演化 harness [9]；HarnessCompass 关注分组件优化、干预约束及泛化 [10]。HSI 使用 task harness、evolver 和 meta-evolver 的层级结构 [11]，其分层对象是不同自修改作用域。LayerEvo 的层级定义依据干预对象，研究重点是这些干预之间的预算分配与执行路径。本文需与上述近邻进行统一协议下的比较，而不能将分层、轨迹诊断或版本管理本身作为独有贡献。

### 2.2 参数更新与联合演化

E-SPL 将提示种群演化与模型参数更新结合 [5]。HarnessX 提供 harness 与模型演化机制 [6]。Agent Lightning 将 agent 执行与训练解耦，其 v1.0 进一步讨论真实 harness 参与训练时的样本处理与执行问题 [12]。这些工作说明，参数更新可以与外部系统改进结合。

LayerEvo 关注的决策问题是：在给定 agent 状态、训练数据和预算下，参数更新应当出现在何处，与哪些结构或组件修改配合，以及何时不值得启动。SFT、GRPO 和现有提示或工作流优化器均可作为宏动作实现，本文不提出新的底层梯度优化算法。

### 2.3 序列决策与多保真优化

Options 与半马尔可夫决策过程为持续时间不同的宏动作提供了形式化基础 [13]，预算约束决策研究则将成本限制显式纳入优化 [14]。UCT 提供了在有限前瞻中平衡探索与利用的树搜索方法 [15]。AFlow 已经将 MCTS 用于工作流搜索 [3]，因此树搜索自身不是本文的创新主张。

多保真贝叶斯优化通过不同成本的信息源近似昂贵目标 [16]；knowledge-gradient 方法利用评估反馈对后续决策的影响配置资源 [17]。低保真信息也可能具有误导性，其可靠性需要检验 [18]。LayerEvo 借鉴这些思想，将试探用于校准跨层干预及其后续价值。与单个配置优化相比，本文同时保留父版本、数据与历史信息，以表达操作顺序对终点的影响。

### 2.4 演化过程评测

SEAGym 将训练、验证、测试、回放和成本记录整合到自演化评测中 [19]。本文沿用对演化过程进行完整记录的原则，在当前实验中分别保存逐条诊断、批次编辑、拒绝原因与最终评估；更完整的成本账本仍待补齐。留出测试属于评测要求，不单独主张为新方法。

## 3 问题定义

### 3.1 智能体与干预层级

定义智能体为 A=(H,θ)，其中 θ 为任务模型参数，H=(C,G,Σ) 为执行系统。C 是开放的组件集合，G 表示组件之间的调用、协作和调度关系，Σ 表示任务内与跨任务状态的管理机制。提示、工具、skill、检索器和任务内验证器都是 C 的可能实例；外部评测器与任务环境独立于可修改对象。

我们定义三个操作集合：

| 层级 | 操作定义 | 实例 | 主要不变量 |
|---|---|---|---|
| L1 局部组件 | 修改组件的内容或受限实现 | 提示修订、工具说明、skill 更新、固定机制中的经验条目 | 模型参数与系统组织机制 |
| L2 系统组织 | 修改组件组织与状态管理 | 图结构、调度、记忆策略、角色和 agent 数量 | 模型参数、外部环境与评价规则 |
| L3 模型参数 | 修改可学习参数 | LoRA-SFT、GRPO | 一个训练阶段内的 harness 定义与初始状态 |

层级属于修改操作，而非永久属于某种组件。一项复合修改按其实际触及的边界登记，并记录全部修改面；混合操作还需说明内部顺序。层级编号不意味着严格的成本或效果大小关系。可用动作由宿主能力和资源可行性决定，低层优先只作为可以消融的搜索先验。

### 3.2 演化路径与策略

一次实现路径为

\[
p=(A_0,a_0,A_1,a_1,\ldots,A_T),
\]

其中 a_t 包含具体修改与资源配置。一般情况下，不假定两个操作可交换，即 T_a(T_b(A))=T_b(T_a(A)) 未必成立。由于提案、环境与训练含有随机性，相同层级序列可能对应不同版本与终点。因此，我们求解根据反馈行动的策略 π，而最终路径是该策略一次运行的结果。

演化可以从已有版本分支。最终返回版本的祖先链与完整搜索过程不同：未入选候选和已放弃分支仍消耗资源。我们以完整搜索成本约束方法，而非仅计算最终路径成本。

### 3.3 搜索状态与目标

在扩展的路径规划形式中，搜索状态 X_t 包含版本档案 V_t、执行证据与训练数据 E_t、当前规则或配置版本，以及对未知效果与成本的估计。剩余预算记为 b_t。版本保存必要的模型、组件、状态和依赖信息；可恢复训练还需声明优化器与随机状态的处理方式。SpreadsheetBench 当前实现采用累积规则表及批次历史表示状态。

规划模型中的宏动作包括候选生成与修改、试探、补充评测和停止，其执行产生新证据、新版本和实际成本 c_t。我们将持续时间不同的动作建模为预算扩充状态上的 SMDP。当前 SpreadsheetBench 实验由模型逐个 epoch 选择层级，并在固定数量的 batch 内合成和物化规则；它不求解这一完整决策模型。

主目标为

\[
\max_{\pi}\mathbb E[J(A_{\mathrm{returned}}^{\pi})],
\quad C_{\mathrm{search}}(\pi)\le B,
\quad C_{\mathrm{serve}}(A_{\mathrm{returned}}^{\pi})\le C_{\max}.
\tag{1}
\]

J 是未来任务分布上的效用。扩展规划器只应使用演化数据估计它，最终测试不参与规划。成本应包含轨迹分析、候选生成、失败候选、环境交互、代理计算与评估；当前 SpreadsheetBench 脚本尚未提供满足式（1）的统一硬预算账本，因此式（1）是目标定义，不是对现有实验的资源保证。

在完整状态与转移已知的理想条件下，价值递推为

\[
V(X,b)=\max\left\{U_{\mathrm{stop}}(X),
\max_{a\in\mathcal A(X,b)}
\mathbb E[V(X',b-c)\mid X,a]\right\}.
\tag{2}
\]

U_stop 表示停止并返回当前版本的效用。真实转移未知，式（2）描述后续规划扩展的理想条件；当前逐个 epoch 选层的实验没有估计或优化这一递推。工程特征压缩可能遗漏历史信息，我们不假定其天然满足 Markov 性。

## 4 LayerEvo 方法

### 4.1 方法概览

图 1 展示当前 SpreadsheetBench 规则演化实例。轨迹诊断、层级选择和规则合成由模型完成；只有固定顺序消融通过脚本预先指定层级。最终测试在规则集冻结后运行。

```mermaid
flowchart TB
    A[基线 Agent 与演化集] --> B[执行并评分基线轨迹]
    B --> C[逐条轨迹诊断]
    C --> D[按种子抽取分析批次]
    D --> E[模型合成规则编辑]
    E --> F[宿主能力与格式检查]
    F --> G[累积 L1 技能或 L2 运行策略]
    G -->|下一 batch| D
    G --> H[冻结最终规则集]
    H --> I[留出任务评估]
```

默认流程在每个 epoch 的首个 batch 选择 L1 或 L2，并在该层进行至多三个 batch 的规则合成；下一 epoch 可以重新选层。每个 batch 从诊断池抽取最多 16 条记录。格式检查通过不代表任务分数提高。

### 4.2 演化集基线与轨迹画像

新接入的 agent 通常尚无足够运行数据。当前 SpreadsheetBench 实验在不修改 agent 的条件下，对 200 道演化任务运行基线，并读取官方评估结果。模型随后逐条分析这些轨迹的成功习惯或失败原因，形成可复用的诊断记录；这一阶段不训练任务模型。

200 道演化任务与 200 道留出任务按指令类型分层，再依任务标识的哈希顺序划分。逐条分析使用演化侧的完整基线轨迹；每次规则合成才从已有分析中按固定随机种子抽取一个小批次。现有实验未用重复 rollout 估计同题波动，也未拟合下面的显式后验。

初始画像记录组级质量区间、失败证据、执行步骤、工具调用成本与覆盖缺口。以 ω 表示未知能力与干预效果因素，冷启动构造初始信念

\[
\mathcal B_0(\omega)=p(\omega\mid D_0).
\tag{3}
\]

式（3）给出未来不确定性建模的目标。当前实验只保存逐条诊断、批次记录和规则历史；一类失败出现得频繁，并不能据此断定某层修改有效。

### 4.2.1 候选提案器

SpreadsheetBench 使用逐条诊断与批量合成两级提案。每条诊断保留任务标识、成败、失败类别、具体证据及可复用规则。每次合成从诊断池抽取最多 16 条，连同当前累积规则和先前批次历史交给模型，输出按规则 ID 定位的 `add`、`replace` 或 `remove` 编辑。宿主检查层级、算子族、规则内容和同批冲突，再将可执行编辑写入规则表。

L1 规则物化为提示中的技能文本或执行环境中的 Python 辅助模块；L2 规则物化为宿主可执行的运行策略，例如代码执行前的检查步骤。规则合成适配器开放 L1/L2；L3 由独立的数据构造、LoRA-SFT 与适配器部署流程执行。默认情况下，每个 epoch 的首个 batch 由模型选择层级，随后的 batch 沿用它；固定 L1、L1、L2、L2 日程仅在消融实验中由脚本指定。

### 4.3 小预算主动试探

本节至 §4.5 描述拟议的规划扩展；当前 SpreadsheetBench 结果不使用这些策略。

主动试探用于验证对修改效果的关键假设。一次试探 q 指定父版本、操作、资源上限、任务小批次和评估保真度。候选可来自任意可行层级，也可以是在同一层中区分两种修复方向。

对于候选与父版本，我们尽量使用相同任务和环境初始种子进行配对运行，记录效果差、资源成本与不确定性。补丁生成与试探评估采用演化池中分离的小批次；数据不足时使用分组交叉拟合，并降低对微小差异的信任程度。可复用的父版本运行记录无需重复执行，但实际发生的重跑照常计费。

低保真观测有两类。第一类减少同一候选的评估任务数，主要影响测量误差；第二类减少训练数据或训练步数，改变了候选本身。后者需要对训练轨迹与目标预算效果的关系建模，不能将短训练结果直接当作完整训练结果。不同保真度的排序可能反转，因此保留有限的追加验证机会。

### 4.4 根据决策价值分配试探预算

试探需要与直接演化竞争资源。定义 W(X,b) 为基于现有信息、不再插入额外专门试探时，直接规划后续演化所能获得的估计最佳终点效用。一次试探的净决策价值为

\[
\operatorname{VOI}_{\mathrm{net}}(q)=
\mathbb E_y[W(X^{q,y},b-c_q)]-W(X,b).
\tag{4}
\]

X^{q,y} 包含观测 y 后更新的能力估计、版本档案与数据。若成本随机，则对反馈和成本联合求期望，并使用资源上限保证预算可行。若试探产生了可复用候选，其实际价值通过档案更新计入，不再额外重复奖励。

式（4）将信息改善与预算机会成本放在相同目标尺度中。精确计算通常昂贵，第一版在有限候选路径上进行少量后验采样和浅层前瞻。更轻量的实现可以优先试探路径排名可能反转、区间重叠较大且测试成本较低的分支；该实现是近似启发式，需要单独消融。试探的目标是改善决策，不能只优化与路径选择无关的参数熵。

### 4.5 预算感知的跨层路径搜索

我们采用有限深度 MCTS 作为主算法候选，并使用 beam search 作为先行实现与基线。动作按层级、算子族和具体修改组织；候选生成器依据父版本证据给出有限数量的可执行提案。所有可行层级均有被探索的机会，低层优先仅影响初始化顺序或先验。

树节点包含搜索状态与剩余预算，而非仅表示某个层级。边表示一个宏动作。前瞻使用真实试验或状态条件化代理，代理输入包括父版本特征、失败分布、可用训练数据、操作类型和资源配置。缺少足够证据或具体候选内容时，规划器应请求试探或截断，不能仅根据层级标签预测精确终点。

一种基础选择规则为

\[
a^*=\arg\max_{a\in\mathcal A(X,b)}
\left[\widehat Q(X,a,b)+\kappa
\sqrt{\frac{\log(N(X)+1)}{N(X,a)+1}}\right].
\tag{5}
\]

Q 估计剩余预算下的终点价值。成本通过动作可行性与预算递推进入，不以当前一步的收益成本比代替长期价值。搜索访问次数仅用于规划探索，真实测量次数另外保存；大量代理模拟不能被解释为同等数量的真实证据。

规划器在一次真实反馈后重新规划，可以继续当前分支、恢复旧版本探索、追加试探或停止。跳层与回访都是可行操作，不要求走完三个层级。父版本、数据与成本记录确保不同路径可以被追踪。

### 4.6 规则历史与冻结评估

当前 SpreadsheetBench 实验保存每个 batch 的分析样本、模型编辑、机械拒绝原因与累积规则快照。格式和宿主能力检查只判断修改能否执行；通过检查的规则直接进入下一 batch 的起点。实验没有逐 batch 性能比较，也不维护经性能检验才可发布的版本。

全部 epoch 结束后，固定最终规则集，在留出的任务上执行基线与候选并计算任务级通过率。测试反馈只用于报告，不回写本次演化的规则。由此，最终版本反映最后一次规则快照，而非从多个候选中根据留出测试挑选出的最佳版本。后续路径搜索若保留分支，仍需记录全部分支及其开销，不能只报最终规则集的成本。

### 4.7 总体算法

**算法 1 SpreadsheetBench 轨迹分析与规则演化实例**

```text
输入：基线 agent A0，200 道演化任务 Devolve，留出任务 Dtest
      宿主能力 K，epoch 数 T，每个 batch 的分析记录数 m
      可选固定层级日程 L（仅用于消融）
输出：最终累积规则 R 与留出评估结果

1  在 Devolve 上运行 A0，保存已评分轨迹
2  对每条轨迹生成诊断记录，初始化空规则表 R 和批次历史 H
3  对 T 个 epoch 逐个迭代：
4      若提供 L，按日程锁定层级；否则暂不锁定
5      进行至多三个 batch：
6          以固定种子从诊断池抽取最多 m 条记录
7          将抽样诊断、R、H、宿主能力及已有层级约束交给模型
8          模型同时输出层级与规则编辑；若未锁定，则锁定其输出层级
9          拒绝不可执行、跨层或冲突的编辑，保留拒绝原因
10         将其余编辑应用到 R，保存规则快照及批次记录
11 冻结最终规则 R，物化 L1 技能与 L2 运行策略
12 在 Dtest 上分别执行基线与冻结候选，报告任务级差异
13 不将 Dtest 反馈回写本次演化
```

## 5 分析

### 5.1 受限路径集合上的误差分解

本文分析有限候选集合内的选择误差，不给出开放动作空间的全局最优保证。设 P 为固定、有限且满足预算约束的路径集合，J(p) 为其期望终点效用，Jhat(p) 为估计值。

**命题 1。** 若对所有 p∈P 有 |Jhat(p)−J(p)|≤ε，且算法输出 p_hat 满足

\[
\max_{p\in P}\widehat J(p)-\widehat J(\hat p)\le\delta,
\]

则对 p*=argmax_{p∈P}J(p)，有

\[
J(p^*)-J(\hat p)\le2\epsilon+\delta.
\tag{6}
\]

**证明。** 由一致误差条件和代理搜索误差，

\[
J(p^*)\le\widehat J(p^*)+\epsilon
\le\widehat J(\hat p)+\delta+\epsilon
\le J(\hat p)+\delta+2\epsilon.
\]

移项即得结论。□

该命题将效用估计误差与搜索误差分开，但属于基础分析。它不约束候选生成遗漏的路径，也不自动提供所需的一致误差界。冷启动与试探有望改善估计，路径前瞻有望改善搜索，但是否在固定预算下有效需由实验确认。

### 5.2 预算可行性与终止

若每个付费宏动作具有正的最低成本 c_min，且执行配额严格落实剩余预算，则付费动作数不超过 floor(B/c_min)。缓存读取、模拟展开等也需要独立计费或有限次数限制，以避免零费用循环。预算递推只保证资源约束，不保证算法找到最优结果。

### 5.3 初始采样与试探的权衡

更大的冷启动样本可以减少部分估计误差，同时占用实际演化预算。更积极的试探能够区分候选，却可能在相近或低收益方向上消耗资源。式（4）明确了这一机会成本。因此，冷启动和试探的评价应以最终质量及总成本为主，画像准确度只作为中间指标。存在不可靠低保真信息时，追加探测也可能降低效率 [18]。

## 6 系统设计

### 6.1 宿主适配协议

通用 LayerEvo 库定义了连接已有 agent 的宿主接口；下表是框架能力，不等于 SpreadsheetBench 适配器已经实现全部接口。当前实验证据来自 SpreadsheetBench 的脚本化轨迹、规则与运行策略路径。

| 接口 | 职责 |
|---|---|
| capabilities | 声明可修改层级、对象和资源约束 |
| snapshot | 导出完整可运行版本 |
| run | 在指定快照与任务初始状态下执行并记录轨迹 |
| validate_patch | 检查补丁边界、依赖与契约 |
| apply_to_snapshot | 从父版本构建隔离候选 |
| activate / restore | 原子切换与恢复完整版本 |

黑盒提示覆写只支持部分局部修改；开放工作流与状态 hook 才能支持相应 L2；开放权重和训练接口才支持 L3。即插即用不意味着零适配工作，也不意味着所有宿主具有相同修改能力。

### 6.2 核心数据对象

**EpisodeTrace** 是通用库的执行证据对象。SpreadsheetBench 当前实验直接读取其原生会话日志和评估 JSON，按任务 ID 生成逐条诊断记录。

**EvolutionPatch** 是通用库的补丁对象。SpreadsheetBench 实例使用按规则 ID 定位的编辑及 `rules.json` 累积规则表，不通过该对象驱动 batch。

**AgentBundle** 用于通用库的完整版本快照。SpreadsheetBench 实验的可运行版本由冻结的模型与推理配置、技能文本、辅助工具及 L2 策略文件共同确定；需保存这些产物和依赖版本以便复现。

**RuleLedger** 保存累积规则与各批次的采样、已应用编辑和拒绝原因。当前 SpreadsheetBench 脚本没有生成通用库的 `InitialProfile` 或 `ProbeResult`。

### 6.3 参数训练桥梁

SpreadsheetBench 已接入 L3 LoRA-SFT。本文表 1 的一次 L3 对比使用各组自身的成功轨迹，经环境验证后构造训练样本，并从原始 Qwen3.5-4B 训练适配器；只有 L3 时不附加 L1 规则，L1＋L3 时固定 #11 第一次 L1 的规则。模型输入与环境反馈作为条件，只对目标模型的生成 token 计算监督损失。后续纯教师完整轨迹与超参数搜索属于开发阶段实验，未完成的评测不纳入表 1。GRPO 尚未进入本节实证。

一次训练阶段内需固定工具、组织与记忆策略，保存采样和训练的版本信息，避免重分词、上下文截断与策略版本错配。当前训练与适配器推理已在 Qwen3.5-4B 上运行；表 1 中只有 L3 与 L1＋L3 分别使用 81 与 63 条训练样本，训练窗口分别为 6656 与 7168 token。这些差异需与 L1 的影响分开解释。

## 7 实验设置

### 7.1 研究问题

当前 SpreadsheetBench 实验回答以下问题：

- RQ1：逐条轨迹诊断和批量规则合成生成的 L1 技能，能否改善未参与演化的任务？
- RQ2：模型逐个 epoch 选择层级，与只开放 L1 或固定 L1、L1、L2、L2 日程相比产生什么变化？
- RQ3：同一规则演化协议对 Qwen3.5-4B 与 Qwen3-4B 是否表现一致？
- RQ4：规则被机械检查拒绝或虽然落地却降低测试表现的原因是什么？

本文补充比较只有 L3、L1＋L3 与 Trace2Skill ＋Error 的适配复现。主动试探和动态路径规划尚未进入本节实证。

### 7.2 模型、宿主与指标

主任务模型为 Qwen3.5-4B [20]，另以 Qwen3-4B 做初步敏感性比较。实验使用 SpreadsheetBench 的多轮 `react_exec` 代码执行智能体 [21]：每题最多五轮，模型生成 Python 代码，执行环境反馈结果，官方评估器根据输出工作簿打分。Qwen3.5-4B 的当前运行配置为每次模型调用最多 4096 输出 token、关闭思考模式；模型、执行环境与评分配置应在同一比较中固定。

| 评估口径 | 任务数 | 每题测试用例 | 指标 |
|---|---:|---:|---|
| SpreadsheetBench Verified 留出半区 | 200 | 1 | hard pass：该题通过 |
| 原始 912 题去掉演化半区 | 712 | 通常为 3，实际共 2131 个用例 | hard pass：题内全部用例通过；soft pass：通过的用例数 |

712 题集合包含上述 200 道 Verified 留出题，不是与其独立的第二份测试集。两种口径反映不同覆盖范围与评分粒度，不能把它们当成两次独立重复。Qwen3.5-4B 与 Qwen3-4B 的模型 revision、服务后端和数据快照仍需在正式复现表中锁定。

### 7.3 数据使用与演化流程

SpreadsheetBench Verified 的 400 道题按指令类型分层，并在层内依任务 ID 的哈希顺序划成 200 道演化题和 200 道留出题，**不另设验证集**。演化侧 200 道基线轨迹全部进入逐条诊断；每个 batch 从诊断池中按固定种子抽取最多 16 条，合成对累积规则表的编辑。候选层级受宿主能力声明约束：L1 可添加技能文本或辅助工具模块，L2 可添加声明式运行策略步骤。这里“不另设验证集”只指该规则演化协议；L3 的数据构造与后续超参数搜索使用独立脚本，不能概括为所有训练实验均无选模集。

主迭代流程不传 `--layer-schedule`：每个 epoch 的首个 batch 由模型选择层级，并锁定该 epoch 的其余 batch；下一 epoch 再根据当前规则和历史记录重新选择。固定 L1、L1、L2、L2 日程由显式参数指定，只用于对照。每个 epoch 至多三个 batch；可执行编辑直接累积进入下一 batch，不进行逐 batch 性能筛选。最终规则冻结后才在留出题上运行。已有多条探索性路径反复查看相同留出集，因此其后续结果应作为开发阶段证据；正式确认仍需要冻结方案后的新评估或独立重复。

### 7.4 对照与消融范围

当前对照设置包括静态基线、模型逐 epoch 选层、L1-only 规则演化和固定 L1、L1、L2、L2 日程。Qwen3-4B 的实验用于观察模型依赖性。不同路径的 epoch 数可能不同，不能直接视为相同成本比较；关于选层及 L2 的因果贡献，还需在相同模型、分析池、调用预算和有效规则条件下做配对消融。表 1 补充一次 L3、L1＋一次 L3 及 Trace2Skill ＋Error 对照；GEPA、ACE、AFlow 和前瞻规划器尚未完成本协议下的评测。

### 7.5 运行完整性与统计口径

每个任务使用同一官方评分程序。运行器检查会话日志是否覆盖全部指定任务，并在代码执行服务异常时修复或拒绝评分；不完整或受服务故障污染的运行不能当成智能体失败。比较问题级 hard pass 时使用同题配对结果；多用例 soft pass 需保留题内相关性。完整演化重复次数与统一成本账本仍待补足，因此结果表只报告观测计数，不给出跨演化 seed 的置信区间或相同预算优越性结论。2026 年 10 月 9 日的审计发现早期共享输入可能被生成程序改写，A 组历史数字保留这一完整性限制；后续评测使用只读原始数据及任务独立副本。

## 8 实验结果

本节将选定的 L1、L2、L3、L1＋L3 与最新 Trace2Skill 结果合并报告。所有行的任务模型均为 Qwen3.5-4B，但不同组的采样、训练与历史输入协议存在差异；该表用于描述已观测表现，不作为统一条件下的严格消融。

### 8.1 方法对比

**表 1 SpreadsheetBench 各方法的表现。** Vrf 为 200 题的题级通过数；Soft 为 2131 个测试用例的通过数；Hard 为 712 题中全部测试用例通过的题数。括号内为对应通过率，712 题包含 Vrf 200 题。

| 方法 | 评测协议 | Vrf /200 | Soft /2131 | Hard /712 |
|---|---|---:|---:|---:|
| 无演化基线 | A：历史 | 25（12.50%） | 233（10.93%） | 62（8.71%） |
| 只有 L1：冻结基线轨迹 | A：历史 | 28（14.00%） | 312（14.64%） | 87（12.22%） |
| 只有 L1：on-policy | A：历史 | 28（14.00%） | 272（12.76%） | 73（10.25%） |
| 只有 L2 | A：历史 | 7（3.50%） | 118（5.54%） | 24（3.37%） |
| 只有一次 L3 | B：隔离输入 | 14（7.00%） | 150（7.04%） | 37（5.20%） |
| L1＋一次 L3 | B：隔离输入 | 14（7.00%） | 184（8.63%） | 53（7.44%） |
| 无技能（统一评测基线） | C：统一环境，seed 41 | 23（11.50%） | 201（9.43%） | 52（7.30%） |
| Trace2Skill 原始人工 xlsx 技能 | C：统一环境，seed 41 | 12（6.00%） | 165（7.74%） | 48（6.74%） |
| Trace2Skill ＋Error 演化技能 | C：统一环境，seed 41 | 14（7.00%） | 126（5.91%） | 36（5.06%） |

**协议说明。** A 为历史 L1/L2 对照：L1/L2 演化温度显式设为 0.2，覆盖模型默认温度 1；其共享输入工作簿存在完整性限制。B 为隔离输入评测：温度 1、thinking 关闭；只有 L3 与 L1＋L3 分别使用各组自身的 81/63 条样本和 6656/7168 token 训练窗口。C 为 Trace2Skill 的 seed 41 统一协议复现：温度 1、top_p 1、thinking 关闭、最大输出 4096 token，首个文件最多五轮决策，生成程序用于其余测试用例；三行使用同一原生 react_exec Python kernel 与官方评分器。C 组无技能基线为其对应参考，不能与 A 组历史基线混用。仅 seed 41 完成，不报告跨 seed 的均值或方差。

**结果分析。** A 组冻结轨迹的 L1 在历史测量中达到 312/2131 Soft 与 87/712 Hard，高于 on-policy L1 的 272/2131 与 73/712；只有 L2 的测量值较低，但输入完整性和有效规则差异限制了因果解释。B 组只有一次 L3 为 150/2131 Soft 与 37/712 Hard，L1＋一次 L3 为 184/2131 与 53/712；后者的 Soft 与 Hard 较高，但两组训练数据量和窗口不同，不能将差异完全归因于 L1。C 组 Trace2Skill ＋Error 相比原始技能，Vrf 从 12 增至 14，但 Soft 从 165 降至 126、Hard 从 48 降至 36，三项均低于对应无技能基线。该结果仅描述本次 Qwen3.5-4B 适配复现，不能等同于 Trace2Skill 原论文成绩。

各组结果不能直接支持演化方法的跨协议优越性，也不能将 Vrf 与包含它的 712 题口径视为独立重复。后续纯教师超参数搜索已使用 Vrf 200 选模，需另报告未参与选模的 512 题；该搜索尚未全部完成，不纳入本表。

### 8.2 规则落地与失败分析

待报告各 epoch 的 L1/L2 提案数、机械拒绝数、实际生效规则数与具体拒绝原因。若某层没有可执行规则，其路径分数不能被解释为该层干预的效果。另选取成功与失败轨迹，检查规则是否对应真实任务错误，以及规则占用上下文或轮次预算的影响。

### 8.3 尚待检验的机制

主动试探的决策价值、前瞻式路径搜索、分支回访、L3 多轮稳定增益、完整搜索成本和跨宿主迁移不由上述测试直接验证。后续若研究这些机制，应保持任务集、模型、候选生成器及调用预算一致，并将规则落地失败与任务性能失败分别报告。

## 9 讨论与局限

LayerEvo 当前实验的效果取决于轨迹诊断、模型选层与合成规则的质量。自然语言诊断只能提出假设，格式检查也不能证明规则改善任务结果。规则直接累积而缺少逐轮性能筛选，因此无效规则可能进入最终配置；模型选层也可能把预算花在不可执行或低收益的方向。

同一留出任务用于多条探索性路径时，反复查看的结果不能当成一次事先冻结的确认性检验。712 题评估池还包含 Verified 留出 200 题，两个结果口径不独立。不同路径的轮数与实际模型调用成本需要匹配，才可将观测差异归因于层级顺序。受限路径集合的理论分析不能扩展为当前规则合成的全局最优保证。

即插即用受宿主能力约束。L2 提案是否符合宿主算子族及可执行步骤的约定，须与任务表现分开核查；“模型提出修改”不等于“宿主实际执行修改”。缺少结构 hook 的系统难以支持完整 L2；当前 SpreadsheetBench 的 L3 由独立训练桥接入，规则合成适配器与参数训练流程应分别描述。

主实验使用 Qwen3.5-4B，另以 Qwen3-4B 检查模型敏感性；无论观测结果如何，结论都不能直接推广到其他模型家族。规则合成所用模型及其调用成本必须与任务模型能力分开记录。环境或任务分布变化后，旧诊断与规则可能失效，需要重新收集证据。

当前稿件报告完成运行的观测计数，协议差异在表 1 中单独标明。独立演化重复、完整成本比较与有效 L2 修改后的评估仍需整理；动态规划等扩展的效果须在完成相应对照后再提出结论。

## 10 结论

本文给出 LayerEvo 的层级干预表示，并描述 SpreadsheetBench 上由模型逐 epoch 选层的 L1/L2 规则演化实例。当前协议明确区分逐条诊断、选层与批量编辑、宿主可执行性检查和冻结测试。已完成的隔离输入实验中，一次 L3 与 L1＋一次 L3 均未超过对应的 L1 基线；这一观察不证明参数更新普遍无效。后续仍需统一演化与训练预算、补足独立重复，并单独检验前瞻式路径搜索和主动试探。

## 参考文献

[1] Agrawal et al. GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning. 2025. [论文](https://arxiv.org/abs/2507.19457).

[2] Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models. 2025. [论文](https://arxiv.org/abs/2510.04618).

[3] Zhang et al. AFlow: Automating Agentic Workflow Generation. 2024. [论文](https://arxiv.org/abs/2410.10762).

[4] Zhang et al. Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents. 2025. [论文](https://arxiv.org/abs/2505.22954).

[5] Evolutionary System Prompt Learning for Reinforcement Learning in LLMs. 2026. [论文](https://arxiv.org/abs/2602.14697).

[6] Darwin Agent Team. HarnessX: A Composable, Adaptive, and Evolvable Agent Harness Foundry. Technical report, 2026. [报告](https://darwin-agent.github.io/HarnessX/).

[7] Automated Design of Agentic Systems. 2024. [论文](https://arxiv.org/abs/2408.08435).

[8] Wang et al. EvoAgentX: An Automated Framework for Evolving Agentic Workflows. 2025. [论文](https://arxiv.org/abs/2507.03616).

[9] Agentic Harness Engineering: Observability-Driven Automatic Evolution of Coding-Agent Harnesses. 2026. [论文](https://arxiv.org/abs/2604.25850).

[10] HarnessCompass: Guiding Automatic Harness Evolution toward Generalizable and Effective Agent Harnesses. 2026. [论文](https://arxiv.org/abs/2608.01918).

[11] Zhou. Hierarchical Self-Improvement: A Framework for Task-Specific Evolvable Agent Harnesses. 2026. [论文](https://arxiv.org/abs/2608.08466).

[12] Agent Lightning v1.0: Towards Harnessed Agentic RL. 2026. [论文](https://arxiv.org/abs/2608.17528).

[13] Sutton, Precup, and Singh. Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning. Artificial Intelligence, 1999. [论文](https://people.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/sutton%2Bal-1999.pdf).

[14] Carrara et al. Budgeted Reinforcement Learning in Continuous State Space. 2019. [论文](https://arxiv.org/abs/1903.01004).

[15] Kocsis and Szepesvári. Bandit Based Monte-Carlo Planning. ECML, 2006. [论文](https://aima.cs.berkeley.edu/~russell/classes/cs294/s11/readings/Kocsis%2BSzepesvari%3A2006.pdf).

[16] Kandasamy et al. Multi-fidelity Bayesian Optimisation with Continuous Approximations. ICML, 2017. [论文](https://proceedings.mlr.press/v70/kandasamy17a.html).

[17] Wu et al. Practical Multi-fidelity Bayesian Optimization for Hyperparameter Tuning. PMLR 115, 2020. [论文](https://proceedings.mlr.press/v115/wu20a.html).

[18] Mikkola et al. Multi-Fidelity Bayesian Optimization with Unreliable Information Sources. AISTATS, 2023. [论文](https://proceedings.mlr.press/v206/mikkola23a.html).

[19] SEAGym: An Evaluation Environment for Self-Evolving LLM Agents. 2026. [论文](https://arxiv.org/abs/2606.17546).

[20] Qwen Team. Qwen3.5-4B Model Card. [官方模型卡](https://huggingface.co/Qwen/Qwen3.5-4B).

[21] SpreadsheetBench: Towards Challenging Real World Spreadsheet Manipulation. NeurIPS Datasets and Benchmarks, 2024. [论文](https://arxiv.org/abs/2406.14991).

## 附录 A 复现记录模板

| 项目 | 内容 |
|---|---|
| 模型与 revision | 主实验 Qwen3.5-4B；敏感性实验 Qwen3-4B；revision 待填写 |
| 候选来源、提案模型与 revision | 200 道演化题的逐条诊断与每轮最多 16 条分析的批量合成；提案模型 revision 待填写 |
| 推理引擎与版本 | 待填写 |
| L3 训练 | 一次 LoRA-SFT：只有 L3 为 81 条样本、6656 token；L1＋L3 为 63 条样本、7168 token；各组自身轨迹，从原始 Qwen3.5-4B 训练 |
| GPU 与软件环境 | 待填写 |
| Benchmark commit 与数据 hash | SpreadsheetBench Verified 400 与原始 912；具体 commit/hash 待填写 |
| 数据分组与泄漏检查 | Verified 200 演化 / 200 留出；712 题包含留出侧 200 题 |
| 资源用量 | 模型调用、token、执行环境与评估成本待汇总 |
| 层级与批次配置 | 主流程：模型逐 epoch 选层、每个 epoch ≤3 个 batch；固定 L1、L1、L2、L2 仅作消融；每个 batch 最多 16 条分析 |
| 随机 seed 与重复次数 | 固定跨层脚本 seed-base=6000；独立演化重复次数待补 |
| 代码仓库与复现入口 | `scripts/analyze_trajectories_spreadsheetbench.py`、`scripts/run_spreadsheetbench_agent.sh`；具体运行标签待填写 |

## 附录 B 投稿前待完成事项

1. 完成修正 L2 接口后的冻结评估，核对运行完整性与可执行规则数。
2. 锁定模型、数据快照、模型选层协议及消融日程，并进行独立完整演化重复。
3. 汇总模型与环境成本，在相同预算下比较 L1-only 与有效 L2 路径。
4. 如需主张主动试探或动态路径搜索，先实现并完成相应消融；否则进一步收窄标题与贡献表述。
5. 核对近邻代码版本、完整作者信息、文献元数据及会议格式，转换为目标投稿模板。
