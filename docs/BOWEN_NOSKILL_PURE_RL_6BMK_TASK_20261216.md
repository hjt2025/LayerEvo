# 给 BoWen 的补充任务：六基准 v5 No-Skill 纯 RL 对照

日期：2026-12-16。请 BoWen 的 agent 在 BoWen 自己机器实施、验收并完成六组实验。本文件是新增实验任务，尚未产生实验成绩；保留既有实验、日志和检查点，按机器资源排队运行。

主算法见 [v5 六基准任务书](BOWEN_V5_SIX_BENCHMARK_TASK_20261217.md)。本次补充 **No-Skill GRPO（纯 RL）**：从同一原始 Qwen3.5-4B 开始，关闭 L1 和 L2，连续训练三个完整 GRPO epoch；每轮用同一检查点评估独立验证集 Avg@8 和完整测试集，最后只按验证集选最优检查点，并报告选中轮次的单采样测试成绩及完整测试集 Avg@8。

机器可读任务定义：[protocol_noskill_rl.json](../configs/v5/protocol_noskill_rl.json)（已与 `configs/v5/protocol_v5.json` 自动单测对齐，可直接配合 `origin/dev` 提交 `bb695f5e` 中 `recipe/verl/v5_adapter.py` 与 `recipe/agent_benchmarks/v5_backend.py` 的 `l2_timing="off"` 入口使用；它是任务与预算清单，不能直接当作 `recipe.verl.v5_prepare` 的单个 job 配置）。

> **2026-12-21 复核更新**：此前回传的 `LayerEvo_NoSkill_PureRL_Six_Benchmark_results_20261221.tar.gz` 实际按旧 v4 参数执行（`32,768` 上下文、`prompt_batch=8`、分段动作 GRPO、`val @1`、无 `final test Avg@8`、未披露干净解码字段、无逐题明细与 SHA-256），**不满足本任务书验收标准**。请基于最新 `origin/dev` 按本任务书重跑，建议优先级：`spreadsheetbench → docvqa → livemathematicianbench → alfworld → officeqa → searchqa`。

## 一、独立划分和同等 RL 预算

沿用 v5 引用的固定划分文件 `configs/v4/splits/{benchmark}.json`。本文“演化集”即独立 `val`，用于每轮 RL 后的评估与择优；梯度、训练奖励和 rollout prompts 只来自 `train`，不能把 val 并入训练。

| 基准 | train | val／演化集 | test | 每题每轮 rollout | RL 轮数 | 训练 episode 总数 | global prompt batch=1 时计划训练步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALFWorld | 39 | 18 | 134 | 8 | 3 | 936 | 117 |
| SpreadsheetBench | 80 | 40 | 280 | 8 | 3 | 1,920 | 240 |
| OfficeQA | 50 | 24 | 172 | 8 | 3 | 1,200 | 150 |
| DocVQA | 107 | 53 | 374 | 8 | 3 | 2,568 | 321 |
| LiveMathematicianBench | 35 | 17 | 125 | 8 | 3 | 840 | 105 |
| SearchQA | 400 | 200 | 1,400 | 8 | 3 | 9,600 | 1,200 |
| 合计 | 711 | 352 | 2,485 | 8 | 3 | **17,064** | **2,133** |

本次“同等预算”指与对应 v5 **最后三轮 GRPO 阶段**匹配 train IDs、三个 epoch、每题8条 episode、计划训练步数及每条轨迹的上下文／动作／环境步数上限。No-Skill 的 prompt 较短，实际 token 数、FLOPs 和墙钟时间不必相等，必须如实报告。v5 的 C0、联合演化、分裂及消融评估成本单独列账；不能据此声称两种完整方法总计算成本完全相同，也不擅自增加纯 RL 轮数。

默认 global `train_batch_size=1`，每个计划训练步消耗一个任务的 8 条 episode。无有效优势的步按 v5 规则跳过更新。若对应 v5 正式组已采用其他 global batch，先在 `budget_reference.json` 固定双方相同的有效 batch、梯度累积、每轮任务覆盖及计划训练步数，并据此记录实际步数；表中计划步数专指 batch=1。允许调整物理 microbatch、GPU 并行和 offload，不允许掉尾批、少训任务或改变计划步数预算。

每基准 **3 次完整 val Avg@8、3 次完整 test**，六组共 18 次 val 和 18 次 test。每轮 val 每题独立采样 8 次，汇总未四舍五入的主指标均值（DocVQA 用 mean ANLS，其余用各自原生 accuracy）。每轮 test 每题生成 1 次。六组合计 8,448 条验证集轨迹和 7,455 条逐轮测试集轨迹。最终检查点补测另计，每基准一次完整 test Avg@8，六组合计 19,880 条轨迹。R0 可单独做 val 功能检查，且不参与最终择优或正式 test。

## 二、No-Skill 的严格定义

训练、val、test 三阶段都使用同一纯 RL 提示词策略：

1. **L1 关闭**：不生成、检索或注入 evolved skill，不加载 Top-3、v1.7、v2.x、v3、v4、v5 的 skill；不反思、不做 L1 演化。
2. **L2 关闭**：不加载经验／案例库或索引，不注入成功卡、失败警示、静态案例、动态检索结果；不做记忆读写，不调用 embedding。无需为纯 RL 部署 embedding。
3. **初始权重一致**：原始 Qwen3.5-4B，`initial_adapter=null`，新建 LoRA；禁止从任意已有 RL、SFT、Top-3 或 v5 检查点热启动。记录模型 revision／文件 hash，与对应 v5 原始模型一致。
4. 保留基准原有的公开系统协议、工具 schema、原生任务输入、图像、工作文件、可用命令、文档语料以及当前 episode 的历史动作和环境反馈。正常工具检索任务文档属于环境能力；本条不允许读取其他任务的经验 bank。

**特别检查 ALFWorld 的初始 SkillOpt 文本。** `fixed_skills=""` 本身不足以保证 No-Skill，因为 `grpo_adapter.runtime_prompt` 默认可能拼入初始 skill。应显式使用 `omit_initial_skill=true`，并以 `system_prompt(include_initial_skill=False)` 构建基础提示词；`runtime_system_prompt` 若覆盖默认值，也必须确认没有初始／演化 skill。`skills` 为空、`skill_entries=[]`，案例路径／索引为空，固定检索案例为空。

从实际模型请求和训练 token 上审计上述条件，不能仅展示配置为 false。不能伪造空字符串 skill 或假 bank 去绕过 v5 主流程的非空 L1／L2 校验；纯 RL 需要独立入口或明确的独立模式。本次对照关闭 L1/L2，不改变主算法必须正确注入 L2 的要求。

## 三、三轮连续 GRPO 与 val 择优

为每个基准建立独立目录：`runs/bowen_v5_noskill_grpo_val3_20261216/{benchmark}/`，使用 `noskill_pure_rl` 标识，避免与 Top-3 或主算法结果混淆。

1. 冻结划分、基础提示词、模型、奖励函数、有效训练配置、seed 和预算；保存 `config.json`、`splits.json`、`budget_reference.json`、`prompt_audit.json`。`budget_reference.json` 指向对应 v5 组的实际配置并逐项比较。
2. 从原始权重连续训练 R1，完整覆盖全部 train 任务，每题采样8条完整 episode。保存可恢复检查点，包括 LoRA、optimizer、scheduler、RNG 与数据游标。
3. 冻结 R1，用同一 No-Skill 检查点评估完整 val Avg@8 和完整 test。分别保存到 `rl/epoch01/val/` 和 `rl/epoch01/test/`，记录逐题逐样本原始输出、未四舍五入的主指标、完成数、基础设施错误数、评估 seed 和 adapter hash。
4. 从 R1 权重与 optimizer 状态继续 R2，再从 R2 连续进入 R3。每轮保存检查点，分别评估 val Avg@8 和完整 test，并写入对应轮次目录。
5. **val 降分仍继续训练，不回退、不淘汰、不分裂、不早停。** 学习率调度按完整三轮总更新数连续推进，不能在每轮重置 optimizer、scheduler 或 warmup。
6. 三轮完成后，只在 R1／R2／R3 中按未四舍五入的验证集 Avg@8 择优。同分选较早轮次。将选中轮次、验证分数、checkpoint 和 adapter hash 写入 `selected_rl.json`。
7. 核对选中轮次的 test 记录与 `selected_rl.json` 中的检查点和 adapter hash 一致，直接引用该轮已有的完整单采样 test 结果。随后用同一冻结检查点，在完整 test 上每题采样 8 次，按原生主指标取均值，单独保存到 `test_avg8/final/`。只对选中的最终检查点补测 test Avg@8。所有 test 分数只用于报告，检查点选择、续训决策、seed、提示词及超参数均不得参考 test。

不能复用旧脚本的“57 个 ALFWorld train＋val 任务”“6 轮 RL”或“按 test 选最优”流程。ALFWorld 使用 39 题训练，每轮评估完整的 18 题 val 和 134 题 test。其余五组也沿用固定划分。

基础设施错误在同一 checkpoint、同一选择和固定评估配置下恢复缺失题，不能当作模型答错或重新挑模型的机会。断点恢复不重复增加训练轮次／更新数；重复启动须识别已完成记录。

## 四、v5 训练与评估配方

使用 **VERL V1／FSDP2＋vLLM＋FlashAttention 2**，从第 0 步启用 FA2。沿用 v5 的 LoRA r=16、alpha=32、all-linear、排除视觉模块，lr=1e-6，KL 系数 0.02，cosine 调度，warmup 比例 0，seed=42。tokenizer、chat template、训练任务顺序和评估 seed 策略与对应 v5 配置一致。解码统一为 temperature=1.0、top-p=1.0、presence penalty=0、关闭 top-k（VERL/vLLM 为 -1）、关闭 thinking。

六个基准均使用 **49,152 token** 上下文。按 v5 原生适配器保留单次动作和环境预算：ALFWorld 为 50 轮、每动作 4,096 token，SpreadsheetBench 为 30 轮、每动作 4,096 token，OfficeQA 为 40 轮、每动作 16,384 token，DocVQA、LiveMathematicianBench、SearchQA 为单轮、最多 16,384 token。保留对应 v5 的停止条件、上下文预留、截断规则、工具协议、原生奖励和评测器。

**每条完整 episode 使用一个训练序列**，启用 `whole_trajectory_training=true`，按 v5 的整轨迹上下文与动作预算执行。保存真实 action token、行为 logprob 和 response mask，只有模型生成的动作 token 计入损失。GRPO advantage 以同题的 8 条 episode 的终局奖励计算。损失按有效 episode 等权归一化，过滤零优势组，其策略损失与 KL 均为零。全零优势步跳过参数更新，如实报告计划训练步数、实际更新数与跳过步数。首次功能验收使用仅来自 train 的混合奖励组验证真实更新。验收权重不进入正式训练。

| 基准 | val 择优／最终 test 主指标 | 保持的原生输入与评测 |
|---|---|---|
| ALFWorld | native success accuracy | 官方环境、公开命令，无专家计划／初始 SkillOpt skill |
| SpreadsheetBench | 原生工作簿评测 accuracy | 官方 `PROMPT_NO_DF_RCT_FORMAT`（必须保留 `### instruction_type` 与两类交互说明，禁混入 `module.PROTOCOL`）、49,152 上下文、`local_backend._parse_sheet_name` 引号/末尾空格修复与 LibreOffice 公式重算；开跑前须 1 步 smoke 核验 `tok/ep` 正常 |
| OfficeQA | normalized EM accuracy | 原有文档工具、语料与答案规范化 |
| DocVQA | **mean ANLS** | 原始图像、图文请求及连续 ANLS 训练奖励 |
| LiveMathematicianBench | 原生 accuracy | 原题输入和原有数学答案判定 |
| SearchQA | SQuAD EM accuracy | 原生输入上下文及答案规范化 |

val/test 标签仅供评测器计算指标；禁止拼进模型输入、反思、经验库或训练奖励数据。DocVQA 不能改为纯文本或用 hard accuracy 代替 ANLS 选优。

## 五、给 agent 的实现入口与验收

先查看以下实现及对应 v5 机器配置，复用原生环境、评分器、checkpoint、导出和 vLLM 部署逻辑，再增加独立纯 RL 入口：

- `recipe/verl/v5_prepare.py`、`recipe/verl/v5_agent_loop.py`、`recipe/verl/episode.py` 和 `recipe/verl/v5_episode_loss.py`：复用 v5 整轨迹训练、动作 token 对齐、episode 等权和零优势过滤。
- `recipe/verl/v5_adapter.py`、`recipe/alfworld/grpo_adapter.py`：复用原生环境与评分器，纯 RL 入口用基础提示词并关闭 SkillOpt 和案例注入。
- `recipe/agent_benchmarks/v5_backend.py`、`recipe/agent_benchmarks/v5_phase.py`、`recipe/verl/run_v5_single_node.sh`：复用检查点、adapter 导出、训练和只读评估机制。实现独立 No-Skill 入口，纯 RL 的择优池仅包含 R1、R2、R3。

先完成每基准小规模 train-only smoke：原生环境可运行，动作与全部训练 token 对齐，无 L1／L2 注入，至少有一次真实更新，adapter 可导出并重新加载，val 评估成功，恢复不重复训练。证明真实请求没有 skill／case，纯 RL 不依赖 embedding 服务。正式实验重新从原始权重和新 optimizer 开始。

BoWen agent 自行完成六基准所需适配，不把“入口未实现”写成已完成实验；保留已有实验目录与结果。多卡参数按本机调度并固定有效训练预算，DocVQA 保持图文后端。

## 六、回传文件与完成标准

每基准回传配置、模型与划分 hash、提示词审计、每轮采样统计和全部动作训练审计、三个 checkpoint／adapter 的 hash、optimizer／scheduler 连续性证据、三份完整 val Avg@8 与三份完整 test 的 summary 及逐题逐样本结果、`selected_rl.json` 、选中轮次的单采样 test 路径和最终 test Avg@8 的 summary、逐题逐样本结果及 adapter hash。说明模型 token 数、rollout 数、更新数、GPU小时、总耗时、基础设施恢复记录及真实的零梯度组。

汇总表固定六行：基准、train／val／test 数、三个 RL 轮各自的 val Avg@8、完整 test 主指标及基础设施错误数、选中轮次和对应的最终单采样 test 与 test Avg@8、训练 episode 数、optimizer 更新数、对应 v5 预算配置路径。只填写实际得到的数据；未完成写明阶段。可并列展示对应 v5 主算法的 val-selected 最终结果和差值，但不从 test 成绩重新选轮次。

完成标准：六组均完成三个连续 train epoch、三次完整 val Avg@8 和三次完整 test。每组仅按 val Avg@8 选出一个检查点，复用其单采样 test 结果，并完成一次最终 test Avg@8。全部正式评估基础设施错误为 0，L1／L2 始终关闭，预算与对应 v5 可核验。提交本机实现代码和结果索引到 BoWen 分支，提供 commit、启动命令、文件清单和 hash 校验表；大权重可独立传递，但必须给出可复核位置与 hash。
