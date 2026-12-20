# 给 BoWen 的补充任务：六基准 No-Skill 纯 RL 对照

日期：2026-12-16。请 BoWen 的 agent 在 BoWen 自己机器实施、验收并完成六组实验。本文件是新增实验任务，尚未产生实验成绩；保留既有实验、日志和检查点，按机器资源排队运行。

主算法见 [v4 任务书](BOWEN_V4_FINAL_ALGORITHM_TASK_20261214.md)。本次补充 **No-Skill GRPO（纯 RL）**：从同一原始 Qwen3.5-4B 开始，关闭 L1 和 L2，连续训练三个完整 GRPO epoch；每轮用同一检查点评估独立验证集 Avg@8 和完整测试集，最后只按验证集选最优检查点，并将该轮已有的测试成绩作为最终成绩。

机器可读任务定义：[pure_rl_baseline_20261216.json](../configs/v4/pure_rl_baseline_20261216.json)。它是任务与预算清单，agent 仍须实现、验证本机训练入口，不能直接当作 `recipe.verl.prepare` 的单个 job 配置。

## 一、独立划分和同等 RL 预算

沿用 v4 的确切 ID 文件 `configs/v4/splits/{benchmark}.json`。本文“演化集”即独立 `val`，用于每轮 RL 后的评估与择优；梯度、训练奖励和 rollout prompts 只来自 `train`，不能把 val 并入训练。

| 基准 | train | val／演化集 | test | 每题每轮 rollout | RL 轮数 | 训练 episode 总数 | global prompt batch=1 时更新数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALFWorld | 39 | 18 | 134 | 8 | 3 | 936 | 117 |
| SpreadsheetBench | 80 | 40 | 280 | 8 | 3 | 1,920 | 240 |
| OfficeQA | 50 | 24 | 172 | 8 | 3 | 1,200 | 150 |
| DocVQA | 107 | 53 | 374 | 8 | 3 | 2,568 | 321 |
| LiveMathematicianBench | 35 | 17 | 125 | 8 | 3 | 840 | 105 |
| SearchQA | 400 | 200 | 1,400 | 8 | 3 | 9,600 | 1,200 |
| 合计 | 711 | 352 | 2,485 | 8 | 3 | **17,064** | **2,133** |

本次“同等预算”指与对应 v4 **最后三轮 GRPO 阶段**匹配 train IDs、三个 epoch、每题8条 episode、有效 optimizer 更新数及每条轨迹的上下文／动作／环境步数上限。No-Skill 的 prompt 较短，实际 token 数、FLOPs 和墙钟时间不必相等，必须如实报告。v4 的 C0、联合演化、分裂及探索性测试成本单独列账；不能据此声称两种完整方法总计算成本完全相同，也不擅自增加纯 RL 轮数。

默认 global `train_batch_size=1`，每步一个任务的8条 episode 共同完成一次更新。若对应 v4 正式组已采用其他 global batch，先在 `budget_reference.json` 固定双方相同的有效 batch、梯度累积、每轮任务覆盖及 optimizer 更新次数，并据此记录实际步数；表中更新数专指 batch=1。允许调整物理 microbatch、GPU 并行和 offload，不允许掉尾批、少训任务或改变有效更新预算。

每基准 **3 次完整 val Avg@8、3 次完整 test**，六组共 18 次 val 和 18 次 test。每轮 val 每题独立采样 8 次，汇总未四舍五入的主指标均值（DocVQA 用 mean ANLS，其余用各自原生 accuracy）。每轮 test 每题生成 1 次。六组合计 8,448 条验证集轨迹和 7,455 条测试集轨迹。R0 可单独做 val 功能检查，且不参与最终择优或正式 test。

## 二、No-Skill 的严格定义

训练、val、test 三阶段都使用同一纯 RL 提示词策略：

1. **L1 关闭**：不生成、检索或注入 evolved skill，不加载 Top-3、v1.7、v2.x、v3、v4 的 skill；不反思、不做 L1 演化。
2. **L2 关闭**：不加载经验／案例库或索引，不注入成功卡、失败警示、静态案例、动态检索结果；不做记忆读写，不调用 embedding。无需为纯 RL 部署 embedding。
3. **初始权重一致**：原始 Qwen3.5-4B，`initial_adapter=null`，新建 LoRA；禁止从任意已有 RL、SFT、Top-3 或 v4 检查点热启动。记录模型 revision／文件 hash，与对应 v4 原始模型一致。
4. 保留基准原有的公开系统协议、工具 schema、原生任务输入、图像、工作文件、可用命令、文档语料以及当前 episode 的历史动作和环境反馈。正常工具检索任务文档属于环境能力；本条不允许读取其他任务的经验 bank。

**特别检查 ALFWorld 的初始 SkillOpt 文本。** `fixed_skills=""` 本身不足以保证 No-Skill，因为 `grpo_adapter.runtime_prompt` 默认可能拼入初始 skill。应显式使用 `omit_initial_skill=true`，并以 `system_prompt(include_initial_skill=False)` 构建基础提示词；`runtime_system_prompt` 若覆盖默认值，也必须确认没有初始／演化 skill。`skills` 为空、`skill_entries=[]`，案例路径／索引为空，固定检索案例为空。

从实际模型请求和训练 token 上审计上述条件，不能仅展示配置为 false。不能伪造空字符串 skill 或假 bank 去绕过 v4 主流程的非空 L1／L2 校验；纯 RL 需要独立入口或明确的独立模式。本次对照关闭 L1/L2，不改变主算法必须正确注入 L2 的要求。

## 三、三轮连续 GRPO 与 val 择优

为每个基准建立独立目录：`runs/bowen_noskill_grpo_val3_20261216/{benchmark}/`，使用 `noskill_pure_rl` 标识，避免与 Top-3 或主算法结果混淆。

1. 冻结划分、基础提示词、模型、奖励函数、有效训练配置、seed 和预算；保存 `config.json`、`splits.json`、`budget_reference.json`、`prompt_audit.json`。`budget_reference.json` 指向对应 v4 组的实际配置并逐项比较。
2. 从原始权重连续训练 R1，完整覆盖全部 train 任务，每题采样8条完整 episode。保存可恢复检查点，包括 LoRA、optimizer、scheduler、RNG 与数据游标。
3. 冻结 R1，用同一 No-Skill 检查点评估完整 val Avg@8 和完整 test。分别保存到 `rl/epoch01/val/` 和 `rl/epoch01/test/`，记录逐题逐样本原始输出、未四舍五入的主指标、完成数、基础设施错误数、评估 seed 和 adapter hash。
4. 从 R1 权重与 optimizer 状态继续 R2，再从 R2 连续进入 R3。每轮保存检查点，分别评估 val Avg@8 和完整 test，并写入对应轮次目录。
5. **val 降分仍继续训练，不回退、不淘汰、不分裂、不早停。** 学习率调度按完整三轮总更新数连续推进，不能在每轮重置 optimizer、scheduler 或 warmup。
6. 三轮完成后，只在 R1／R2／R3 中按未四舍五入的验证集 Avg@8 择优。同分选较早轮次。将选中轮次、验证分数、checkpoint 和 adapter hash 写入 `selected_rl.json`。
7. 核对选中轮次的 test 记录与 `selected_rl.json` 中的检查点和 adapter hash 一致，直接引用该轮已有的完整 test 结果作为最终成绩。三轮 test 分数只用于报告，检查点选择、续训决策、seed、提示词及超参数均不得参考 test。

不能复用旧脚本的“57 个 ALFWorld train＋val 任务”“6 轮 RL”或“按 test 选最优”流程。ALFWorld 使用 39 题训练，每轮评估完整的 18 题 val 和 134 题 test。其余五组也沿用固定划分。

基础设施错误在同一 checkpoint、同一选择和固定评估配置下恢复缺失题，不能当作模型答错或重新挑模型的机会。断点恢复不重复增加训练轮次／更新数；重复启动须识别已完成记录。

## 四、训练与评估必须匹配对应 v4

使用 **VERL V1／FSDP2＋vLLM**，不能悄悄切换为另一套训练算法。默认配方与现有 v4 一致：LoRA r=16、alpha=32、all-linear、排除视觉模块，GRPO 每题8条 episode，lr=1e-6，KL系数0.02，cosine 调度，warmup比例0，seed=42。对照所用 tokenizer、chat template、thinking 设置、训练任务顺序／shuffle 及评估 seed 策略与对应 v4 一致，写入有效配置。

温度、top-p、top-k、presence penalty、总上下文、单次动作 token、环境轮数、停止条件、截断规则、工具协议及奖励函数，逐项沿用对应基准的 v4 配置。ALFWorld 本地参考为 context=32,768、每动作最多4,096 token、最多50轮，temperature=1、top-p=1、top-k=40、presence penalty=2，原生成功奖励。不要把这一基准的参数自动套给其他五组；SpreadsheetBench、OfficeQA 保留各自30、40轮工具预算。

**多轮训练覆盖整段 episode 的全部动作。** 即使没有 L2，也保留每次动作生成时的真实上下文 token、动作 token、行为 logprob、策略版本和分段 mask；任务输入、系统协议、图像 token、工具反馈不计入动作损失。GRPO advantage 仍按8条完整 episode 的最终奖励计算，再作用到各自动作；不能把每个动作误算成一条独立 episode，或只训练最后一步来提速。

多轮任务沿用 v4 的逐动作分段及历史窗口／裁剪规则，只关闭 skill 和案例的填充。准备配置保持 `segmented_action_training=true`，为 rollout 增加真正无检索的分支；不要通过关闭分段训练落回预算不同的旧路径。ALFWorld 的4,096 token 是**单次动作**上限，不能误设为整条 episode 的所有动作总上限；每题仍遵守同样的50轮预算。其他基准同样逐项区分单动作、上下文和 episode 总预算。

同一组8条均成功或均失败时，advantage 可以为0；如实保留采样、奖励及 native update 记录，不追加采样来凑成功，不制造非零梯度。首次功能验收另用 train-only 的混合奖励组验证一次真实更新；smoke 权重不进入正式训练。

| 基准 | val 择优／最终 test 主指标 | 保持的原生输入与评测 |
|---|---|---|
| ALFWorld | native success accuracy | 官方环境、公开命令，无专家计划／初始 SkillOpt skill |
| SpreadsheetBench | 原生工作簿评测 accuracy | 原始工作簿、工具和单元格／输出文件评分协议 |
| OfficeQA | normalized EM accuracy | 原有文档工具、语料与答案规范化 |
| DocVQA | **mean ANLS** | 原始图像、图文请求及连续 ANLS 训练奖励 |
| LiveMathematicianBench | 原生 accuracy | 原题输入和原有数学答案判定 |
| SearchQA | SQuAD EM accuracy | 原生输入上下文及答案规范化 |

val/test 标签仅供评测器计算指标；禁止拼进模型输入、反思、经验库或训练奖励数据。DocVQA 不能改为纯文本或用 hard accuracy 代替 ANLS 选优。

## 五、给 agent 的实现入口与验收

先查看以下实现及对应 v4 机器配置，复用原生环境、评分器、checkpoint、导出和 vLLM 部署逻辑，再增加独立纯 RL 入口：

- `recipe/verl/prepare.py`、`recipe/verl/agent_loop.py`、`recipe/verl/native_segments.py`：原生训练、完整动作分组和 token 对齐。
- `recipe/alfworld/grpo_adapter.py`：ALFWorld 基础环境与 `runtime_prompt`。必须处理其初始 skill 默认行为。
- `recipe/verl/dynamic_episode.py`：参考逐动作上下文／行为概率记录方式；纯 RL 路径不执行其中的案例检索。
- `recipe/agent_benchmarks/v4_alfworld_verl.py`：参考连续三轮、每轮 val、最终 checkpoint 选择、导出与加载。它当前绑定已选 L1/L2，不能不改就当作 No-Skill 启动器。
- `scripts/bowen_8gpu/run_single_node_grpo.sh`：参考本机多卡 launcher；旧 Top-3 的训练划分、轮数和 test 选择不适用于本任务。
- [性能优化说明](V4_VERL_TRAINING_PERFORMANCE_20261216.md)：允许沿用已验证的输出层／microbatch 优化，记录实际启用条件，保持损失与有效预算。

先完成每基准小规模 train-only smoke：原生环境可运行，动作与全部训练 token 对齐，无 L1／L2 注入，至少有一次真实更新，adapter 可导出并重新加载，val 评估成功，恢复不重复训练。证明真实请求没有 skill／case，纯 RL 不依赖 embedding 服务。正式实验重新从原始权重和新 optimizer 开始。

BoWen agent 自行完成六基准所需适配，不把“入口未实现”写成已完成实验；不覆盖已有 v4 运行。多卡参数按本机调度并固定有效训练预算，DocVQA 保持图文后端。

## 六、回传文件与完成标准

每基准回传配置、模型与划分 hash、提示词审计、每轮采样统计和全部动作训练审计、三个 checkpoint／adapter 的 hash、optimizer／scheduler 连续性证据、三份完整 val Avg@8 与三份完整 test 的 summary 及逐题逐样本结果、`selected_rl.json` 和选中轮次的 test 结果路径。说明模型 token 数、rollout 数、更新数、GPU小时、总耗时、基础设施恢复记录及真实的零梯度组。

汇总表固定六行：基准、train／val／test 数、三个 RL 轮各自的 val Avg@8、完整 test 主指标及基础设施错误数、选中轮次和对应的最终 test 主指标、训练 episode 数、optimizer 更新数、对应 v4 预算配置路径。只填写实际得到的数据；未完成写明阶段。可并列展示已有 v4 的 val-selected 最终结果和差值，但不从 test 成绩重新选轮次。

完成标准：六组均完成三个连续 train epoch、三次完整 val Avg@8 和三次完整 test。每组仅按 val Avg@8 选出一个检查点，并复用其 test 结果作为最终成绩。全部正式评估基础设施错误为 0，L1／L2 始终关闭，预算与对应 v4 可核验。提交本机实现代码和结果索引到 BoWen 分支，提供 commit、启动命令、文件清单和 hash 校验表；大权重可独立传递，但必须给出可复核位置与 hash。
