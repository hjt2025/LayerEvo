# 给 BoWen 的 v4 最终算法任务书

日期：2026-12-14。用户已确认本任务的分裂、选优与 RL 逻辑。

**请 BoWen 的 agent 按本任务实施并在 BoWen 自己的机器上运行六个基准。** v4 基于修复后的 v3，把独立验证集（本文称“演化集”，即 `val`）从训练中分离，并加入遇降分裂与验证选优。完整算法为 **L1＋L2 演化 → 演化集选优 → 三轮 GRPO → 演化集选优 → 测试**。第一次 L1＋L2 测试仅用于探索性对照；第二次测试才是完整 v4 算法结果。

这是新的主算法任务定义，不是旧 Top-3 冻结版本的补跑。历史任务书中的 train＋val 训练、逐 epoch 测 test、Static 回退许可均不适用于 v4。旧实验和当前运行中的实验予以保留，不覆盖结果，不为部署本任务擅自中断它们。

## 交付内容与当前完成程度

- 本任务书：`docs/BOWEN_V4_FINAL_ALGORITHM_TASK_20261214.md`。
- 确切划分：`configs/v4/splits/{benchmark}.json`，不是仅按比例重抽样。
- 机器可读协议和 SHA-256：`configs/v4/protocol_20261214.json`。
- 流程控制代码：`recipe/agent_benchmarks/v4.py`，已经实现三层遇降分裂、val 选优、连续三轮 RL、两次 test、固定请求与断点恢复。
- CPU 单元验证：`tests/unit/test_v4_protocol.py`，覆盖分裂、回退父节点、RL 降分后继续、独立划分、禁止静态降级等。
- 最新 v3 逻辑参考快照：`artifacts/v4_reference_20261214/`。其中 `v3.py`、`isolated_l1.py`、`case_retrieval.py`、`case_memory.py`、`skill_contract.py` 只作为迁移参考，不能直接当作 v4 启动器。

**BoWen 的 agent 还须实现本机执行 backend、动态 GRPO 上下文对齐及实际 rollout 验收。** 当前交付的是算法控制器和训练任务定义，没有声称六基准已运行、动态 RL 已验收或成绩已产出。旧 `run_4bmk_top3_l3_3ep.py` 不能直接冒充 v4 backend。

## 一、固定 train／val／test

| 基准标识 | train：学习、建库、RL | val：演化集，仅评估选优 | test：只测两个选中版本 |
|---|---:|---:|---:|
| `alfworld` | 39 | 18 | 134 |
| `spreadsheetbench` | 80 | 40 | 280 |
| `officeqa` | 50 | 24 | 172 |
| `docvqa` | 107 | 53 | 374 |
| `livemathematicianbench` | 35 | 17 | 125 |
| `searchqa` | 400 | 200 | 1,400 |

以随任务提交的 ID 文件为唯一标准，三组互斥。所有采样训练、反思、L1 更新、案例库、索引、GRPO prompts 和奖励训练数据，只允许来自 `train`。每轮训练每题采样 8 次，val/test 每题评估一次。

val 可以返回用于分裂和选优的汇总标量；其答案、错误解释、轨迹和检索上下文不得进入反思、skill、案例库或梯度。评估期间关闭学习与记忆写入，固定完整候选状态。val/test 查询仅使用其公开输入与当轮可见环境反馈，不把标准答案放进检索 query。

旧 v3、Top-3 skill 和经验库曾使用 train＋val，**不能直接复用为 v4 的 skill／案例库／RL 权重**，也不能只删去案例库里的 val 卡片而继续用混入 val 的 skill。必须以无 skill、无 L2、无已训练 adapter 的 Qwen3.5-4B 重新得到 train-only 的冷启动状态。

允许复用符合条件的旧无 skill、无 L2 原始轨迹，但必须：逐条验证原始策略为空、只筛出确切 train ID、每题 8 条完整无基础设施错误轨迹、重新计算 summary，并重新做全部反思、L1 与建库。不得复用旧 train＋val 的汇总反思或已有演化结果。若证据不齐，重新采样；不要拿混合旧结果填空。

## 二、冷启动 C0

1. 仅对 train 做 8 次／题无 skill、无 L2 的原始采样，或按上节严格复用。
2. 沿用修复版 v3 的 v2.1 L1 逻辑：隔离成功／失败反思，正式 L1 更新使用成功证据；失败经验可以形成明确标注的 L2 pitfall，不将未验证修复写成强制规则。
3. 冷启动只更新 L1，不使用 L2 辅助冷启动采样；之后允许从这些 train 轨迹建立初始 L2，以供下一轮联合迭代。
4. 冻结并保存 C0 的 L1、经验库、案例、索引及 hash；在 val 上评估 C0 的 L1＋L2，作为第一层分裂的父分数。**不测 test**。

保留 v3 已修复的实现：ALFWorld 原生动作解析、非空 L1 检查；OfficeQA 的真实工具反馈检查、环境契约、outline 覆盖修复，以及跳过 L1 更新时保留已合并的训练经验。不能重新引入“L1 为空仍完成”“工具读取错误被当成成功证据”等问题。

## 三、最多三层 L1＋L2 联合演化

联合轮命名 J1／J2／J3，与冷启动 C0 分开，共最多 1＋3 个串行深度。

每个活跃分支的一层操作：使用该分支的父 L1＋L2 对 train 新采样，完成本层 L1 和 L2 更新，冻结候选，再在完整 val 上评估。比较候选与其**直接来源父版本**的未四舍五入主指标，不与全局最佳值混用。

- 候选 val 不下降：仅从该候选继续下一层；平分不分裂。
- 候选 val 下降，且本层为 J1 或 J2：同时保留两条后继路径。
  - **撤销本次更新、重新演化**：恢复完整父状态，包括 L1、经验库、案例、索引、查询／检索配置与未训练权重；换一个独立采样种子，在下一层预算内重新演化。
  - **保留本次更新、继续演化**：保留下降的候选，从它继续下一层。
- 本层为 J3：评估后结束，**不再分裂、不重试出 J4**。

分裂不会重置深度。每条路径最多三次联合演化；全部分支均下降时，联合候选数量上限为 **1＋2＋4＝7**，无下降时为 3。不增加未经约定的 beam 裁剪、早停或同层无限重试。API、embedding、环境错误的恢复不算新的算法候选，也不能被当成 val 降分来分裂。

父状态只读；两个分支使用独立目录、案例库与采样种子，不能共享可变 memory 文件，不能把被撤销分支的新经验合并进另一分支。复用相同父版本的只读案例向量缓存可以，但缓存键应包含模型、文本及索引版本。恢复 checkpoint 时必须同时恢复对应的 skill／库／索引。

搜索结束后，从全部 J1／J2／J3 已完成候选中按 val 主指标选择一个最佳 **L1＋L2**；C0 只用于父基准，不参与此候选池。相同分数时优先较早联合层，再按稳定节点 ID 排序。先写 `selected_l1_l2.json` 并冻结 hash，再测一次完整 test。

**这是每基准第一次 test，只作探索性的 L1＋L2 对照。** test 成绩不得改变选择、触发补跑、调整门控、改变 RL 初始版本，或进入 RL 奖励。

## 四、完整算法：连续三轮 RL，再用 val 选优

以选中的 L1＋L2 及原始 Qwen3.5-4B 权重开始 GRPO：

1. 固定选中 L1 文本和 train-only 案例库／索引；在 train 上连续训练 R1、R2、R3，共三个完整 epoch。
2. 每轮后保存完整可恢复 checkpoint（权重／LoRA、optimizer、scheduler、RNG、数据进度），冻结该 checkpoint，在相同 val 上评估。
3. val 下降也**不淘汰、不回滚、不分裂**，下一轮必须从刚完成轮的权重与 optimizer 状态继续；禁止恢复历史最优后接着训。
4. RL 期间不再更新 L1 或案例库。动态 L2 的“动态”指按当前反馈重检／替换上下文，库内容仍固定。
5. 三轮完成后仅在 R1／R2／R3 中按 val 主指标选最优，平分优先较早 RL 轮；R0 不进入这一选择池。冻结 `selected_rl.json`，加载对应 adapter 和同一 L1／L2 后再测一次完整 test。

**这是每基准第二次 test，作为完整 v4 算法结果。** 不逐 RL epoch 测 test，不从两个 test 成绩之间取最大值充当最终成绩。最终测试只属于 val 选中的 RL 检查点；它即使低于探索性 L1＋L2 测试，也保持原定义。

因此六基准各有两次正式 test，共 **12 次完整测试集评估**。基础设施导致的不完整评估在原选择上续跑缺失题，不算新增模型选择机会。

GRPO 沿用原配方：Qwen3.5-4B，LoRA r=16／alpha=32，8 rollouts／prompt，lr=1e-6，KL=0.02；硬件 batch、并发、offload 可按机器调整并记录。多轮任务覆盖完整动作序列，环境反馈、L1 和 L2 文本不计入策略 token loss。DocVQA 保留原始图像与连续 ANLS 奖励，不能退化为文本任务。

## 五、L2 必须按协议真实执行，禁止静态回退

v4 继承 v3 的 **Contrastive＋相关性门控 L2**，阈值 `min_semantic=0.48`；保持原 compact 成功卡＋pitfall 选择逻辑、同题排除规则。每个基准都使用 L1＋L2，不得训练时关掉记忆、只在评估时打开。

| 基准 | v4 注入时机 | 演化采样／val／test／RL 均须一致 |
|---|---|---|
| ALFWorld | **Dynamic** | 每次模型调用前，按任务与最新动作／反馈重检，替换当前案例上下文 |
| SpreadsheetBench | **Dynamic** | 同上，保留原 30 轮工具协议 |
| OfficeQA | **Dynamic** | 同上，保留原 40 轮工具协议 |
| DocVQA | **Static** | 单轮协议，生成前注入，保留图像 |
| LiveMath | **Static** | 单轮协议，生成前注入 |
| SearchQA | **Static** | 单轮协议，生成前注入 |

**算法是 Static 就执行 Static，是 Dynamic 就执行 Dynamic，不以同一标签掩盖实际降级。动态组不允许任何 Static fallback。** 旧 Top-3 的版本名称不决定 v4 的时机；这里的明确协议才是 v4 的约束。

如果动态接口、在线 embedding、训练上下文或 logprob 对齐不能满足要求，修复该执行器并保留任务为待运行／待恢复；不得用预计算首轮 lookup 代替后续在线检索、不得宣称已经完成。某轮相关性门控合法未命中时可以不注入卡片，但必须记录查询、分数与空结果；服务请求失败不能冒充“未命中”。

动态 GRPO 必须保留每次生成的真实上下文、动作 token、行为策略 logprob 与分段 loss mask。严禁采样时看到 A 案例，训练时用 B 案例重新拼 prompt 后沿用旧 logprob；禁止为避开问题偷偷改为只训最后一步。多轮 smoke 应包含反馈后第二次检索，验证对齐、无未来反馈泄露及实际模型输入。

## 六、BoWen 自行部署 Qwen3-Embedding-0.6B

模型固定为 **`Qwen/Qwen3-Embedding-0.6B`**。在 BoWen 自己机器部署，可以 CPU，不依赖我方机器、lab 的隧道或已失效云端。取得完整权重与 tokenizer/config，记录 revision 和文件 hash。不能用其他 embedding 模型、BM25-only 或零向量替代。

仓库已有 CPU 服务实现，可在独立进程使用：

```bash
# 在 BoWen checkout；将路径改为自己机器上的完整模型目录。
.venv/bin/python -m recipe.agent_benchmarks.embedding_server \
  --model /absolute/path/to/Qwen3-Embedding-0.6B --device cpu --port 28196
```

另一个终端设置检索 endpoint：

```bash
export LAYEREVO_EMBEDDING_ENDPOINT=http://127.0.0.1:28196/v1/embeddings
```

服务实现监听 localhost，POST 模型别名为 `qwen3-embedding-0.6b`；接口应返回非空、有限、维度一致的单位化向量。参考快照包含现用检索逻辑，保持 query instruction、归一化、tokenization、截断和检索方式一致。后端若需不同网络部署，应自行适配地址并记录，不改模型。

启动后实际调用 health 与 embeddings 做验证。CPU 服务需独立于 vLLM／GRPO 启停生命周期，导出 adapter 或切换训练／推理时不应误杀。先确认健康再开始建库或采样；请求失败暂停当前任务并修复，不跳过 L2、不记录为答错。静态组也要用该模型构建真实案例索引。

## 七、BoWen agent 的实现入口

`recipe/agent_benchmarks/v4.py` 是独立流程控制器，通过同步 Python backend `execute(request)` 调用本机训练／推理。请实现如 `recipe.agent_benchmarks.bowen_v4_backend` 的模块，完成以下接口：

| operation | 必须做的事 |
|---|---|
| `preflight` | 检查数据划分、原生评测环境、embedding、真实 L2 时机、动态 RL 上下文与 mask 对齐；给出 audit 路径 |
| `cold_start` | train-only 无 skill／无 L2 采样，重新反思与 L1 更新，生成供下一轮使用的 train-only L2 |
| `evolve` | 从 `parent_state` 独立演化一层，使用给定 seed 与 train IDs，返回完整新 L1／L2 状态 |
| `evaluate` | 只读 state，在给定 val 或 test IDs 上评估一次，禁止学习与写库 |
| `rl_epoch` | 从 `parent_state` 连续训练一个完整 epoch，保留 `frozen_l1_l2`，完整保存 optimizer 等状态 |

每次请求的 `workdir`、`request.json`、seed 固定。执行器须在返回前完成、导出、持久化，并支持中断后从同一目录恢复；不能再次调用就重复增加一轮训练。响应验证通过才写 `response.json`；基础设施错误应抛异常并留失败／恢复信息，不能返回成功伪记录。顶层输出目录固定协议并使用文件锁，同目录不得并发启动两个 controller。

所有学习操作仅消费请求中的 `train_ids`。协议里包含的 val/test ID 用于审计，绝不自动合并进训练。状态响应要求：`skills`、`skill_memory_path`、`l1_training_task_ids`、`bank_task_ids`、`l2_timing`、`embedding_model`、`skill_sha256`、`bank_sha256`、`index_sha256`；RL 另含 `adapter`、`rl_training_task_ids`。这些元数据必须由实际资产与执行记录计算，不能手填以通过检查；控制器的元数据检查不替代 rollout 验收。

`preflight` 必须返回：`ready=true`、`embedding_model="Qwen/Qwen3-Embedding-0.6B"`、正确 `l2_timing`、`static_fallback_allowed=false`、`train_only_verified=true`、`rl_context_alignment_verified=true`。只有完成实际检查才返回 true。

`evaluate` 返回 `state="complete"`、确切 `total`、`errors=0` 与 0～1 主指标：DocVQA 为 `mean_anls`，其他为 `accuracy`（SearchQA 代表 SQuAD EM，OfficeQA 为原 normalized EM）。不得用四舍五入的百分数字符串比较或把 DocVQA hard accuracy 当成 ANLS。环境／连接／服务错误不能当作普通答错；模型动作预算耗尽按原生协议评分并单独计数。

先准备协议（不训练）：

```bash
.venv/bin/python -m recipe.agent_benchmarks.v4 \
  --benchmark alfworld --output runs/v4_final_20261214/alfworld --prepare-only

.venv/bin/python -m pytest tests/unit/test_v4_protocol.py -q
```

**实现并验收 backend 后**，启动单基准：

```bash
.venv/bin/python -m recipe.agent_benchmarks.v4 \
  --benchmark alfworld --output runs/v4_final_20261214/alfworld \
  --backend recipe.agent_benchmarks.bowen_v4_backend
```

对表内其余五个标识分别运行，各自独立输出目录。不要直接运行参考快照 `v3.py`，它仍带旧 train＋val 流程与多次 test；旧 GRPO runner 也仍带不适用于 v4 的合并划分与静态路径。参考代码需要适配，不是通过更换版本字符串即可使用。

建议先通过动态多轮和静态多模态各一组 smoke，再按机器资源调度六基准。BoWen 可以自主完成 backend、CPU embedding 与环境修复；不需要等待本地 v3 排名，不复制旧 Top-3 的已训练 skill 当初始状态。并发调度需防止模型、adapter 和案例库串组。

## 八、结果回传与验收

每基准回传以下精简资产，完整权重和 optimizer 保留在 BoWen 自己机器：

1. 固定 ID 文件、协议、执行代码 commit／hash、模型 revision、环境与硬件／batch／seed 设置。
2. 冷启动 train-only 来源审计与 C0 val；所有分支的父节点、层数、seed、val 主指标、分裂决策和各自 skill／库／索引 hash。
3. `selected_l1_l2.json`、该选中版本完整可读 skill 与 train-only 案例库／索引，以及**探索性 L1＋L2 test**。
4. 三轮 RL 的 train metrics、完整 checkpoint 存放路径／hash、R1／R2／R3 val、连续 optimizer step 证据；`selected_rl.json` 与选中 adapter。
5. **完整 v4 test**、逐题原生分数、summary，以及两次 test 均为选定后才启动的时间／选择凭据。
6. 所有带 L2 阶段的实际模型输入审计；动态组包含反馈后检索 query、turn、命中 case IDs、门控分数、模型可见文本、索引 hash 和 loss／logprob 对齐证据。静态组保留首轮检索证据，多模态组保留图像输入证据。
7. 错误、重试与断点恢复记录。不得把未完成或基础设施错误混入正式成绩，不覆盖历史已完成实验。

最终汇总表每基准保留两项：**探索性 L1＋L2** 和 **完整 v4（L1＋L2＋GRPO）**，同时给出各自选择所依据的 val。六基准完整完成后再据实更新论文结果；本任务书不预设 v4 一定优于旧版本。


## 本地端到端验收后的执行代码补充

本补充仅由完整真实烟测验收通过后发布。新增 `v4_alfworld_pipeline.py`、`v4_alfworld_full.py` 和 `v4_segmented_grpo.py`：ALFWorld 的 rollout 每个动作前动态检索，分别保存真实 prompt IDs、采样动作 token、旧策略及参考策略 logprob；对全部动作段计算 GRPO 损失，不训练环境／案例文字、不只训练末轮。RL 在本地和 lab 两台机器同步 LoRA 梯度。

烟测为 4 train／2 val／2 test，三个 RL 更新各一个 train prompt、8 条完整轨迹；不是三个完整 train-set epoch，也不计论文成绩。正式 `--full` 使用 39／18／134、最多三层联合演化与三个完整 RL epoch（117 个 prompt 更新）。测试两次的用途与前文一致；RL 下降不回滚，最后按 val 选择并重载导出的 adapter。

实际执行器是 HF／PEFT 的逐动作段 GRPO，不是原单一前缀 VERL runner。动态上下文不改写旧采样前缀：每段使用自身的真实上下文，全部段共享该 episode 的组优势，梯度覆盖全部动作。默认 LoRA r16／alpha32、lr1e-6、KL0.02，按动作 token 平均损失。BoWen 应按自身机器适配设备与调度；pipeline 内的本机 SSH、路径及服务名是本地调度设置，不可原样用于 BoWen。通用算法控制器 `v4.py` 及上述语义仍为协议依据。

2026-12-15 全量长上下文修复：逐动作段执行器启用 CPU 激活卸载，按 64 个动作 token 分块计算完整词表 logprob，并在两台机器启用 `PYTORCH_ALLOC_CONF=expandable_segments:True`。这些措施保持 32768 上下文、4096 单步输出、全部动作 loss 和动态检索语义不变。验收须覆盖真实长轨迹及上下文预算上限的 forward/backward；小烟测通过不代表全量显存足够。独立 vLLM 推理副本必须在训练模型上卡前释放显存，CPU embedding 服务继续运行。

已完成的训练轨迹按配置、策略权重、task、seed 与文件 SHA 校验后复用，不为恢复重新抽取八条轨迹；旧轨迹缺少凭据时先核验并留恢复证据，不能按目录名猜测策略版本。组内奖励相同且策略仍精确等于初始参考策略时，优势与 KL 梯度均为零，可保留零梯度 optimizer／scheduler 步并记录 `zero_reference_group`，不得声称发生权重提升；策略已经变化后即便奖励相同，也必须计算 KL 梯度。每步检查点保留连续 optimizer 状态并记录显存峰值。

本地完整入口：`.venv/bin/python -m recipe.agent_benchmarks.v4_alfworld_pipeline --full`。该命令会管理本地与 lab 的 GPU 服务；BoWen 请接入自己的 backend 与设备入口，不调用我方 SSH 地址。禁止 Static fallback 的要求不变。
