# 给 BoWen 的 v5 六基准主算法任务书

日期：2026-12-17。本任务书依据 v4 六基准诊断结论制定，定义 **LayerEvo v5** 的正式协议、统一训练栈、代码入口与验收标准。

**请 BoWen 的 agent 先按本任务书在 BoWen 本机完成单元测试、`--prepare-only` 协议核验与全链路 smoke 验收，并在正式排期确认后运行全部六个基准。** 已有 v4 实验结果、检查点、日志和正在运行的任务一律保留，不得覆盖或中断。

---

## 与 v4 的核心升级对照

v5 针对 v4 六基准暴露的解码失真、验证方差、GRPO 长度偏置与零优势组回拉、训练引擎不统一、SpreadsheetBench 提示词退化、L1 契约防线缺口及 L2 噪声注入等根因，统一以下改动：

| 维度 | v4 现状 | v5 强制规范 | 对应模块 |
|---|---|---|---|
| **采样与解码** | `presence_penalty=2.0`、`top_k=40` | 全链路去掉 `presence_penalty=2.0`（设为 `0.0`）和 `top_k=40`（VERL/vLLM 设为 `top_k=-1`，OpenAI 请求移除 `top_k`），保持 `temperature=1.0`、`top_p=1.0`、`enable_thinking=False` | `v5.py`, `v5_phase.py`, `v5_l1.py`, `v5_agent_loop.py`, `v5_prepare.py` |
| **验证与最终择优** | `val` 每题 1 次采样；最终只从 R1–R3 选，排除 C0 与 L1 | 所有候选 `val` 改为 **`avg@8`**（每题 8 次采样）；最终择优从**除 `no_skill` 外的全部候选**（`RL`、`L1+L2` 含 C0 与 J1–J3、纯 `L1`）中选未四舍五入 `avg@8` 最高者，同分严格优先 **`RL > L1+L2 > L1`** | `v5.py`, `v5_phase.py`, `v5_alfworld_verl.py` |
| **RL 训练引擎** | BoWen 侧混用 HF/PEFT，本地侧 VERL | **明确禁止 HF/PEFT 训练**，六基准统一使用 **VERL V1 + FSDP2 + vLLM + FlashAttention 2**（从 optimizer step 0 启用 FA2） | `v5_prepare.py`, `v5_adapter.py`, `v5_agent_loop.py`, `v5_backend.py`, `flash_attention.py`, `run_v5_single_node.sh` |
| **GRPO 损失函数** | 全局 `token-mean`；零优势组仍施加 KL 回拉 | **按 episode 均权归一化**（每条活跃轨迹总权重严格相等，与长度无关）+ **过滤零优势组**（零方差组策略损失与 KL 损失均严格为 0，全零步跳过更新） | `recipe/verl/v5_episode_loss.py` |
| **L2 检索门控** | `min_semantic=0.48` | 六基准统一收紧至 **`min_semantic=0.6`**，train-only 冻结索引，严格 Static/Dynamic，禁止 Static fallback | `v5.py`, `v5_backend.py`, `v5_prepare.py`, `v5_adapter.py` |
| **SpreadsheetBench 执行** | 自定义提示词删掉 `instruction_type`、混入 `module.PROTOCOL`、缺 32K 裁剪 | 恢复官方 **`PROMPT_NO_DF_RCT_FORMAT`**（保留 `### instruction_type` 与两类交互说明）+ 每轮动态 L2 后执行 **48K 整轨迹上下文预算检查** | `v5_phase.py`, `v5_adapter.py`, `recipe/spreadsheet_evolution/local_backend.py` |
| **L1 进化防线** | 仅 OfficeQA 开 `repair_outline_coverage` 与 `REVIEW_POLICY`；`validate_against_contract` 未被调用；24K 上限 | **六基准全线开齐**：`repair_outline_coverage=True`、`l1_contract()` + `REVIEW_POLICY` + `skill_generalization`、反射与进化阶段**强制实际调用 `validate_against_contract`**，并收紧为**单条 `<= 1,200` 字符 / 总库 `<= 6,000` 字符** | `recipe/agent_benchmarks/v5_l1.py` |

---

## 已交付的代码与协议清单

本任务书随全套可验证 v5 代码一并提交至 `BoWen` 分支，原有 v4 文件保持原样：

- 任务书：`docs/BOWEN_V5_SIX_BENCHMARK_TASK_20261217.md`
- 变更总览：`docs/V5_PROTOCOL_AND_CHANGES.md`
- 机器可读协议：`configs/v5/protocol_v5.json`
- 确切划分：`configs/v4/splits/{benchmark}.json`
- 流程控制与执行入口：
  - `recipe/agent_benchmarks/v5.py`（v5 协议、遇降分裂、`avg@8` 校验、三层非空最终择优）
  - `recipe/agent_benchmarks/v5_l1.py`（六基准统一 L1 契约与长度防线、`V5StructuredReflector`、`v5_contract_audit.json`）
  - `recipe/agent_benchmarks/v5_phase.py`（干净解码 vLLM 客户端、恢复官方提示词与 48K 预算检查的 `spreadsheet_episode`、`avg@8` 评测）
  - `recipe/agent_benchmarks/v5_backend.py`（六基准统一后端：冷启动、联合演化、只读 `avg@8` 评估、VERL V1 三轮连续 RL 作业编排）
  - `recipe/agent_benchmarks/v5_run.py`（CLI 入口，支持 `--prepare-only`）
  - `recipe/agent_benchmarks/v5_alfworld_verl.py`（ALFWorld VERL V1 + `avg@8` 参考入口）
- VERL V1 + vLLM + FlashAttention 2 训练栈：
  - `recipe/verl/v5_episode_loss.py`（`worker_process_setup_hook`：episode 均权损失、零优势组过滤、step 0 启用 FA2）
  - `recipe/verl/v5_prepare.py`（生成 `train.yaml`、`agent_loop.yaml`、`environment.json`、`flash_attention_tuning.json` 与 `prepared.json`）
  - `recipe/verl/v5_adapter.py`、`recipe/verl/v5_agent_loop.py`（六基准统一环境与多轮动态 L2 / 多模态单轮 `LayerEvoV5AgentLoop`）
  - `recipe/verl/flash_attention.py`、`recipe/verl/run_v5_single_node.sh`（单机多卡推荐启动脚本）、`recipe/verl/run_v5_dual_job.sh`
- SpreadsheetBench 原生本地执行与官方提示词模板：
  - `recipe/spreadsheet_evolution/local_backend.py`、`recipe/spreadsheet_evolution/local_executor.py`
- CPU 单元测试：`tests/unit/test_v5_protocol.py`

**BoWen 的 agent 仍须完成本机环境对接、vLLM/embedding 端口配置与每基准真实 rollout + VERL 更新验收**，不得把静态代码检查或单元测试冒充本机端到端验收。

---

## 一、固定数据划分与 `avg@8` 评估预算

沿用 `configs/v4/splits/{benchmark}.json` 中的确切任务 ID，三组严格互斥。所有采样训练、反思、L1 更新、L2 案例库与索引、GRPO prompts 及奖励均只允许来自 `train`。

| 基准标识 | `train` | `val`（`avg@8`） | 单次 `val` 评测总轨迹数 | `test`（1 次/题） | L2 时机 | val/test 主指标 |
|---|---:|---:|---:|---:|---|---|
| `alfworld` | 39 | 18 | 144 | 134 | **Dynamic**（50 轮） | `accuracy` |
| `spreadsheetbench` | 80 | 40 | 320 | 280 | **Dynamic**（30 轮） | `accuracy` |
| `officeqa` | 50 | 24 | 192 | 172 | **Dynamic**（40 轮） | `accuracy`（normalized EM） |
| `docvqa` | 107 | 53 | 424 | 374 | **Static**（单轮多模态） | `mean_anls`（连续 ANLS） |
| `livemathematicianbench` | 35 | 17 | 136 | 125 | **Static**（单轮） | `accuracy` |
| `searchqa` | 400 | 200 | 1,600 | 1,400 | **Static**（单轮） | `accuracy`（SQuAD EM） |

核心纪律：

1. **严格重新冷启动，禁止复用旧 v3/v4 轨迹与记忆**：旧 v4 轨迹在 `presence_penalty=2.0`、`top_k=40` 下采样，且部分基准受旧提示词或未开 L1 合约防线污染，**严禁复用旧 v3/v4 的冷启动轨迹、skill、案例库或 RL adapter**。六个基准均须从原始 `Qwen3.5-4B`（无 skill、无 L2、无 adapter）在 v5 干净解码下重新完成 train-only 冷启动 C0。
2. **验证集严格只读**：`val` 每题采样 8 次，汇总为未四舍五入的 `avg@8` 标量（`passed / (len(val) * 8)`，DocVQA 为 `mean_anls`）。评估期间关闭学习与记忆写入；`val`/`test` 的答案、错误分析与轨迹不得进入反思、skill、案例库或梯度。
3. **基础设施错误零容忍**：`evaluate` 仅在 `state="complete"`、`errors=0` 且 `total == len(split_ids) * samples` 时才被 `v5.py` 接受。连接超时、vLLM 崩溃或 embedding 失败必须修复后在原候选上续跑缺失样本，禁止记为答错或触发分裂。

---

## 二、采样与解码清洗（全链路一致）

v4 诊断证实，`presence_penalty=2.0` + `top_k=40` 与 Qwen3.5 非思考模板冲突，会直接触发 ALFWorld 句中 `<|im_end|>` 截断和连续 `format_error` 雪崩，并在 VERL 训练中制造 `rollout_corr/kl = 0.135–0.181` 的行为/训练分布偏移。

v5 在 **冷启动采样、联合演化采样、`val`/`test` 评测、VERL/vLLM RL rollout、以及 L1 结构化反思** 五条路径上统一强制：

- `temperature = 1.0`
- `top_p = 1.0`
- `presence_penalty = 0.0`
- **移除 `top_k=40`**：OpenAI/vLLM HTTP 请求中不得传 `top_k`；VERL/vLLM 内部配置固定 `top_k = -1`
- `enable_thinking = False`（六基准保持关闭思考模式）

`V5CapturingClient`、`V5StructuredReflector`、`v5_agent_loop.clean_v5_sampling_params` 和 `v5_prepare.py` 均已在代码层硬编码上述约束；若 BoWen 侧增加任何自定义评测或并发封装，必须保留同等校验并把每次请求的完整参数写入 `generation_inputs/` 审计文件。

---

## 三、L1 六基准统一防线、冷启动 C0 与联合演化 J1–J3

### 1. 六基准统一 L1 防线（`recipe/agent_benchmarks/v5_l1.py`）

不再只给 OfficeQA 开防线；六个基准的 L1 反思与演化必须同时满足：

1. **`repair_outline_coverage=True`**：消除 SearchQA / LiveMath 在 J1 后因大纲覆盖校验不通过而静默 `skip_update` 冻结的问题；即使某题单步 L1 更新被跳过，也必须保留该题合并进来的 train 经验供 L2 使用（记录 `experience_retained.json`）。
2. **显式环境契约 + 泛化约束**：六个基准的适配器均提供 `l1_contract()`；`v5_l1.reflector()` 统一注入 `render_contract(contract)`、`REVIEW_POLICY` 与 `skill_generalization.POLICY / REVIEW`，维持 `skill_uses_failure_lessons=False`（仅成功证据进入正式 L1，失败经验形成明确标注的 L2 pitfall）。
3. **强制实际调用 `validate_against_contract`**：`v5_l1.reflect()` 固定调用 `isolated_l1.reflect_per_trajectory()`，并通过 `validate_contract_strict()` 在反思和技能写入两个阶段实际执行 `validate_against_contract`；对非 Python/非函数调用环境（ALFWorld、DocVQA、LiveMath、SearchQA）拒绝幻觉蛇形函数调用（如 `verify_temperature(sensor)`），对禁用工具环境拒绝调用不可用工具的指令，并拒绝 `UIDxxxx`、具体文档文件名或绝对路径泄漏进 skill。每个 epoch 必须落盘 `analyses/v5_contract_audit.json`（含 `contract_validation_called=true`）。
4. **收紧长度预算**：单条 skill JSON 长度 **`<= 1,200` 字符**、步骤数 `1..6`、单字段 `<= 400` 字符；整份 `skill.md` 长度 **`<= 6,000` 字符**（`v5.validate_state` 硬校验，超限拒绝落盘）。

### 2. 冷启动 C0 与三层联合演化 J1–J3

1. **C0**：仅在 `train` 上以无 skill、无 L2、干净解码采样 8 次/题 -> `v5_l1.update_l1` 生成初始 train-only L1 与经验库 -> 用 `Qwen/Qwen3-Embedding-0.6B` 以 `min_semantic=0.6` 建立初始 train-only 冻结索引 -> 在 `val` 上分别做两次完整 `avg@8` 评估：
   - **`cold-l1`**（tier=`L1`，`use_l2=False`）：进入最终纯 L1 候选池；
   - **`cold`**（tier=`L1+L2`，`use_l2=True`）：既作为 J1 的直接父基准，也直接进入 `L1+L2` 候选池。
2. **J1 / J2 / J3 遇降分裂**：沿用 v4 深度上限 3（无降分 3 个联合节点，全降分上限 `1+2+4=7` 个联合节点）。每个分支比较自身未四舍五入 `avg@8` `val` 分数与其直接父节点：
   - `child >= parent`（平分不分裂）：仅保留 `child` 进入下一层；
   - `child < parent` 且 `depth in {1, 2}`：同时分出两条隔离分支（独立目录、独立 bank、独立 seed），一条恢复完整父状态重演（`-retry`），一条保留下降候选继续（`-keep`）；
   - `depth == 3`：评估后结束，不再分裂。
3. **中间 `L1+L2` 选优与纯 L1 消融**：
   - 从 **`[cold] + J1..J3`** 全部已完成 `L1+L2` 候选中按未四舍五入 `avg@8` `val` 选出最优 `L1+L2`（同分优先较早轮次，再按稳定节点 ID），写 `selected_l1_l2.json` 并冻结 hash。将 C0 纳入此池可防止联合演化退化时被迫拿更差节点去跑 RL。
   - 若 `selected_l1_l2` 的 `skill_sha256` 与 `cold` 不同，额外对其执行一次只读纯 L1 `avg@8` 验证（`selected_l1_l2/val_l1_only`，`use_l2=False`），记为 `{id}-l1` 加入最终 `L1` 候选池。
   - 冻结 `selected_l1_l2.json` 后，对其在完整 `test` 上运行一次探索性对照评估（`selected_l1_l2/test`，1 次/题）。`test` 成绩绝不反作用于任何选择或 RL 初始化。

---

## 四、L2 检索门控（`min_semantic=0.6`）与禁止 Static Fallback

1. **Embedding 模型与服务**：固定 **`Qwen/Qwen3-Embedding-0.6B`**，在 BoWen 本机以独立 CPU 进程运行，不随 vLLM/VERL 启停误杀：
   ```bash
   .venv/bin/python -m recipe.agent_benchmarks.embedding_server \
     --model /absolute/path/to/Qwen3-Embedding-0.6B --device cpu --port 28196
   export LAYEREVO_EMBEDDING_ENDPOINT=http://127.0.0.1:28196/v1/embeddings
   ```
2. **检索策略与阈值**：沿用 `contrastive-compact-v28`（compact 成功卡 + 失败 pitfall 卡、同题排除），相关性门控阈值统一提高至 **`min_semantic = 0.6`**（v5 在 `v5.py`、`v5_backend.py`、`v5_prepare.py`、`v5_adapter.py` 中全链路校验该值）。
3. **严格执行时机**：
   - `alfworld`、`spreadsheetbench`、`officeqa` 为 **Dynamic**：每次模型调用前依据任务与最新动作/反馈在线重检。首轮将命中案例附到任务提示，后续将变化的命中结果追加到本轮反馈，旧前缀保留。必须使用在线 embedding 服务。
   - `docvqa`、`livemathematicianbench`、`searchqa` 为 **Static**：单轮生成前注入 train-only 检索结果；DocVQA 保留原始图像输入。
4. **未命中与故障区分**：某轮最高相似度 `< 0.6` 时的合法空注入必须记录 query、相似度分数与空结果审计文件；embedding 服务超时或 5xx 必须中断并恢复，不得伪装成门控未命中。

---

## 五、SpreadsheetBench 官方执行提示词与 48K 上下文检查

v4 中 `bowen_v4_phase.py` 重写 `spreadsheet_episode` 时误删了官方 `PROMPT_NO_DF_RCT_FORMAT` 里的 `### instruction_type` 和交互操作说明，把反思元协议 `module.PROTOCOL` 与超长规则塞进 system prompt，且遗漏 32K 上下文检查，导致执行退化。

v5 在 `recipe/agent_benchmarks/v5_phase.py`、`recipe/verl/v5_adapter.py` 和 `recipe/spreadsheet_evolution/local_backend.py` 中已强制恢复：

1. **官方提示词口径**：统一使用 `local_backend.initial_prompt(item, tag, bench)`（即官方 `PROMPT_NO_DF_RCT_FORMAT`），必须保留 `### instruction_type` 字段以及两类核心交互步骤说明（`Spreadsheet information acquisition` 与 `Question solution generation`）。演化后的 `skills`（`<= 6,000` 字符）仅以 `### Frozen execution strategy for this experiment` 附于用户提示词末尾；严禁把 `module.PROTOCOL` 写入执行提示词。`V5SpreadsheetEnvironment` 启动时会校验单条 `user` 首轮消息且包含 `### instruction_type`。
2. **每轮检查 48K 整轨迹预算**。训练、演化采样和评估保留已有交互与已注入的 L2。每次生成前检查 49,152 token 上限，预留 512 token，单步至多生成 4,096 token。剩余空间不足时缩短本次生成预算，达到上限时结束轨迹并记录截断。每步保留实际 `max_completion_tokens`。

---

## 六、统一 VERL V1 + vLLM + FlashAttention 2 与按 Episode 均权 GRPO

### 1. 引擎硬约束（明确禁止 HF/PEFT）

六个基准的采样、训练和评估统一使用 49,152 token 上下文。独立部署的 vLLM 副本需要设置 `--max-model-len 49152`，每次动作的生成上限按各基准协议设置。

六个基准的 RL 阶段**一律禁止使用 HF/PEFT 手写训练循环**（包括 v4 阶段 BoWen 侧的 HF/PEFT fallback）。所有 RL 训练必须通过 **`recipe/verl/v5_prepare.py`** 与 **`recipe/verl/v5_episode_loss.py`** 在原生 **VERL V1（`trainer.use_v1=true`）+ FSDP2 + vLLM async rollout + FlashAttention 2** 上执行（`rl_executor = "verl_v1_vllm_fa2"`）。

- FlashAttention 2 激活：`v5_prepare.py` 写入 `flash_attention_tuning.json`（`after_optimizer_step: 0`），由 `recipe/verl/flash_attention.py` 从第 1 个 optimizer step 起将 Qwen3.5 稠密注意力切换为 `flash_attention_2`（同时保持 Torch log-softmax 输出头数值一致）；vLLM rollout 原生使用 FlashAttention 2。需确保 `flash-attn` 已安装在 VERL 环境中，并保留仓库中的 Qwen mRoPE jagged-layout 修复。
- **每条轨迹一条训练序列**。六个基准的 `LayerEvoV5AgentLoop` 每次返回一个 `AgentLoopOutput`。ALFWorld、SpreadsheetBench、OfficeQA 按原回合预算与环境连续交互，在线重检 L2 并把新结果随反馈追加。DocVQA、LiveMath 和 SearchQA 各执行一次生成，首轮注入静态 L2。系统提示、skill、案例、图像和环境反馈仅提供上下文。所有模型生成的动作 token 保留原始行为 logprob，并参与终局奖励驱动的 GRPO 更新。

### 2. 按 Episode 均权归一化与零优势组过滤（`recipe/verl/v5_episode_loss.py`）

v5 废弃全局 `token-mean`。在每个优化步中，设当前步内包含若干 prompt 组（每组 8 条完整 episode）：

1. **过滤零优势组**：若某组内全部 8 条 episode 的终局奖励极差 `max(r) - min(r) <= 1e-12`（例如全 0 或全 1），该组的 `episode_token_weights` 均置为 `0`，采样时的动作与反馈 mask 保留供审计。其策略梯度损失 **与 KL 损失均严格为 0**，彻底消除零方差组把权重拉回 base 模型的无效回拉。若整步所有组均为零优势（活跃 episode 数 $M = 0$），`v5_update_actor` 直接跳过本次 actor/KL 更新并记录 `skipped_zero_advantage_step = true`。
2. **按 Episode 均权归一化**：设活跃组中共有 $M = |\mathcal{E}_{\text{active}}|$ 条有效 episode，episode $e$ 的生成动作 token 总数为 $L_e > 0$，则该 episode 的每个动作 token 赋予精确权重 $w_{e,t} = \frac{1}{M \cdot L_e}$，使每条活跃轨迹总权重均为 $\frac{1}{M}$：

$$\mathcal{L}_{\text{v5}} = \frac{1}{M} \sum_{e \in \mathcal{E}_{\text{active}}} \frac{1}{L_e} \sum_{t=1}^{L_e} \Big(\ell^{\text{PG}}_{e,t} + \beta \, \ell^{\text{KL}}_{e,t}\Big)$$

在 FSDP2 多卡数据并行下，各 rank 本地加权和乘以 `dp_size`，经 FSDP 梯度均值归约后在 1 卡、2 卡与 8 卡上均严格等价于上述全局均权目标。每步落盘 `episode_updates/stepXXXX.json`，记录 `active_groups`、`filtered_zero_advantage_groups`、`active_episodes`、`active_action_tokens`、`filtered_action_tokens` 与 `skipped_zero_advantage_step`。

### 3. 连续三轮 RL 配方与更新步数要求

从 `selected_l1_l2` 冻结的 L1 文本、train-only 案例库/索引及**原始 Qwen3.5-4B** 出发，连续训练 **R1、R2、R3** 共 3 个完整 epoch：

- 默认核心超参：LoRA `r=16`、`alpha=32`、`target_modules="all-linear"`、`exclude_modules=".*visual.*"`；8 rollouts/prompt；`beta=0.02`（`low_var_kl`）；cosine LR 调度、`lr_warmup_steps_ratio=0.0`、`seed=42`。
- **更新步数硬提醒（避免 v4 欠训练）**：v4 中 BoWen 在 8 卡机上采用 `train_batch_size=8` + `lr=1e-6`，导致 ALFWorld / OfficeQA / LiveMath / SpreadsheetBench 三个 epoch 总计只有 10–14 次 optimizer 更新，`lora_B` 均值仅 `1e-6` 量级，test 差异无统计显著性。v5 默认 **`train_batch_size=1`、`lr=1e-6`**（对应 3 轮总步数：ALFWorld 117、SpreadsheetBench 240、OfficeQA 150、DocVQA 321、LiveMath 105、SearchQA 1,200）。BoWen 8 卡单机推荐使用 `single_node=True`、`world_size=8`、`fsdp_size=8`、`train_batch_size=1`（动态长轨迹默认开启 CPU activation offload）；若确需提高 `train_batch_size`，必须提前在配置中记录并在 smoke 中核验有效更新数与 `lora_B` 变化量，**禁止再次使用 `batch_size=8` 配 `lr=1e-6`**。
- **连续续训、不回滚**：R1 结束后导出 adapter 并用 `avg@8` 评估完整 `val`；即使 `val` 下降也不回滚、不早停、不重置 optimizer/scheduler，R2 和 R3 从 `verl_train/checkpoints/global_step_*` 原生 FSDP2 检查点继续推进（`initial_adapter` 始终为 `None`）。RL 期间冻结 L1 与案例库。若截至某轮全部步骤都无有效更新，保留原始权重，用 `no_update.json` 记录该轮并照常验证。旧分段作业使用新的整轨迹输出目录。
- **DocVQA 多模态保真**：保持原始图像（超 1M 像素按 LANCZOS 等比缩放）与连续 ANLS 奖励，不退化为纯文本或 0/1 hard accuracy。

---

## 七、最终全层次择优（排除 `no_skill`）与 Test 口径

三轮 RL 完成后，将全部非空候选汇入同一个最终择优池：

- **`RL` 层**：`rl1`、`rl2`、`rl3`（各自加载对应导出 adapter + 冻结 L1 + 冻结 L2）；
- **`L1+L2` 层**：`cold`（C0）以及全部已完成的 `J1..J3` 分支节点（无 adapter + 各自冻结 L1 + 冻结 L2）；
- **`L1` 层**：`cold-l1`（C0 纯 L1）以及选中 `L1+L2` 对应的纯 L1 消融节点（若有变化）（无 adapter、无 L2）。

择优规则（已在 `v5.choose_final()` 固化）：

1. **严禁 `no_skill`**：`no_skill`、空 skill 字符串或任何未通过 `v5.validate_state()` 的状态不允许进入候选池。
2. **主排序键**：未四舍五入的 `avg@8` `val` 主指标（越高越好；DocVQA 为 `mean_anls`，其余为 `accuracy`）。
3. **同分优先级**：严格按 **`RL > L1+L2 > L1`** 破平；若同层仍平分，优先较早轮次（`round` 较小），再按稳定节点 `id` 字典序。
4. **先冻结再测 test**：先落盘 `selected_rl.json` 与 `selected_final.json` 并核对资产 SHA-256，随后对 `selected_final` 执行完整 `test`（1 次/题；若胜出为 `L1` 层则以 `use_l2=False` 评测；若为 `L1+L2` 则 `use_l2=True`、无 adapter；若为 `RL` 则加载对应 VERL 导出 adapter 且 `use_l2=True`）。若 `selected_final` 恰与先前测过的 `selected_l1_l2` 为同一状态，仍按协议独立核对并落盘 `selected_final/test/summary.json`，不得以两次 test 成绩反选胜者。
5. **最终版本补测 test Avg@8**：只对 `selected_final.json` 锁定的版本，在同一完整测试集上每题独立采样 8 次，按原生主指标取均值（DocVQA 用 mean ANLS）。沿用选中版本的模型、skill、案例库、注入策略与 adapter，保存逐题逐样本结果、评分汇总和资产 hash 到 `test_avg8/final/`。与单采样 test 分开报告，最终选中版本始终由 val Avg@8 决定。

---

## 八、BoWen 本机启动入口与 Smoke 验收清单

### 1. 环境准备与零训练核验

```bash
# 1) 验证 v5 与 v4 协议单元测试全部通过
.venv/bin/python -m pytest tests/unit/test_v5_protocol.py tests/unit/test_v4_protocol.py -q

# 2) 验证 VERL 环境能加载 LayerEvoV5AgentLoop、v5_episode_loss 与 flash_attn
PYTHONPATH="$PWD:$PWD/.external/verl" ~/.venvs/layerevo-verl/bin/python -c \
  "import flash_attn, recipe.verl.flash_attention, recipe.verl.v5_episode_loss, recipe.verl.v5_agent_loop; print('VERL v5 + FA2 ready')"

# 3) 仅固定协议，不启动训练
.venv/bin/python -m recipe.agent_benchmarks.v5_run \
  --benchmark alfworld --output runs/v5_whole_trajectory_20261218/alfworld --prepare-only
```

### 2. 单机 8 卡推荐环境变量与启动命令

在 BoWen 单机 8 卡机器上，先保持 `Qwen3-Embedding-0.6B` CPU 服务常驻（端口 `28196`），推理/演化阶段通过本地 vLLM 副本提供 `LAYEREVO_V5_VLLM_ENDPOINTS` 与 `LAYEREVO_V5_REFLECTION_BASE`，进入 VERL RL epoch 前释放独立推理副本让 VERL 独占 GPU（由 VERL 内部管理 vLLM sleep/wake），单轮 RL 结束后再拉起推理副本（若需加载 LoRA 则挂载对应 `boundary_export_{step}/lora_adapter`，并使用 `LAYEREVO_V5_ADAPTER_MODEL` 指定的别名）完成 `avg@8` val：

```bash
export LAYEREVO_MODEL_PATH=/absolute/path/to/Qwen3.5-4B
export LAYEREVO_DATA_ROOT=/absolute/path/to/LayerEvo
export LAYEREVO_EMBEDDING_ENDPOINT=http://127.0.0.1:28196/v1/embeddings
export LAYEREVO_V5_VLLM_ENDPOINTS=http://127.0.0.1:18092/v1
export LAYEREVO_V5_REFLECTION_BASE=http://127.0.0.1:18092/v1
export LAYEREVO_V5_ADAPTER_MODEL=qwen3.5-4b
export LAYEREVO_V5_SINGLE_NODE=1
export LAYEREVO_V5_WORLD_SIZE=8
export LAYEREVO_V5_TRAIN_BATCH_SIZE=1
export VERL_ENV=$HOME/.venvs/layerevo-verl

# 单基准完整运行入口（需先接入本机 vLLM 生命周期与 LoRA 挂载后启动）
.venv/bin/python -m recipe.agent_benchmarks.v5_run \
  --benchmark alfworld --output runs/v5_whole_trajectory_20261218/alfworld
```

说明：`recipe/agent_benchmarks/v5_backend.py` 已实现完整的冷启动、L1 防线、L2 `min_semantic=0.6` 冻结索引、只读 `avg@8` 评测以及调用 `recipe/verl/run_v5_single_node.sh` 的 VERL V1 + FA2 连续 RL 主体；**BoWen agent 需要按自己机器的 8 卡调度方式补齐 vLLM 服务启停 / LoRA 挂载钩子**（如参考 `scripts/bowen_8gpu/serve_8gpu.sh` 与 `stop_8gpu.sh`，并确保 `evaluate` 阶段为带 `adapter` 的 RL 状态正确挂载 LoRA 后再打请求），完成后可直接通过 `--backend` 接入 `v5.py` 或扩展 `v5_backend.py`。

### 3. 正式起跑前必须通过的 6 项 Smoke 验收

在启动六基准正式长跑前，至少完成 **1 个动态多轮基准（建议 ALFWorld 或 SpreadsheetBench）+ 1 个静态多模态基准（DocVQA）** 的端到端小规模 smoke，并留存证据：

1. **解码干净性**：检查 `generation_inputs/` 与 VERL rollout 日志确认 `presence_penalty=0.0`、无 `top_k=40`（VERL 中 `top_k=-1`）、`enable_thinking=False`；ALFWorld 抽检无句中 `<|im_end|>` 截断连环 `format_error`，VERL `rollout_corr/kl` 处于正常低水平。
2. **L1 契约与长度防线**：检查 `analyses/v5_contract_audit.json` 含 `contract_validation_called=true`、`repair_outline_coverage=true`，确认生成的 `skill.md` <= 6,000 字符、单条 <= 1,200 字符、无幻觉函数名或具体任务 ID 泄漏。
3. **L2 检索与时机**：检查 `frozen_case_index.json` 中 `min_semantic=0.6`、全部 case 均来自 `train`、动态多轮记录反馈后的第 2+ 轮重检审计。
4. **SpreadsheetBench 提示词与 48K 检查**：检查真实请求包含 `### instruction_type` 与官方两类交互步骤说明，不含 `module.PROTOCOL`；在多轮长输出下核对旧前缀保留和 48K 预算内终止。
5. **VERL V1 + vLLM + FlashAttention 2 + Episode-Equal 损失**：用 1 个混合奖励 train 任务的单步 smoke + 1 个全 0/全 1 零优势组验证：
   - `performance/flash_attention_rank*.jsonl` 从 `step=1` 记录 `backend="flash_attention_2"`；
   - `episode_updates/step0001.json` 记录 `rollout_format="whole_trajectory"`、`loss_aggregation="episode_equal"`、`zero_advantage_groups_filtered=true`；
   - 混合奖励步的 `export.json` 通过张量结构与 SHA-256 校验且 `lora_b_absolute_sum > 0`；
   - 零优势组步记录 `skipped_zero_advantage_step=true` 且 `actor/kl_loss = 0.0`；
   - smoke 权重绝不进入正式训练。
6. **`avg@8` 与三层择优**：确认 `val` 产出 `len(val_ids) * 8` 条零错误评测，`selected_final.json` 正确记录三层候选分数与 `RL > L1+L2 > L1` 破平结果。

---

## 九、结果回传清单与完成标准

每基准回传精简可审计资产（大模型权重与 optimizer 检查点保留在 BoWen 本机并回传路径与 SHA-256）：

1. 协议与环境审计：`specification.json`、执行代码 commit hash、模型 revision/hash、`Qwen3-Embedding-0.6B` revision/hash、硬件配置、有效 `train_batch_size`、学习率与总步数。
2. 演进与分裂谱系：`cold-l1` 与 `cold` 的 `avg@8` val；所有 `J1..J3` 分支的父节点、深度、seed、`avg@8` val、分裂决策、`v5_contract_audit.json` 与 `skill.md`（及字符数、hash）、`frozen_case_index.json` hash。
3. 中间选择与对照：`selected_l1_l2.json`、选中版本完整可读 `skill.md`、`selected_l1_l2/val_l1_only`（如有）及探索性 `selected_l1_l2/test/summary.json`。
4. VERL V1 + FA2 训练审计：`prepared.json`、`metrics.jsonl`、`performance/flash_attention_rank*.jsonl`、`episode_updates/step*.json`（含活跃组/零优势过滤组与跳过步统计）、R1/R2/R3 各自 `export.json`（含 `lora_b_absolute_sum` 与 `weights_sha256`）及 `avg@8` val 逐题结果。
5. 最终选择与正式测试：`selected_rl.json`、`selected_final.json`、`selected_final/test/summary.json`、`test_avg8/final/summary.json`、逐题逐样本原生分数、以及选择时间早于 test 启动的时间戳凭据。
6. 动态/静态 L2 与解码审计：抽样真实 `generation_inputs/`（证明干净解码、SpreadsheetBench 官方提示词与 48K 预算检查、DocVQA 图像输入）和动态组多轮重检审计。
7. 错误、重试与恢复记录。

最终汇总表固定六行（仅填实际结果，未完成须写明阶段）：

| 基准 | `cold-l1` val (`avg@8`) | `cold` L1+L2 val (`avg@8`) | 最佳 L1+L2 节点与 val (`avg@8`) | R1 / R2 / R3 val (`avg@8`) | 最终选中层级与节点 | 探索性 L1+L2 test | **最终 v5 test** | 零优势过滤组占比 | 有效更新步 / `lora_B` 范数 | test 错误数 |
|---|---:|---:|---|---|---|---:|---:|---:|---|---:|
| `alfworld` | | | | | | | | | | |
| `spreadsheetbench` | | | | | | | | | | |
| `officeqa` | | | | | | | | | | |
| `docvqa` | | | | | | | | | | |
| `livemathematicianbench` | | | | | | | | | | |
| `searchqa` | | | | | | | | | | |

完成标准：六个基准均通过 6 项 smoke 验收，完成干净解码下的 train-only 冷启动、三层遇降分裂、连续三轮 VERL V1 + vLLM + FlashAttention 2 整轨迹均权 GRPO（零 HF/PEFT）、全部候选 `avg@8` val、三层非空最终择优与完整 test，全部正式评估 `errors = 0`。结果索引与本机对接代码提交回 `BoWen` 分支并附 commit hash 与 SHA-256 校验表。
