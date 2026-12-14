> 新主算法任务见 [BoWen v4 最终算法任务书](BOWEN_V4_FINAL_ALGORITHM_TASK_20261214.md)。本文件保留历史独立任务口径；其中的 train＋val、逐轮测试或回退许可均不得用于 v4。

# BoWen 训练任务书：既有 Top-3 配置的三轮 GRPO

> **2026-12-14 ALFWorld 更新：现在是四个任务，按 [独立四组任务书](BOWEN_ALFWORLD_FOUR_GRPO_TASK_20261214.md) 执行。先跑 v1.7 L1＋Static Contrastive L2（历史参考 97/134，含原上游初始指令），再跑原 Top-3 的 v2.8 E1、v2.7 E3、v2.7.1 E2。四组各三轮 GRPO。任务 1 的 skill／171 条经验／静态映射已经交付在 `artifacts/bowen_alfworld_four_grpo_20261214/`；其余三组仍须源机找回原库。不要执行旧五基准包来代替这四组。**

日期：2026-12-10。训练主要在 BoWen 自己的机器执行。本地正在跑的 v3 六基准演化不属于此次训练，不等待 v3 重排，也不修改既有 Top-3 名单。ALFWorld 现已补入交接范围：已有六轮 GRPO 结果作为历史参考；新训练必须补齐对应 L2，不覆盖历史结果。

> **可直接转交给 BoWen 的 Agent：** 读取本任务书并执行。先主动在源机器定位并补齐 ALFWorld 三组原始案例库，按下文逐项核验和导出；其他可运行组可以继续准备。所有带 L2 的组必须带记忆训练、评测，优先动态，静态回退必须明确记录。不要让用户先手动找库，不要使用其他版本替代库。

## 任务范围

共 6 个基准：原五基准 15 组＋ALFWorld 4 组＝19 组，各 3 个 GRPO epoch，共 57 个 epoch。原五基准 15 组已回传，本次不重复训练。ALFWorld 优先任务的资产已交付，原 Top-3 三组须完成源机导出及 L2 适配验收后启动。这里的 Top-3 是已冻结的 BoWen 策略包名单，不表示重新统计后的全局排名。

| 基准 | Rank 1 | Rank 2 | Rank 3 |
|---|---|---|---|
| ALFWorld 新增优先组 | v1.7 L1＋Static Contrastive L2，97/134，固定静态 | — | — |
| ALFWorld 原 Top-3 | v2.8 E1，61/134，门控 L2 | v2.7 E3，57/134，混合检索 L2 | v2.7.1 E2，54/134，动态 L2 |
| LiveMath | v2.7.1 E3，有 L2 | v2.7 E1，有 L2 | v2.8 E3，有门控 L2 |
| DocVQA | v1.7 E2，无 L2 | v2.4 E3，无 L2 | v2.7.1 E1，有 L2 |
| SearchQA | v2.6 E3，无 L2 | v2.1 E2，无 L2 | v1.7 E2，无 L2 |
| OfficeQA（40 轮工具） | v2.4 E3，无 L2 | v2.6 E1，无 L2 | v2.3 E2，无 L2 |
| SpreadsheetBench（30 轮） | v2.7 E2，有 L2 | v2.1 E1，无 L2 | v2.9 E3，无 L2 |

上述 E 是来源演化轮次，不是待训练的 GRPO 轮次。每组使用自己的 skill；不得交换 rank、改写 skill，或拿空 skill 代替。有 L2 的 9 组必须同时加载其对应知识库／案例，不能只训练 L1。

## 新增 ALFWorld：skill、库与历史结果

新增目录为 `artifacts/bowen_4bmk_top3_l1/alfworld/rank1_v28`、`rank2_v27`、`rank3_v271`。三份 skill 从 BoWen 原始回传的 selected_state 恢复，SHA-256 与历史 GRPO 的 arm_manifest 完全一致。包内附来源 summary、历史 GRPO summary 和 arm_manifest。

历史 GRPO 三组均已完成 6 轮，最佳分别为 55/134、44/134、47/134。检查原版 `run_top3_l1_plus_6rl.py` 后确认，其训练准备只传 fixed_skills，没有接入 case memory，因此不能作为满足本任务“有 L2 必须训练时注入”的已完成结果。L2 训练与评测必须一致后，另建新输出目录重跑默认 3 轮；不要把历史 6 轮权重当作带 L2 训练的初始化。

**当前缺失项：** 三组的原始 `case_memory_bank_path`、case seed、splits 与实际检索映射不在回传包中，只有源机器路径。没有用本地 ALFWorld v1.7 或其他版本的数据库替代。`bundle.json` 列出精确缺失清单与源路径，`train_ready=false`。

### 给 BoWen 机器上 Agent 的执行任务：查找并补齐原始 ALFWorld 库

此项由运行在 BoWen 机器上的 Agent 主动执行，不需要先让用户手工找文件。请完成“查找 → 来源核验 → 原库导出 → L2 适配验收 → 训练”，不能把找到 skill 视为完成准备。

1. 先读三组 `bundle.json`、`source_summary.json`、`historical_arm_manifest.json`，记录 `source_run`、`source_epoch`、`skill_sha256`、`required_case_memory_bank` 和 `missing_assets`。下表是原运行实际保留的 L2 bank，不是机械地取最后一轮 L1 experience：

| Rank | 来源运行 | 必须定位的 L2 bank（相对原仓库） |
|---|---|---|
| 1 · v2.8 | `alfworld_l1_bowen_v28` E1 | `runs/alfworld_l1_bowen_v28/epoch01/task053/experience_memory.json` |
| 2 · v2.7 | `alfworld_l1_bowen_v27` E3 | `runs/alfworld_l1_bowen_v27/epoch03/task055/experience_memory.json` |
| 3 · v2.7.1 | `alfworld_l1_bowen_v271` E2 | `runs/alfworld_l1_bowen_v271/epoch02/task037/experience_memory.json` |

2. 优先检查原仓库 `/mnt/bn/tt-search-ads-nas/amadeuswang/frontier_research/LayerEvo`。若目录迁移，检查当前 checkout、`git worktree list` 中的目录、同一 NAS 挂载及已知实验／备份目录；优先用 `rg --files --hidden` 定位 `alfworld_l1_bowen_v28`、`alfworld_l1_bowen_v27`、`alfworld_l1_bowen_v271` 中的 JSON。记录找到的实际仓库根目录，不要求旧绝对路径仍然存在。
3. 在每个原始运行目录中找 `splits.json`、`case_memory_policy.json` 和上表 bank；从 `case_memory_policy.json` 的 `seed` 继续追踪原始 seed。还须找到经验记录 `source_phase` 指向的训练 summary 和 sample01–sample08 轨迹，导出器需要它们恢复案例。不要只找到一个同名 `experience_memory.json` 就使用，也不要按修改时间选择“最新库”。
4. 核验 skill SHA 与冻结包一致、seed SHA 与原 policy 一致、bank 与 selected_state 的保留路径对应。验证 39/18/134 划分，case 只来自 train+val=57 题；排除同题，v2.8 保留原门控。目录变更仅允许映射仓库根路径，不能用其他轮次、其他版本或本地 v1.7 的库代替；发现内容冲突先记录证据，禁止覆盖源数据。
5. 定位后，以找到的真实根目录替换下方 `--source-repo`，运行 `export_alfworld_top3.py`。它应导出三组各自的 bank、seed、train/test 映射、动态案例及向量索引；然后执行不带 `--allow-pending` 的严格校验。导出后仍要完成训练接口的 L2 注入与两轮真实 rollout 验收，才允许将相应 arm 设为 train-ready 并启动训练。
6. 写出 `alfworld_source_discovery.json`：逐组记录源仓库、来源轮次、skill/bank/seed 的实际路径及 SHA、找到／缺失清单、检索策略、导出结果、L2 smoke 结果。将该记录与导出后的 bundle、经验库、更新的 SHA256SUMS 一起回传，更新任务完成状态。
7. 确认原文件无法找到时，列明查过的目录、缺失路径和错误，将对应 arm 保持 `pending_source_export`／`train_ready=false`，继续可运行的其他组。不要重新生成一个“近似库”，不要改成无记忆训练，也不要把未准备好的 ALFWorld 计入已完成结果；只有确实需要用户提供尚不可访问的存储位置时才请求补充信息。

在持有原始完整 runs 的 BoWen 机器上导出（导出不会启动训练）：

```bash
# PACKAGE 为本交付包解压目录；源 repo 必须含原始 runs/alfworld_l1_bowen_* 与 seed 轨迹
export LAYEREVO_EMBEDDING_ENDPOINT=http://127.0.0.1:28196/v1/embeddings
.venv/bin/python scripts/bowen_8gpu/export_alfworld_top3.py \
  --source-repo /mnt/bn/tt-search-ads-nas/amadeuswang/frontier_research/LayerEvo \
  --package "$PACKAGE"
python "$PACKAGE/validate_handoff.py" "$PACKAGE"
```

导出器读取各组自己的原始 seed＋已保留 case bank，导出库 JSON、train/test 检索映射、动态案例／向量索引和相对路径。动态索引只包含训练案例；v2.8 保留门控。数据导出完成也不代表 GRPO 动态接口已验收。ALFWorld 三组均为多轮，优先动态注入；仅在明确的训练接口限制下允许有记录的 Static 回退，禁止退成无记忆。原版 5 基准 runner 不支持 ALFWorld，旧 ALFWorld runner 又未接入 L2，必须先适配并做两轮真实 rollout 验收，再启动新训练。

## L2 的执行要求

1. LiveMath 三组和 DocVQA rank 3：原协议为单轮生成，因此使用开局静态注入。保留各组原检索方式；v2.8 保留相关性门控，不给门控未命中的任务强行补案例。
2. SpreadsheetBench rank 1：多轮协议，优先使用动态检索。每次生成前，以公开题目和最新动作、执行反馈检索当前案例；skill 保持不变。同一任务的案例必须排除，案例库不得包含测试答案或测试轨迹。v2.7 原配置使用 cosine＋BM25 RRF、top-k=2；本次只升级注入时机，不额外给它加 v2.8 的相关性门控。
3. 只有训练接口确实无法支持动态注入时，才允许显式使用静态注入；训练与评测必须使用相同的静态条件。将 `effective_l2_timing=static`、接口限制和实际案例 hash 写入运行记录。静态结果不能标为 Dynamic。
4. 无 L2 的 10 组维持原配置，不自行给它们加库。L2 检索器只编码、检索，不作为生成教师。
5. L3 期间固定 L1 和训练来源的案例库。训练策略权重更新；不把测试反馈写进 skill 或案例库。

**已核实的实现限制：** 随包原版 `run_4bmk_top3_l3_3ep.py`（名称保留历史命名，实际支持五基准）把预计算案例写进开局 prompt；`skillopt_rl_adapter` 与普通 `run_episode` 尚无逐轮动态检索钩子。因此原版脚本只能产生 Static L2 训练结果。附送动态案例索引和向量，是供实现动态注入使用，不能据此宣称动态训练已支持。

如实现动态训练，必须同步解决 GRPO 的真实上下文与 token/logprob 对齐：每轮采样使用实际检索后的上下文，环境与记忆文本不计入策略损失，保留生成 token 的真实 logprob。不能改写旧上下文后继续沿用不匹配的 token/logprob，也不能默默改为只训练最后一步。动态方案未通过这些检查前，用明确标注的 Static 回退，或暂缓该 arm；有 L2 的 arm 绝不降为 L1-only。

## 策略交付包

`bowen_handoff_20261210.tar.gz` 解压后包含：

- `artifacts/bowen_4bmk_top3_l1/`：原有 15 组原版 `bundle.json`、`skill.md`、`splits.json`；原有带 L2 的组含 train/test 预检索结果，SpreadsheetBench 含原始任务 prompt。
- SpreadsheetBench rank 1 的 `dynamic/train/`、`dynamic/test/`：训练来源的案例卡、向量、公开查询、开局检索上下文及检索审计。案例语料只来自训练任务，测试部分只包含公开输入的查询与检索结果。
- `handoff.json`：冻结的 BoWen commit、各 arm 的 L2 要求和当前实现能力。
- `SHA256SUMS`、`validate_handoff.py`：完整性及训练／测试划分检查。
- `materialize_index.py`：在目标机器上解析便携索引的相对路径，写出运行时索引与 SHA-256；不得覆盖冻结源文件。
- ALFWorld 三组：已核验 skill 和历史证据；数据库待源机运行 `export_alfworld_top3.py` 补齐。
- `scripts/bowen_8gpu/`：同一冻结 BoWen commit 的原版训练与服务脚本。

包不包含模型、数据集、原始完整训练轨迹、权重、优化器和机器环境。目标机器仍需准备对应仓库、Qwen3.5-4B、依赖及数据。训练和评测沿用包内相同划分。不要依赖原机器 `/home/tsinghua/.../runs/` 路径；便携动态索引已有案例文本与向量，无需回读原经验文件。

## 已同步的 skill 与经验库

仓库目录 [artifacts/bowen_4bmk_top3_l1](../artifacts/bowen_4bmk_top3_l1/) 和压缩包同步保存 18 组已有 skill。原五基准的 15 组另附各自来源轮次的 `l1_experience_memory.json`；5 组带 L2 的配置还包含原始 `case_memory_bank.json`、`seed_memory.json` 和检索策略。`memory_sources.json` 记录文件 hash、训练记录数和来源，`MEMORY_INVENTORY.json` 汇总可用性。SpreadsheetBench 的便携动态索引同时直接提交到仓库，便于浏览和单独下载。

这些经验快照与来源 skill 逐字核验一致，所有经验记录只允许训练划分。L1 演化经验是来源证据，不会因此给原本无 L2 的 10 组启用记忆。经验 JSON 中的原机 `source_phase` 路径用于追溯；静态注入直接读取已打包映射，动态注入读取便携索引，不能假设这些原始路径在新机器可访问。

ALFWorld 的 3 组 skill 已同步，原始经验库依然需要在源机导出，继续保持待补标记；没有用其他实验的库充数。新增文件已同步进压缩包及校验清单。

## 在目标机器执行

先在独立 checkout 中使用 `handoff.json` 记录的 BoWen commit，按原分支指南准备环境和数据。把包里的 `artifacts/`、`scripts/` 复制到 checkout 的对应目录，保留原包作为只读来源。数据、模型和旧脚本中机器专属路径须按目标机器配置。

```bash
# 在解压后的交付包目录检查；不启动训练
sha256sum -c SHA256SUMS
python validate_handoff.py . --allow-pending
# 上面仅检查交接清单；缺失 ALFWorld 库未就绪。库补齐后再运行严格检查：
python validate_handoff.py .
```

优先对一个带 L2 的单轮 arm 和 SpreadsheetBench rank 1 各做短 smoke：检查模型真正看到案例，产生非空轨迹，奖励和掩码正确，检查点可导出后再恢复。动态 smoke 至少两轮，要有检索审计，证明确实在反馈后重新查询；查询变化不保证命中案例一定变化。

```bash
# 目标 checkout；原版脚本使用静态 L2。只在明确选择 Static 回退并记录原因后使用。
# 先按一个 arm 做完整验收，再扩展全量。
.venv/bin/python -u scripts/bowen_8gpu/run_4bmk_top3_l3_3ep.py \
  --benchmarks livemathematicianbench --ranks 1 --epochs 3 --gpus 8

# 全部 15 组；Spreadsheet rank 1 须先完成上述 Dynamic 实现或显式 Static 回退记录。
.venv/bin/python -u scripts/bowen_8gpu/run_4bmk_top3_l3_3ep.py \
  --benchmarks livemathematicianbench docvqa searchqa officeqa spreadsheetbench \
  --ranks 1 2 3 --epochs 3 --gpus 8
```

上面的原版命令仅覆盖原有五基准 15 组，不会启动新增 ALFWorld。

单机 8 卡为原脚本默认配置，若实际硬件不同，按显存和任务数设置 GPU、batch、offload；记录实际参数。禁止用未注入记忆来“节省显存”。动态检索的 query embedding 建议部署到 BoWen 自己的 CPU，使用相同 Qwen3-Embedding-0.6B，不依赖我方机器长期在线；Static 使用预检索结果，无需在线 embedding。

## 训练与评测口径

沿用原 runner：Qwen3.5-4B，LoRA r=16/alpha=32，8 rollouts/prompt，lr=1e-6，KL=0.02，每组 3 个完整 epoch。多模态 DocVQA 保留图像输入，不能改成纯文本；奖励为连续 ANLS。其余基准使用各自原生 0/1 成功奖励；OfficeQA 40 轮，SpreadsheetBench 30 轮。

对每组在相同 L1/L2 条件下先记录训练前成绩；如升级了检索时机，重新测相应 before-RL，不能沿用旧 Static 分数作 Dynamic 的训练前分数。每个 epoch 完成后导出 adapter 并跑完整测试。报告 E1/E2/E3、最终 E3 和最佳轮次；测试集最佳轮次明确标为探索性 test-selected，不声称验证集选模。基础设施错误不能算成答错并发布正式分数。

## 验收和回传

每个 arm 回传：来源 `bundle.json` 与 skill hash、案例库／向量／开局 lookup hash、实际 L2 时机、动态或静态回退说明、GPU 和超参数、训练前成绩、三轮测试成绩、最终与最佳检查点信息、训练 metrics、导出回执，以及可核验的 rollout/检索审计样例。正式结果需无基础设施错误。

动态审计至少包括 task/turn、查询或查询 hash、命中 case IDs、索引 hash、门控分数（启用时）及当轮实际可见案例。无命中需记录为空，不能假装加载成功。每个带 L2 的训练 config 和实际 rollout 均需证明记忆已接入；只有 `uses_case_memory=true` 元数据不足以验收。

完整模型和优化器状态留在 BoWen 机器，便于续跑。回传精简结果包和 adapter 的存放位置／hash；如需要迁移权重另行打包。单 arm 失败记录原因并继续其他 arm，保留可恢复检查点；不得覆盖已完成结果。任务书与交付包由本地准备，尚未代发给 BoWen。
