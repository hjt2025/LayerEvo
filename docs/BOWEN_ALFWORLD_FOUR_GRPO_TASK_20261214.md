> 新主算法任务见 [BoWen v4 最终算法任务书](BOWEN_V4_FINAL_ALGORITHM_TASK_20261214.md)。本文件保留历史独立任务口径；其中的 train＋val、逐轮测试或回退许可均不得用于 v4。

# BoWen 独立任务书：ALFWorld 四组带 L2 的三轮 GRPO（v1.7 Static 优先）

日期：2026-12-14。执行地点：BoWen 自己的训练机器。

## 发给 Agent 后直接执行

本次执行 ALFWorld 四组，按下表顺序：新增 v1.7 L1＋Static Contrastive L2 为任务 1，原 Top-3 顺延为任务 2–4。四组各训练 3 个完整 GRPO epoch；不重跑已回传的其余五基准 15 组，不重新选择原 Top-3。先验收任务 1 已交付资产并开始该任务，同时主动定位其余三组原库、核验来源、补齐资产及适配 L2 接口，完成后回传结果。遇到缺库先在源机器及实验备份中查找，不要求用户先手工找文件。

**四组都有 L2，训练和评测必须注入各自对应记忆。任务 1 固定为 Static＋Contrastive，不升级成 Dynamic；任务 2–4 优先动态，接口确实无法保证正确对齐时才允许记录原因后静态回退。各任务的 Before-RL、训练与评测保持同条件，不得退成 L1-only。**

## 为什么需要单独补跑

BoWen 分支的合并任务书已经补入 ALFWorld：

- 分支：`BoWen`；已核实包含补充要求的 commit：`d441a3eb8e11303d484d4762cb220065a0458b40`。
- 合并任务书：`docs/BOWEN_TOP3_GRPO_TASK_20261210.md`。
- 在线来源：<https://github.com/hjt2025/LayerEvo/blob/d441a3eb8e11303d484d4762cb220065a0458b40/docs/BOWEN_TOP3_GRPO_TASK_20261210.md>。

但本次回传的 `BOWEN_TOP3_GRPO_RESULTS_20261214` 中，`inputs/bowen_handoff_20261210/` 仍保留旧的“五基准 15 组”任务书，其中写着 ALFWorld 不重复跑；对应命令也没有 ALFWorld。因此该结果包不算完成本次新增 ALFWorld 任务。

原先 ALFWorld Top-3 的六轮 GRPO 是历史结果；核对原 runner 后，其训练只传了 fixed skill，没有接入案例记忆。不要把这些结果标成已完成带 L2 的 GRPO，也不要从这些历史权重继续本次训练。本任务从原始 Qwen3.5-4B 初始化，冻结指定 skill 和原库，另建输出目录。

## 固定四组配置与执行顺序

资产根目录：`artifacts/bowen_4bmk_top3_l1/alfworld/`。合并交付包中的对应副本为 `artifacts/bowen_handoff_20261210/artifacts/bowen_4bmk_top3_l1/alfworld/`。

| 执行次序 | 来源配置 | 冻结资产目录 | 历史来源成绩，仅供定位 | L2 要求 |
|---|---|---|---:|---|
| **任务 1，先跑** | **v1.7 L1＋Static Contrastive L2** | `artifacts/bowen_alfworld_four_grpo_20261214/task1_v17_static_contrastive` | **97/134（72.39%）** | 固定 Static；原 compact contrastive 门控与上游初始指令 |
| 任务 2，原 Rank 1 | v2.8，来源演化 E1 | `artifacts/bowen_4bmk_top3_l1/alfworld/rank1_v28` | 61/134 | compact contrastive；优先 Dynamic，保留原门控 |
| 任务 3，原 Rank 2 | v2.7，来源演化 E3 | `artifacts/bowen_4bmk_top3_l1/alfworld/rank2_v27` | 57/134 | cosine＋BM25 RRF，top-k=2；优先 Dynamic |
| 任务 4，原 Rank 3 | v2.7.1，来源演化 E2 | `artifacts/bowen_4bmk_top3_l1/alfworld/rank3_v271` | 54/134 | cosine＋BM25 RRF，top-k=2；优先 Dynamic |


上面的来源 E 与本次待训练的 GRPO E1/E2/E3 是两套轮次。原 Top-3 的 rank 和资产不改名；task_order 单独表示新顺序。不要按新排名替换配置，也不要把来源成绩直接当作本次 Before-RL。

冻结 skill SHA-256：

```text
task1_v17_static_contrastive  eb00e334298879c3a5529b58f8e6ceba55ea79c56498453a1cff03b0c9dbe26c
rank1_v28   75f21508a76f5af56fd0cd620db62641e37b0d6a21a78060131bb00232705ddb
rank2_v27   8ece24771d2383ad64b2a1233844ef00e51d67409434da075cec92c27f53ec6d
rank3_v271  a309fe57cac17d8987bd55eab35b3a842d85d1c464086f71fdeb56420c7c3afc
```

## 任务 1 的资产已经交付，可以先准备并运行

位置：`artifacts/bowen_alfworld_four_grpo_20261214/task1_v17_static_contrastive/`；四组顺序在同级 `manifest.json`，完整性清单在 `SHA256SUMS`。

- `skill.md`：精确的 v1.7 L1；源为 `runs/alfworld_v17_best_grpo_20261115/fixed_skill.md`，不是其 GRPO 权重。
- `case_memory_bank.json`：原 v1.9.3 的 171 条经验；`cases.json`：与原检索映射逐项核验的 43 张案例。
- `splits.json`：39 train、18 val、134 test。训练 prompt 用 train+val=57；本组实际检索案例语料仅取 39 个 train ID，不能扩大案例来源。
- `retrieved_cases_train.json`、`retrieved_cases_test.json`：57／134 个任务的冻结静态文本映射；`retrieval_audit_train.json`、`retrieval_audit_test.json` 含原始选择及分数。测试映射与得到 97/134 的那次运行字节一致，不需要重新检索或在线 embedding。
- `runtime_system_prompt.json` 的 `system_prompt` 字段：包含原始上游初始指令与 v1.7 L1 的完整实际训练 system prompt；`upstream_system_prompt.txt` 单独保存上游部分。
- `source_summary.json`：97/134 的来源成绩；`bundle.json`：协议、hash、来源和准备状态。

先执行：

```bash
cd artifacts/bowen_alfworld_four_grpo_20261214
sha256sum -c SHA256SUMS
```

回到仓库根目录后，适配 ALFWorld runner 加载该组文件。**任务 1 设置 `omit_initial_skill=false`，保留上述完整 prompt；不能删除上游初始指令，也不能把 97/134 当作 L1-only 或严格“只加 L2”的消融。** 固定 Static，一次开局注入对应任务的冻结案例，之后不动态更换；对 source trace 里的 `/home/tsinghua/...` 仅作来源记录，不依赖这些路径或回读我方轨迹。资产已就绪，但 `train_ready=false` 直到实际 L2-aware smoke 验收通过。

任务 1 的 Before-RL 和逐轮测试也必须使用交付的完整 system prompt；不要直接套用默认不含上游初始指令的 `v21_adapter.phase`。

以 Qwen3.5-4B 原始权重加冻结 L1/L2 初始化，不导入本地正在跑的 ALFWorld GRPO 权重，不等待它结束。先在 BoWen 机器重新测同条件 Before-RL，再做三轮 GRPO；97/134 只是历史参考，不要求跨机器精确复现。每轮重新测试完整 134 题。

## 第一步：为任务 2–4 找回并导出原始案例库

优先查找原仓库：`/mnt/bn/tt-search-ads-nas/amadeuswang/frontier_research/LayerEvo`。若路径迁移，检查当前 checkout、`git worktree list`、同一 NAS 下实验及备份目录。用 `rg --files --hidden` 找原运行的 JSON，不按修改时间挑“最新库”。

必须使用下列**实际保留的 case bank**，不是机械取最后一轮 `skill_memory_path`：

| 原 Top-3 Rank（对应任务 2–4） | 原运行 | case bank，相对原仓库 |
|---|---|---|
| 1 | `alfworld_l1_bowen_v28` | `runs/alfworld_l1_bowen_v28/epoch01/task053/experience_memory.json` |
| 2 | `alfworld_l1_bowen_v27` | `runs/alfworld_l1_bowen_v27/epoch03/task055/experience_memory.json` |
| 3 | `alfworld_l1_bowen_v271` | `runs/alfworld_l1_bowen_v271/epoch02/task037/experience_memory.json` |

逐组读取 `bundle.json`、`source_summary.json`、`historical_arm_manifest.json`，并定位原运行的 `splits.json`、`case_memory_policy.json`。从 policy 的 `seed` 追踪原始 seed，核对其 SHA；从经验记录的 `source_phase` 追踪原训练 summary 和 sample01–sample08 轨迹。目录迁移只映射仓库根路径，不替换版本、轮次或案例内容。

原 Top-3（任务 2–4）当前冻结资产只确认 skill 可用，三组的 bundle 标为 `pending_source_export`、`train_ready=false`。不要用任务 1 的 v1.9.3 经验库或其他版本数据库替代任务 2–4 的原库。

在包含上述补充 commit 的 BoWen checkout 中，先检查以下工具存在：

```text
scripts/bowen_8gpu/export_alfworld_top3.py
scripts/bowen_8gpu/validate_handoff.py
scripts/bowen_8gpu/materialize_index.py
```

使用最新 BoWen 分支的交付包副本进行导出，不修改原冻结包。示例仅导出和校验，不启动训练；把 `REPO` 改为实际找到、持有原始 runs 的仓库路径：

```bash
set -e
REPO=/mnt/bn/tt-search-ads-nas/amadeuswang/frontier_research/LayerEvo
PACKAGE="$REPO/artifacts/bowen_alfworld_source_export_20261214"
cd "$REPO"

# 首次准备时复制。若目标已存在，先核验并复用，勿覆盖或再次嵌套复制。
test ! -e "$PACKAGE"
cp -a artifacts/bowen_handoff_20261210 "$PACKAGE"

# 该副本必须包含 manifest.json 的 alfworld 三组条目。
export LAYEREVO_EMBEDDING_ENDPOINT=http://127.0.0.1:28196/v1/embeddings
.venv/bin/python scripts/bowen_8gpu/export_alfworld_top3.py \
  --source-repo "$REPO" --package "$PACKAGE"
.venv/bin/python "$PACKAGE/validate_handoff.py" "$PACKAGE"
```

Embedding 在 BoWen 自己的 CPU 部署 Qwen3-Embedding-0.6B，端口按实际设置；不要依赖我方机器或已不可用的云 GPU。导出器需读完整训练轨迹以构建案例卡与向量；导出后使用便携索引，索引的相对路径通过 `materialize_index.py` 写成独立运行时副本，不覆盖冻结索引。

逐组输出 `alfworld_source_discovery.json`，记录实际源根目录、来源轮次、skill/bank/seed 路径与 hash、缺失清单、检索策略、导出及 smoke 结果。严格校验不得使用 `--allow-pending` 掩盖缺库；资产导出完成也不等于训练接口已经验收。

原文件确实找不到时，保留搜索目录与错误证据，保持对应 arm 为 pending，继续其他可运行 arm。不得生成近似库、用其他版本替代或退成无记忆训练。只有存储位置确实不可访问时，再向用户说明精确缺项。

## 第二步：适配 L2-aware ALFWorld GRPO 并做真实 smoke

原 `run_4bmk_top3_l3_3ep.py` 只支持其余五基准；原 `run_top3_l1_plus_6rl.py` 未接入 L2，不能直接沿用命令便宣称完成本任务。Agent 需要在 BoWen 机器上适配 ALFWorld runner，明确提供可执行入口与启动命令，先通过 smoke，再全量训练。

1. 固定每组 skill 与自己的训练来源案例库。排除同题案例，案例库仅含 train+val，测试轨迹和答案不得入库。v2.8 保留 `contrastive-compact-v28`、原 `min_semantic=0.48` 和最多一张失败提示卡；v2.7/v2.7.1 保留 hybrid top-k=2，不额外添加 v2.8 门控。
2. 动态方案每轮生成前以公开任务、最近动作和已观察反馈重新检索，替换当前可见案例，避免把历轮卡片反复累积。skill 持续可见。无命中记录为空，不强塞案例。
3. 采样上下文、生成 token 与真实 logprob 必须一致。记忆、工具及环境返回都作为上下文而非策略损失；不得改写已采样历史后复用旧 token/logprob，也不得默默只训练最后一步。
4. 确认 reset 一致性检查比较的是环境原生 observation。原生 observation 与“附加 skill／L2 后的模型输入”分开记录，避免把案例文本误当环境返回，导致第 1 轮全部轨迹失败或 replay buffer 为空。
5. 至少做两轮真实环境交互 smoke：核对非空轨迹、环境奖励、skill/case 可见性、mask、logprob 长度与有限性、adapter 导出和恢复。动态方案需提供至少两个 turn 的 query/hash、case IDs、index hash、门控分数及实际输入；查询变化不保证命中案例一定变化。
6. 如果接口无法正确支持动态上下文及 logprob 对齐，允许使用开局 Static 回退，但必须写 `requested_l2_timing=dynamic`、`effective_l2_timing=static`、具体限制和案例 hash，并以同样 Static 条件重新测 Before-RL。任务 2–4 仍必须带记忆，静态回退不能标成 Dynamic；任务 1 按指定 Static 执行。

## 第三步：按顺序运行四组、每组三轮 GRPO

推荐新输出目录：

```text
runs/bowen_alfworld_four_l2_grpo3_20261214/
  task1_v17_static_contrastive/
  task2_v28/
  task3_v27/
  task4_v271/
```

先测每组同条件 Before-RL，再做 GRPO E1、E2、E3；每轮完成后测试 134 题。共 4 组训练、12 次训练后评测，加 4 次 Before-RL，共 16 次完整测试、2,144 条逐题标量结果。

固定要求：

- ALFWorld 0.4.2，原生文本／XML action 协议；固定 39 train、18 val、134 unseen test。训练只用 train+val=57，奖励为真实环境 success 0/1。
- Qwen3.5-4B，BF16，LoRA rank=16、alpha=32、8 rollouts/prompt、学习率 1e-6、KL=0.02。单机多 GPU，优先使用 BoWen 实际可用的 8×H100／A100，记录实际硬件、batch、offload 与执行器；不调度我方本地／lab 正在运行的任务。
- 每组 3 个完整 GRPO epoch，记录每轮 57 个训练 ID 的实际覆盖，不能用固定少量 step 冒充完整一轮。全部计划约 5,472 条训练 rollout，重试和无效轨迹另计，不用目录文件数替代实际训练数量。
- L1 和案例库在 GRPO 期间冻结，只更新策略权重。沿用来源 ALFWorld 协议和采样设置：最多 50 个环境步、每步输出上限 4096、thinking=false。固定并记录 seed，建议与已回传 15 组一致使用 seed=42。
- 三轮的模型、优化器、学习率、RNG 和数据进度连续恢复，不重置学习率总计划。每轮保存完整可恢复 checkpoint，并导出 LoRA。
- 双端／多节点同步时，旧 `latest_checkpointed_iteration.txt` 不得覆盖新恢复点；依据完整分片与状态核验 checkpoint，显式指定恢复路径。后续轮次禁止从早于已完成轮次的 checkpoint 静默重跑。
- 每轮报告完整测试，不按测试成绩回滚训练。主要结果为最终 E3；如另报最佳轮次，明确标记 exploratory test-selected，不能声称验证集选模。
- API／服务／环境启动、文件缺失等基础设施失败需要修复重试，不算答错发布正式分数。正常任务预算耗尽单独记录。

## 第四步：回传可验收结果

建议回传 `BOWEN_ALFWORLD_FOUR_L2_GRPO_RESULTS_20261214.tar.gz`；若实际完成日期不同，使用实际日期。至少包含：

1. 四组资产来源、skill/bank/seed/index/lookup hash、`alfworld_source_discovery.json`、严格资产校验及 smoke 记录。
2. 每组 `bundle.json`、实际训练配置、来源代码 commit／必要源码快照、硬件、seed、超参数、实际 L2 时机及 Static 回退说明。
3. 每组 Before-RL、E1/E2/E3 测试 summary 和完整逐题标量成绩，包含 task ID、success、错误／超时类别；各测试均覆盖完整 134 个 ID。
4. 原始训练 metrics、每轮实际 optimizer steps 与训练 ID 覆盖；保留已恢复的训练分段记录，避免把重试步骤重复算成有效更新。
5. 每组至少 4 条真实训练 rollout 与对应真实输入，证明 L1/L2 实际接入；动态配置附逐轮检索审计，Static 配置附实际开局卡片；不得只给 `uses_case_memory=true` 元数据。
6. 12 个逐轮 adapter 的路径、大小、hash 和导出回执；最终及最佳 checkpoint 的恢复状态清单。权重、优化器保留在原机器，需要迁移时另打包。
7. 总报告与 `SHA256SUMS`。完成条件：四组各 3 轮、12 次完整训练后测试，所有应带 L2 的训练及评测都有记忆证据，正式评测无未处理基础设施错误。

若仅部分完成，按 arm 分别标记 completed/pending/failed，列明原因与可恢复点。不要把已有 15 组结果、历史无 L2 六轮结果或仅准备完成的案例资产计入本次训练完成数。
