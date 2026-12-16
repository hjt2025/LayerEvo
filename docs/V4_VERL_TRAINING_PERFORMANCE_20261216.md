# v4 原生 VERL 训练提速：代码与实测结论

2026-12-16，Asia/Shanghai。观测运行：`v4_alfworld_verl_20261215`，双机各一张 RTX 4090 D 24 GiB，原生 VERL V1／FSDP2＋vLLM。VERL revision：`1876b06d0a3e4e71e06230be10af14492ca8a75b`。

## 结论与适用范围

两项优化已在上述 ALFWorld 运行中实际启用。选择上下文总量近乎相同的第23步和第27步观察，整步耗时从 **41.54分钟降至36.04分钟，降低约13%**；旧策略概率、参考概率及参数更新三项合计从 **35.92分钟降至29.93分钟，降低约17%**。

这是不同任务上的一次近似工作量对照。总 token 数相近仍不能控制序列长度分布、动作长度、环境耗时等因素；该结果只支持当前双机双卡配置的初步观测，不代表六个基准或 BoWen 单机8卡都具有相同比例的提速。

| 指标 | 第23步：优化前 | 第27步：两项优化启用后 |
|---|---:|---:|
| 两卡完整序列 token 数 | 5,487,677 | 5,486,971 |
| rollout 采样 | 5.58分钟 | 6.08分钟 |
| 旧策略概率计算 | 6.16分钟 | 4.86分钟 |
| 参考模型概率计算 | 5.44分钟 | 4.12分钟 |
| 参数更新 | 24.33分钟 | 20.95分钟 |
| 整步 | 41.54分钟 | 36.04分钟 |

第25步耗时9.80分钟，其完整序列量仅约136万 token，属于较短的一组，不能据此预计后续都能在10分钟内完成。第26～28步分别约35.47、36.04、40.59分钟。

这是训练性能记录，未提供新的 val 或 test 成绩，也不改变 v4 的验证集择优、两次 test 或动态 L2 协议。

## 1. 仅对动作预测位置执行词表输出层

实现：[response_head.py](../recipe/verl/response_head.py)。

主干模型仍处理完整的任务、L1、动态 L2、历史动作和反馈。词表输出层只对会预测动作 token 的隐藏状态计算 logprob 和 entropy，再恢复为原生 VERL 所需的序列布局。首个动作 token 对应 `prompt_length - 1`，保留原生标签左移规则。

这会跳过不参与损失的提示词位置上的大词表投影；动作的损失定义、提示词经主干得到的梯度、原生 GRPO 分组、旧策略／参考模型概率计算均保留。当前作用条件为 dense 输入、`use_remove_padding=false`、SP=1、fused head，跳过 top-K distillation 路径。

本地正式运行从第25步启用，两张卡均有实际调用记录。

## 2. 有长度上限的相邻 microbatch 合并

实现：[microbatch_pairs.py](../recipe/verl/microbatch_pairs.py)。

保留原来的动作行顺序，把符合下列条件的相邻两个单行 microbatch 合并：

- `2 * max(length1, length2) <= paired_microbatch_tokens`；
- 合并的 padding 开销不超过两行实际长度之和的12.5%；
- 原 microbatch=1，关闭原动态 batching，dense 输入，FSDP shard size=1，SP=1。

两卡先对可合并对数做 MIN 归约，使梯度累积次数和最终同步边界一致。全组动作行、loss mask 和原生全组 token 归一化保留；8条 episode 仍共同完成一次 optimizer update。

长上下文维持单独计算，合并上限不会截断它们。本次上限为16,384。第27、28步每卡 microbatch 数分别由196降到178、由200降到188，减少约9%和6%。多数长上下文不满足合并条件，因此这一项的额外收益有限。

本地从第27步启用，概率计算和反向更新均有双卡记录。**BoWen 的单机8卡配置如使用 `fsdp_size=8`，此项自动跳过**；不能把本地合批记录作为该硬件配置的验收。

## 配置与恢复

`recipe/verl/prepare.py` 在 `segmented_action_training=true` 时生成对应 worker hooks；普通旧 GRPO 配置不启用这些 hooks。

```json
{
  "segmented_action_training": true,
  "response_only_head": true,
  "paired_microbatch_tokens": 16384
}
```

`response_only_head=false` 关闭输出层优化；`paired_microbatch_tokens=0` 关闭合批。未指定合批上限时使用 `min(16384, max_context)`；显式负数或超过 `max_context` 会被拒绝。

本次在线启用保留了当前权重、优化器和学习率进度；合批在两张卡安装完成后，以相同 optimizer step 为启用边界。常规新进程通过配置生成的 worker hook 在开始训练前安装，BoWen 按现有任务书在自己的机器做 smoke 后再跑正式训练。原有单机／多机、GPU 数、offload、vLLM 显存与并发控制继续生效。

## 验证与证据

测试覆盖响应位置、概率和熵、提示词梯度、原生 PPO 全组归一化、四轴 mRoPE、两进程 Gloo 的合批计数同步、逐动作动态检索及原生更新审计。

- [输出层单元测试](../tests/unit/test_verl_response_head.py)
- [合批与原生 PPO 测试](../tests/unit/test_verl_microbatch_pairs.py)
- [单机8卡配置保留测试](../tests/unit/test_v4_verl_prepare.py)
- [机器可读性能证据](../artifacts/v4_alfworld_verl_performance_20261216.json)：包含选中 metrics 行的 SHA256、数值摘录、动作 token 对齐审计和 GPU 探针结果。

4090 上的 BF16 输出层探针使用真实词表248,320、隐藏维度2,560，1,024个上下文位置、16个动作位置；该样例动作 logprob 和隐藏状态梯度误差均为0。探针 `chunk_size=16`，正式输出层默认512，其约32.6倍算子比例不能外推为整步提速。

真实 Qwen3.5 四层混合注意力小模型另验证了单行与合批 BF16 前后向：动作 logprob 最大差约0.00423，参数梯度相对 L2 差约1.14%。批处理会带来浮点舍入差异，未声称所有路径逐位一致。

BoWen 仍须按自己的机器配置验证完整动作训练、动态检索、非零真实更新、导出和 adapter 重新加载；本次性能优化不允许 Static fallback 或削减动作训练范围。
