# 模型训练与推理手写题

[回到首页](../README.md) · [四周计划](../STUDY_PLAN.md) · [Agent Harness](../harness/README.md) · [综合题](../capstone/README.md)

从注意力的张量形状开始，逐步写出监督微调、偏好学习与强化学习的损失函数，再用增量推理和采样检查训练与推理是否对齐。每道核心题都有动手任务、验收条件、示例实现和面试回答。P0 建议能独立复写，P1 重点掌握核心步骤，P2 用于拓展。

## 先练哪几题

- **模型结构**　T01 → T02 → T03 → T04 → T05。先画出 Q、K、V 和注意力矩阵的维度，再决定在哪个轴做变换。
- **训练目标**　T06 → T07 → T08 → T09 → T10。先圈出有监督的 token，再解释哪些张量需要梯度、哪些需要 detach。
- **生成与缓存**　T11 → T12。比较整段计算与分段计算，检查缓存长度、位置偏移及因果掩码。

## 本地练习

从仓库根目录运行。需要 PyTorch，不需要模型权重或 GPU。

```bash
python3 -m pip install -r training/requirements.txt
python3 training/mha_demo.py
python3 training/test_training.py
```

[参考实现](solutions.py) 按 T01～T12 顺序排列，使用文件顶部的公共导入。题解中的调用片段和形状说明用于讲解。可以先看 [测试](test_training.py) 确认接口，再独立实现。[MHA 对照实验](mha_demo.py) 使用相同权重，分别对比带掩码和不带掩码的输出。

## 12 道核心题

| 编号 | 题目 | 关键考点 | 优先级 | 限时 |
|---|---|---|---|---:|
| T01 | [Multi-Head Attention](T01.md) | Attention、维度变换、Mask | P0 | 8 分钟 |
| T02 | [GQA、MQA](T02.md) | KV Head 共享、显存优化 | P0 | 8 分钟 |
| T03 | [RoPE](T03.md) | 旋转位置编码、相对位置 | P0 | 10 分钟 |
| T04 | [RMSNorm](T04.md) | 归一化、数值稳定性 | P0 | 3 分钟 |
| T05 | [SwiGLU](T05.md) | FFN、门控机制 | P1 | 3 分钟 |
| T06 | [SFT Loss](T06.md) | Label Shift、Loss Mask | P0 | 8 分钟 |
| T07 | [LoRA](T07.md) | 低秩分解、参数高效微调 | P0 | 8 分钟 |
| T08 | [DPO Loss](T08.md) | 偏好学习、Reference Model | P0 | 10 分钟 |
| T09 | [GRPO Loss](T09.md) | 优势估计、重要性采样、Clip | P0 | 15 分钟 |
| T10 | [PPO + GAE](T10.md) | Actor-Critic、时序信用分配 | P1 | 20 分钟 |
| T11 | [Top-K、Top-P Sampling](T11.md) | 采样机制、概率分布 | P0 | 8 分钟 |
| T12 | [KV Cache](T12.md) | 增量推理、缓存管理 | P1 | 15 分钟 |

## 8 道进阶练习

下面保留开放式题目，给出实现和自测目标，适合在完成基础题后练习。

| 编号 | 进阶练习 | 要求 | 优先级 | 自测方法 |
|---|---|---|---|---|
| E01 | FlashAttention | 手写分块 Attention、Online Softmax | P1 | 逐块维护最大值与指数和，与朴素注意力输出对齐。 |
| E02 | MoE Router | Top-K 路由、专家分配、负载均衡损失 | P1 | 检查每个 token 的候选专家、路由权重和各专家接收的负载。 |
| E03 | Transformer Block | 串联 RMSNorm、GQA、RoPE、SwiGLU | P0 | 用残差连接串起两次归一化、注意力与前馈层，检查未来 token 泄漏。 |
| E04 | AdamW | 一阶矩、二阶矩、偏差修正、权重衰减 | P1 | 从相同参数和梯度出发，对齐标准库一步更新结果。 |
| E05 | Gradient Accumulation | 梯度累积、有效 Token 归一化 | P1 | 用有效 token 数不同的两个微批次，对照合并批次的梯度。 |
| E06 | Sequence Packing | 样本隔离、Position ID、Block Mask | P1 | 拼接两条样本。只改第一条的内容，第二条的输出应保持不变。 |
| E07 | Beam Search | 候选扩展、EOS、长度惩罚 | P2 | 记录已完成候选，处理 EOS，比较不同长度惩罚下的排序。 |
| E08 | Speculative Decoding | Draft、Verify、拒绝采样 | P2 | 区分草稿分布与目标分布，说明拒绝后如何从修正分布采样。 |

## 复盘

- **形状**　以 B=2、T=4、C=8、H=2 为例，每头 4 维，注意力分数为 [2,2,4,4]。Softmax 沿最后一个维度归一化。
- **对齐**　先把 logits 与下一个标签对齐，再将 Prompt、工具观察和 Padding 排除在需要监督的目标之外。具体掩码由任务决定。
- **梯度**　同一组内奖励全相等时，T09 的优势为零。不同奖励也可能让初始平均损失接近零，此时检查梯度才能判断是否仍有更新。
- **延伸**　把 [T09](T09.md) 与 [A12](../harness/A12.md) 一起练，解释为什么环境观察会影响下一步动作，但不应当成模型采样动作。
