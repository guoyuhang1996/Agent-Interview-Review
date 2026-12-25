# Agent Harness 手写题

[回到首页](../README.md) · [四周计划](../STUDY_PLAN.md) · [模型训练](../training/README.md) · [综合题](../capstone/README.md)

Harness 是负责执行模型决策的运行框架。这里用一个模拟订单串起工具注册、参数校验、并发执行、状态恢复和轨迹评测。读题时先区分三件事，模型提出什么动作，执行器允许做什么，环境里最终发生了什么。

```text
任务 → 构造上下文 → 模型决策 ──→ 最终回答
         ↑            ↓
         │       校验参数与权限
         │            ↓
         └─ 观察结果 ← 工具执行
     全程记录动作、状态和断点
```

## 本地练习

从仓库根目录运行。A02 使用 Pydantic 2，A06 使用 NumPy。模拟接口在本地执行，无需 API Key。

```bash
python3 -m pip install -r harness/requirements.txt
python3 harness/test_harness.py
```

[参考实现](solutions.py) 使用教学接口。[测试](test_harness.py) 提供模型、环境、断点存储和审批服务的最小替身，便于先看输入输出再闭卷练习。A01 与 A02 演示同步工具接口，A03 和 A09 演示异步接口。各题可独立练习，接入同一个系统时需要统一协议。

## 12 道核心题

| 编号 | 题目 | 关键考点 | 优先级 | 限时 |
|---|---|---|---|---:|
| A01 | [ReAct Agent Loop](A01.md) | 多轮决策、工具调用 | P0 | 15 分钟 |
| A02 | [Tool Registry](A02.md) | 工具注册、Schema 校验 | P0 | 10 分钟 |
| A03 | [并行工具调用](A03.md) | asyncio、并发控制 | P0 | 10 分钟 |
| A04 | [超时与重试](A04.md) | 退避、异常分类、幂等 | P0 | 10 分钟 |
| A05 | [Context Manager](A05.md) | Token Budget、上下文压缩 | P0 | 15 分钟 |
| A06 | [Agent Memory](A06.md) | 长短期记忆、检索 | P1 | 15 分钟 |
| A07 | [Agent State Machine](A07.md) | 状态流转、条件路由 | P0 | 15 分钟 |
| A08 | [Checkpoint & Resume](A08.md) | 断点恢复、执行日志 | P0 | 20 分钟 |
| A09 | [Multi-Agent Scheduler](A09.md) | DAG、依赖调度 | P1 | 20 分钟 |
| A10 | [Guardrails](A10.md) | 权限、人工审批 | P0 | 15 分钟 |
| A11 | [Agent Evaluation](A11.md) | Pass@K、Pass^K、轨迹评测 | P0 | 10 分钟 |
| A12 | [Agentic RL Rollout](A12.md) | 多轮采样、轨迹 Mask、奖励 | P1 | 25 分钟 |

## 8 道进阶练习

进阶部分列出动手目标与验收方法。P0 适合闭卷复写，P1 适合掌握主流程，P2 用于扩展。

| 编号 | 进阶练习 | 要求 | 优先级 | 自测方法 |
|---|---|---|---|---|
| E09 | Agent Context Compaction | 分层压缩、摘要更新、事实保留 | P0 | 压缩前后逐项核对已确认事实、待办动作和权限约束。 |
| E10 | Agent 死循环检测 | 重复动作、状态无变化、预算限制 | P0 | 连续重复无进展时停止，同时允许同一工具在状态改变后再次调用。 |
| E11 | Tool Call 流式解析 | 增量参数拼接、完整 JSON 校验 | P1 | 让两个调用的 JSON 片段交错到达，按调用 ID 拼接，完整校验后才允许执行。 |
| E12 | Agent Trace | 事件记录、回放、节点耗时统计 | P1 | 用一条轨迹回放工具耗时、错误、重试和最终状态，隐藏敏感参数。 |
| E13 | Plan-and-Execute | 动态规划任务、失败后重新规划 | P1 | 模拟一个子任务失败，只重新规划有依赖的步骤，保留已完成的结果。 |
| E14 | RAG Retriever | Chunk、Embedding、Top-K、Rerank | P1 | 构造关键词相似但语义不符的干扰文档，比较召回与重排结果。 |
| E15 | Agent Reward Function | 环境校验、成本惩罚、奖励漏洞 | P0 | 用“口头声称已退款、账本无记录”的反例检验奖励。 |
| E16 | 异步 Rollout Manager | 并发采样、超时、策略版本管理 | P1 | 同时提交快慢两个任务，限制并发，处理超时并标记轨迹的策略版本。 |

## 一笔模拟退款的四个追问

1. **模型连续调用怎么办？** 在 [A01](A01.md) 限制轮数，在 [A07](A07.md) 明确终止节点。记录每次动作是否带来可观察的进展。
2. **两个读工具互不依赖怎么办？** 按 [A03](A03.md) 并发查询，按调用 ID 回填结果。用 [A04](A04.md) 只重试允许重放的临时读错误。
3. **写入成功后突然中断怎么办？** [A08](A08.md) 记录执行进度，[A10](A10.md) 控制授权。恢复时用稳定的操作标识核对账本，再决定是否继续。可运行 [综合题](../capstone/README.md) 观察中断点。
4. **如何判断真的做对了？** [A11](A11.md) 区分偶尔成功和持续成功。[A12](A12.md) 保留行为策略的概率和动作位置，让训练能复现实际采样过程。

延伸阅读见 [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)。
