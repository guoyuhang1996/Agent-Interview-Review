# 四周手写练习计划

[回到首页](README.md) · [模型训练](training/README.md) · [Agent Harness](harness/README.md) · [综合实战](capstone/README.md)

按每天 1.5～2 小时安排。每天先闭卷写，再跑测试。最后 10 分钟只记三件事，哪里卡住了、哪个边界漏掉了、明天如何重写。每周任选两道 [LeetCode](leetcode/README.md) 保持手感。

| 时间 | 星期 | 手撕内容 |
|---|---|---|
| 第一周 | 周一 | MHA、RMSNorm |
| | 周二 | GQA、MQA |
| | 周三 | RoPE |
| | 周四 | SwiGLU、LoRA |
| | 周五 | KV Cache、Sampling |
| | 周六 | 完整 Transformer Block |
| | 周日 | 闭卷复写、查漏补缺 |
| 第二周 | 周一 | SFT Loss、Label Mask |
| | 周二 | DPO Loss |
| | 周三 | GRPO Advantage、Clip |
| | 周四 | GRPO 完整 Loss、KL |
| | 周五 | PPO、GAE |
| | 周六 | Sequence Packing、梯度累积 |
| | 周日 | 模拟训练方向面试 |
| 第三周 | 周一 | ReAct Agent Loop |
| | 周二 | Tool Registry |
| | 周三 | 并发、超时、重试 |
| | 周四 | Context Manager |
| | 周五 | Agent Memory |
| | 周六 | State Machine、Checkpoint |
| | 周日 | 从零写一个基础 Agent |
| 第四周 | 周一 | Multi-Agent DAG |
| | 周二 | Guardrails、人工审批 |
| | 周三 | Agent Evaluation |
| | 周四 | Agentic RL Rollout |
| | 周五 | Reward Function |
| | 周六 | 完整 Agent Harness |
| | 周日 | 模拟面试、限时手写 |

---

## 优先复习的 10 个主题

以下主题覆盖训练、工具执行和评测，可以按剩余时间选练。

| 排名 | 手撕题 | 为什么值得准备 |
|---:|---|---|
| 1 | [T09](training/T09.md) · GRPO Loss | 强化学习训练核心 |
| 2 | [A01](harness/A01.md) · ReAct Agent Loop | Agent 执行框架基础 |
| 3 | [T01](training/T01.md)、[T02](training/T02.md)、[T03](training/T03.md) · MHA → GQA → RoPE | Transformer 核心能力 |
| 4 | [T06](training/T06.md) · SFT Loss | 训练数据与梯度理解 |
| 5 | [A05](harness/A05.md) · Context Manager | 长任务 Agent 核心问题 |
| 6 | [T08](training/T08.md) · DPO Loss | 偏好优化基础 |
| 7 | [A12](harness/A12.md) · Agentic RL Rollout | 连接训练和 Agent |
| 8 | [A02](harness/A02.md)、[A03](harness/A03.md) · Tool Registry + 并行执行 | 工具调用工程能力 |
| 9 | [A08](harness/A08.md) · Checkpoint + 幂等恢复 | 生产系统可靠性 |
| 10 | [A11](harness/A11.md) · Agent Evaluation | Agent 效果验证能力 |



## 结业自测

用 60 分钟完成 [Agent Harness + GRPO](capstone/README.md)，重点验证重放不会重复记账，且奖励相同的组不会产生相对优势。
