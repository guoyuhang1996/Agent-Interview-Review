# Agent-Interview-Review

Agent 面试复习材料，覆盖 Python 算法、模型训练、Agent Harness 和 Agentic RL。可以先按题型恢复编码手感，也可以从一笔模拟退款入手，追踪一次模型决策如何变成训练样本。

| 模块 | 内容 | 建议入口 |
|---|---|---|
| [LeetCode 经典题](leetcode/README.md) | 48 题、8 类、96 种解法，附离线交互题库 | [题库讲义](leetcode/经典题库.md) · [代码索引](leetcode/python/README.md) |
| [模型训练与推理](training/README.md) | 12 道核心手写题和 8 道进阶练习 | [T01 多头注意力](training/T01.md) · [T09 GRPO](training/T09.md) |
| [Agent Harness](harness/README.md) | 12 道核心手写题和 8 道进阶练习 | [A01 Agent Loop](harness/A01.md) · [A08 断点恢复](harness/A08.md) |
| [综合题](capstone/README.md) | 60 分钟模拟面试，含完整可运行程序和分步讲解 | [题目与验收](capstone/README.md) · [实现拆解](capstone/WALKTHROUGH.md) |

## 怎么练

第一次来可以从 [四周计划](STUDY_PLAN.md) 开始。核心手写题都附有任务、建议限时、参考实现和验收条件。进阶题列出目标和检查方法，留作独立练习。优先级和时间用于安排复习，不代表公司出题频率。

如果只想先打通一条主线，按下面的顺序读。

1. [A01](harness/A01.md) 让模型发起调用，[A02](harness/A02.md) 校验工具与参数。
2. [A08](harness/A08.md) 保存执行进度。想一想，工具已经写入账本、Agent 却在保存前中断，下一次该怎么做？
3. [A12](harness/A12.md) 记录动作、观察和采样概率，标出哪些位置属于模型决策。
4. [T09](training/T09.md) 在同一任务内比较轨迹奖励，再运行 [综合题](capstone/mini_agent_grpo.py) 检查训练前后的动作变化。

## 运行与验证

LeetCode 部分仅用 Python 标准库。下载后可直接双击 `leetcode/index.html`，或在仓库根目录运行以下命令。

```bash
python3 leetcode/tests.py
```

其余部分可以在同一个虚拟环境中运行。以下命令适用于 macOS 和 Linux，建议使用 Python 3.11。各模块 README 也提供单独安装方式。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 training/test_training.py
python3 training/mha_demo.py
python3 harness/test_harness.py
python3 capstone/test_capstone.py
python3 capstone/mini_agent_grpo.py
```

测试使用 CPU 和本地模拟接口。无需配置模型服务、真实订单或支付凭据。示例只演示指定场景，接入外部服务前还需要结合实际接口实现鉴权、持久化和并发控制。

## 题目和资料

算法题保留 [LeetCode](https://leetcode.cn/studyplan/top-100-liked/) 的题号与原题链接，题意用简短示例说明。训练和 Harness 题中的延伸阅读在对应页面列出。所有导航使用仓库内相对路径，克隆后可离线阅读正文。
