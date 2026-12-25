# 从一次工具调用到一次策略更新

[综合题说明](README.md) · [完整程序](mini_agent_grpo.py) · [验证脚本](test_capstone.py)

文中代码块用于解释局部逻辑。完整程序使用模拟订单、内存数据库和离散动作策略，所有操作都在本机完成。

## 一、首先明确题目要求

### 1. 业务场景

假设我们要训练一个智能售后 Agent，用户提出退款申请。

Agent 可以使用三个动作：

| Action ID | 动作 | 含义 |
|---|---|---|
| 0 | CHECK | 查询订单状态和退款规则 |
| 1 | REFUND | 执行模拟退款 |
| 2 | DENY | 拒绝退款 |

假设业务规则如下：

| 订单 | 订单状态 | 正确操作 |
|---|---|---|
| A | 已支付，未发货 | 查询后退款 |
| B | 已发货 | 查询后拒绝退款 |

要求 Agent 必须先查询订单，才能做出决策。

### 正确轨迹

```text
订单 A
    ↓
CHECK
    ↓
Observation：符合退款条件
    ↓
REFUND
    ↓
Reward = 1
```

```text
订单 B
    ↓
CHECK
    ↓
Observation：不符合退款条件
    ↓
DENY
    ↓
Reward = 1
```

### 错误轨迹

```text
订单 A
    ↓
直接 REFUND，没有查询
    ↓
Reward = 0
```

```text
订单 B
    ↓
CHECK
    ↓
REFUND
    ↓
Reward = 0
```

我们希望模型通过强化学习，自己学会正确的工具调用顺序。

---

## 二、整个系统的架构

```text
┌──────────────────────────────────────────────────┐
│                  Training Loop                   │
│                                                  │
│   Prompt Batch                                   │
│       │                                          │
│       ▼                                          │
│  ┌────────────────────────────────────────────┐  │
│  │              Rollout Manager               │  │
│  │                                            │  │
│  │    每个任务采样 G 条不同的执行轨迹           │  │
│  │                                            │  │
│  │    ┌──────────────────────────────────┐    │  │
│  │    │          Agent Harness           │    │  │
│  │    │                                  │    │  │
│  │    │     Context Manager              │    │  │
│  │    │            ↓                     │    │  │
│  │    │       Policy Model               │    │  │
│  │    │            ↓                     │    │  │
│  │    │       Action Sampling             │    │  │
│  │    │            ↓                     │    │  │
│  │    │       Tool Executor              │    │  │
│  │    │       ├── 并发调用                │    │  │
│  │    │       ├── 超时重试                │    │  │
│  │    │       ├── 执行约束                │    │  │
│  │    │       └── 幂等处理                │    │  │
│  │    │            ↓                     │    │  │
│  │    │       Observation                │    │  │
│  │    │            ↓                     │    │  │
│  │    │       Checkpoint                 │    │  │
│  │    └──────────────────────────────────┘    │  │
│  └──────────────────────┬─────────────────────┘  │
│                         ↓                        │
│                 Trajectory Buffer                │
│                         ↓                        │
│                 Reward Calculation               │
│                         ↓                        │
│                 Group Advantage                  │
│                         ↓                        │
│                    GRPO Loss                     │
│                         ↓                        │
│                  Optimizer Step                  │
│                         │                        │
│                         └── 更新 Policy Model    │
└──────────────────────────────────────────────────┘
```

整个系统可以分成七个模块。

| 模块 | 功能 |
|---|---|
| Policy Model | 根据当前状态选择动作 |
| Environment | 模拟真实业务环境 |
| Tool Executor | 执行工具、超时重试 |
| Context Manager | 管理模型输入上下文 |
| Checkpoint Manager | 保存执行状态、支持恢复 |
| Rollout Manager | 收集训练轨迹 |
| GRPO Trainer | 计算损失并更新参数 |

---

## 三、运行与结果

[完整可运行程序](mini_agent_grpo.py) · [环境与运行说明](README.md)

### 实际运行结果

以下为 Python 3.9、PyTorch 2.2.2、CPU、随机种子 7 的一次实测。

```text
resume OK, ledger: 1
retry OK

step=0 score=0.156 loss=-0.000000 grad=0.974
step=3 score=0.953 loss=-0.000000 grad=0.526
step=7 score=1.000 loss=-0.000000 grad=0.000
step=15 score=1.000 loss=-0.000000 grad=0.000

A ['CHECK', 'REFUND'] 1
B ['CHECK', 'DENY'] 1
```

| 训练轮次 | 采样任务成功率 |
|---|---:|
| Step 0 | 15.6% |
| Step 3 | 95.3% |
| Step 7 | 100% |
| Step 15 | 100% |

模型从随机选择工具，逐渐学会了先查询订单，再根据查询结果决定下一步。

这里的 100% 仅代表这两个简单模拟任务当前批次的表现，无法说明模型在真实电商场景中的泛化能力。不同 PyTorch 版本的采样结果也可能略有差异。

---

## 四、Policy Model

先从最简单的模型结构开始。

```python
model = nn.Sequential(

    nn.Embedding(8, 8, padding_idx=0),

    nn.Flatten(),

    nn.Linear(W * 8, 3)
)
```

这里相当于实现了一个极小的策略网络。

### 4.1 用整数表示状态和动作

真实大模型需要将文本转换为 Token ID。

例如：

```text
请查询订单
    ↓
[234, 567, 889]
```

在这个简化环境里，我们直接定义 Token ID。

| Token ID | 含义 |
|---|---|
| 0 | PAD |
| 1 | 当前订单状态未知 |
| 2 | 符合退款条件 |
| 3 | 不符合退款条件 |
| 4 | 退款任务 |
| 5 | CHECK 动作 |
| 6 | REFUND 动作 |
| 7 | DENY 动作 |

第一步开始执行时：

```python
x = [4, 1, 0, 0, 0, 0]
```

含义：

```text
[退款任务, 状态未知, PAD, PAD, PAD, PAD]
```

模型执行 CHECK 后，订单 A 符合退款条件。

```python
x = [4, 2, 5, 2, 0, 0]
```

含义：

```text
[退款任务, 符合退款条件, CHECK, 符合退款条件, PAD, PAD]
```

这样我们就成功地把 Agent 环境状态转成了神经网络能够处理的输入。

---

### 4.2 模型是如何输出动作的？

```text
输入 Token IDs
[4, 2, 5, 2, 0, 0]
       │
       ▼
    Embedding
     [6, 8]
       │
       ▼
     Flatten
       [48]
       │
       ▼
     Linear
       [3]
       │
       ▼
    Softmax
       │
       ├── CHECK    0.05
       ├── REFUND   0.90
       └── DENY     0.05
```

维度变化：

| 步骤 | Shape |
|---|---|
| 输入 | `[B,6]` |
| Embedding | `[B,6,8]` |
| Flatten | `[B,48]` |
| Linear | `[B,3]` |
| 动作概率 | `[B,3]` |

真实 LLM 的区别在于它可以连续生成很多 Token，词表可能有十几万个 Token。

这里模型每次只生成一个动作，动作空间大小为 3。

从策略优化的角度来看，两者都可以建模为条件概率：

$$
\pi_\theta(a_t|s_t)
$$

即给定当前状态，模型选择某个动作的概率。

---

## 五、Agent Loop

整个系统最关键的就是 `run()` 函数。

把业务细节全部去掉，核心只剩下这些代码。

```python
while not done:

    context = build_context(state)

    action = policy(context)

    observation = execute(action)

    state.update(observation)

    save_checkpoint(state)
```

这就是一个 Agent 最基本的执行循环。

### 5.1 为什么需要 State？

看看我们的状态结构。

```python
state = {
    "oid": "A",
    "fact": 1,
    "trace": [],
    "pending": None,
    "reward": None
}
```

| 字段 | 含义 |
|---|---|
| oid | 当前订单 |
| fact | 当前已经确认的业务事实 |
| trace | 历史执行轨迹 |
| pending | 正在等待执行或确认的动作 |
| reward | 最终奖励，None 表示未结束 |

执行第一步查询后，可能变成：

```python
state = {
    "oid": "A",
    "fact": 2,
    "trace": [
        [
            [4, 1, 0, 0, 0, 0],
            0,
            -1.0986,
            2
        ]
    ],
    "pending": None,
    "reward": None
}
```

执行退款后：

```python
state = {
    "oid": "A",
    "fact": 2,
    "trace": [
        [
            [4, 1, 0, 0, 0, 0],
            0,
            -1.0986,
            2
        ],
        [
            [4, 2, 5, 2, 0, 0],
            1,
            -0.3567,
            2
        ]
    ],
    "pending": None,
    "reward": 1
}
```

现在一条完整的 Rollout 轨迹就收集完成了。

---

### 5.2 为什么需要 pending？

注意下面这段代码：

```python
if s["pending"] is None:

    x = context(s)

    a, lp = choose(x)

    s["pending"] = [x, a, lp]

    save(db, rid, s)
```

这段代码是整个 Harness 可靠性设计的一个重点。

假设模型已经决定执行退款，接下来发生了系统故障。

如果没有保存 pending：

```text
模型决定退款
    ↓
退款执行成功
    ↓
系统崩溃
    ↓
服务重新启动
    ↓
模型重新做决策
    ↓
可能再次退款，也可能做出其他决策
```

保存 pending 后：

```text
模型决定退款
    ↓
保存待执行动作
    ↓
执行退款
    ↓
系统崩溃
    ↓
恢复 pending
    ↓
恢复同一个动作
    ↓
通过幂等机制避免重复退款
```

这就是为什么 Agent Harness 需要记录动作执行前的状态。

---

## 六、工具调用与并发

### 6.1 为什么使用 asyncio.gather？

```python
async def check(oid):

    status, allowed = await asyncio.gather(

        retry(
            lambda: read_tool("order", oid)
        ),

        retry(
            lambda: read_tool("rule", oid)
        )
    )
```

这里有两个独立工具：

```text
                  CHECK
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
       查询订单              查询规则
          │                   │
          └─────────┬─────────┘
                    ▼
               计算是否符合
```

假设：

- 查询订单需要 200 ms。
- 查询规则需要 300 ms。

串行调用理论耗时：

$$
200+300=500ms
$$

并行调用在忽略调度等开销时约为：

$$
\max(200,300)=300ms
$$

在实际 Agent 系统中，大量时间可能消耗在模型推理和外部工具等待上，并行执行独立工具是降低延迟的重要手段。

### 6.2 为什么传入 lambda？

```python
retry(lambda: read_tool("order", oid))
```

这是因为每次重试都需要创建一个新的协程对象。

```python
# 每次调用都会重新创建协程
fn()
```

如果直接传入一个已经执行过的协程对象，重试时可能出现：

```text
RuntimeError: cannot reuse already awaited coroutine
```

### 6.3 为什么退款接口没有使用普通 Retry？

因为退款具有业务副作用。

我们把工具分成两类：

| 工具类型 | 重试策略 |
|---|---|
| 查询订单 | 临时错误可以重试 |
| 查询库存 | 临时错误可以重试 |
| 查询物流 | 临时错误可以重试 |
| 退款 | 业务幂等和结果核查 |
| 创建订单 | 业务幂等和结果核查 |
| 发送消息 | 去重和发送结果核查 |

这也是面试官很容易继续追问的地方。

---

## 七、Context Manager

代码如下：

```python
def context(s):

    ids = [4, s["fact"]]

    for x, a, lp, obs in s["trace"][-2:]:

        ids += [5 + a, obs]

    return ids + [0] * (W - len(ids))
```

这里实际上实现了一个非常简单的上下文管理策略。

```text
固定上下文
├── 当前任务
└── 已确认的关键事实

动态上下文
├── 最近一次动作和观察
└── 上一次动作和观察
```

假设 Agent 连续调用了三次 CHECK。

完整执行日志：

```text
CHECK → 符合退款
CHECK → 符合退款
CHECK → 符合退款
```

实际送入模型的上下文：

```text
[退款任务, 符合退款, CHECK, 符合退款, CHECK, 符合退款]
```

更早的历史虽然已经移出模型输入，仍然存储在 `trace` 中。

这里有一个非常重要的工程设计：

**Agent 的完整状态和模型当前可见的上下文应该分开管理。**

```text
Agent State
│
├── 完整执行日志
├── 用户原始任务
├── 已确认的事实
├── 工具原始输出
├── 中间产物
├── 任务执行计划
└── 历史决策
       │
       ▼
Context Manager
       │
       ▼
有限长度的模型上下文
```

真实 Agent 可以进一步增加：

- 历史摘要。
- Memory Retrieval。
- 上下文优先级。
- 工具输出截断。
- Token Budget。
- 上下文压缩。
- 文件和大型数据的外部存储。

---

## 八、Checkpoint 和幂等

这里使用了两张 SQLite 表。

### 8.1 任务状态表

```sql
CREATE TABLE runs (
    id TEXT PRIMARY KEY,
    data TEXT NOT NULL
);
```

负责记录：

```text
当前执行到哪一步？
当前执行了哪些动作？
有没有等待恢复的动作？
当前任务是否完成？
```

### 8.2 模拟退款账本

```sql
CREATE TABLE ledger (
    sandbox TEXT,
    oid TEXT,
    PRIMARY KEY(sandbox, oid)
);
```

这里通过联合主键保证同一模拟环境的同一订单只能产生一笔记录。

```python
db.execute(
    """
    INSERT OR IGNORE
    INTO ledger VALUES (?, ?)
    """,
    (rid, oid)
)
```

由于强化学习需要对同一个订单进行多次独立采样，每条 Rollout 都拥有独立的模拟环境，所以使用 `rid` 作为 sandbox。

真实业务服务应该使用稳定的业务操作 ID，不能依赖每次重新生成的 Rollout ID 来保障幂等。

### 8.3 中断恢复测试

代码主动模拟了一次：

```text
CHECK 成功
    ↓
REFUND 写入账本成功
    ↓
主动抛出 Crash
    ↓
重新调用 run()
    ↓
恢复 pending
    ↓
再次尝试写入相同操作
    ↓
SQLite 唯一主键阻止重复记录
```

实际结果：

```text
resume OK, ledger: 1
```

需要注意，这份代码默认使用内存数据库，测试的是执行流程中断后的恢复。

如果需要支持 Python 进程退出后的数据持久化，可以将：

```python
db = open_db(":memory:")
```

改为：

```python
db = open_db("agent.db")
```

同时需要为每次独立训练分配新的实验 ID，并保存模型参数、优化器和采样版本，避免新的训练误用上一次实验的缓存轨迹。

---

## 九、Rollout 数据采集

这是连接 Agent Harness 和模型训练的核心。

### 9.1 一条 Rollout 包含什么？

在代码中：

```python
s["trace"].append([
    x,
    a,
    lp,
    s["fact"]
])
```

每一步记录四个字段：

| 字段 | 符号 | 含义 |
|---|---|---|
| Context | $s_t$ | 做决策时模型真正看到的上下文 |
| Action | $a_t$ | 模型采样出的动作 |
| Old Log Probability | $\log\pi_{old}$ | 当时选择这个动作的对数概率 |
| Observation | $o_t$ | 环境返回的结果 |

最后整条轨迹有一个 Reward。

例如：

```python
trajectory = {

    "trace": [

        {
            "context": [4, 1, 0, 0, 0, 0],
            "action": 0,
            "old_logp": -1.0986,
            "observation": 2
        },

        {
            "context": [4, 2, 5, 2, 0, 0],
            "action": 1,
            "old_logp": -0.3567,
            "observation": 2
        }
    ],

    "reward": 1
}
```

### 9.2 为什么采样时使用 no_grad？

```python
@torch.no_grad()
def sample(model, x):
```

因为 Rollout 阶段只需要执行策略、记录输出和概率。

如果在 Rollout 过程中一直保留计算图：

- 显存消耗会显著增加。
- 多轮 Agent 交互会进一步扩大计算图。
- 工具执行过程中还需要等待外部环境。
- 采样与训练难以分离。

所以我们在训练阶段重新执行 Forward，构建需要反向传播的计算图。

```text
Rollout 阶段

Policy Model
    ↓
no_grad 推理
    ↓
保存 Context、Action、Old LogP


Training 阶段

保存的 Context、Action
    ↓
当前 Policy Forward
    ↓
重新计算 New LogP
    ↓
GRPO Loss
    ↓
Backward
```

### 9.3 为什么要保存 Old Log Probability？

假设采样时：

```text
CHECK    = 0.3
REFUND   = 0.5
DENY     = 0.2
```

模型选择了 REFUND。

那么：

$$
\log\pi_{old}(REFUND)=\log(0.5)
$$

更新后当前策略变成：

```text
CHECK    = 0.2
REFUND   = 0.7
DENY     = 0.1
```

新的动作概率：

$$
\log\pi_\theta(REFUND)=\log(0.7)
$$

重要性采样比率：

$$
\rho=\frac{0.7}{0.5}=1.4
$$

代码写成：

```python
ratio = (new - old).exp()
```

因为：

$$
e^{\log p-\log q}=\frac pq
$$

更新前，使用保存的上下文和动作重算 LogP，与采样值对比。可运行 [一致性测试](test_capstone.py) 检查两者在浮点误差范围内一致。

这个检查在真实 RL 训练系统中也非常有价值。

---

## 十、GRPO 训练

这部分是整个综合题里最重要的算法内容。

### 10.1 同一个 Prompt 采样 G 条轨迹

代码：

```python
for oid in ORDERS:

    for j in range(G):

        s = await run(...)

        rows.append(s)
```

假设：

```python
B = 2
G = 4
```

那么得到：

```text
订单 A
├── CHECK → REFUND   Reward=1
├── CHECK → DENY     Reward=0
├── REFUND           Reward=0
└── CHECK → REFUND   Reward=1

订单 B
├── CHECK → DENY     Reward=1
├── CHECK → REFUND   Reward=0
├── DENY             Reward=0
└── REFUND           Reward=0
```

对应 Reward Tensor：

```python
rewards = torch.tensor([
    [1., 0., 0., 1.],
    [1., 0., 0., 0.]
])
```

Shape：

```text
[B, G] = [2, 4]
```

---

### 10.2 计算组内 Advantage

```python
adv = (
    r - r.mean(1, keepdim=True)
) / (
    r.std(
        1,
        keepdim=True,
        unbiased=False
    ) + 1e-6
)
```

公式：

$$
A_i=\frac{R_i-\mu_g}{\sigma_g+\epsilon}
$$

### 订单 A

```text
Reward = [1, 0, 0, 1]

Mean = 0.5

Std = 0.5
```

计算得到：

```text
Advantage = [1, -1, -1, 1]
```

### 订单 B

```text
Reward = [1, 0, 0, 0]

Mean = 0.25

Std ≈ 0.433
```

计算得到：

```text
Advantage ≈ [1.732, -0.577, -0.577, -0.577]
```

合并后：

```python
advantages = [
    [1.000, -1.000, -1.000, 1.000],
    [1.732, -0.577, -0.577, -0.577]
]
```

直观上：

- Advantage 大于 0，希望增加这条轨迹中动作的生成概率。
- Advantage 小于 0，希望降低这条轨迹中动作的生成概率。
- Advantage 等于 0，该轨迹没有来自这个奖励项的策略梯度信号。

---

### 10.3 为什么必须按组计算？

假设不同任务难度差异很大。

```text
简单任务 A：
Reward = [0.9, 0.8, 0.9, 1.0]

困难任务 B：
Reward = [0.1, 0.2, 0.1, 0.4]
```

如果直接在整个 Batch 上计算平均值，困难任务中的最好结果 0.4 也可能获得负优势。

组内比较可以识别出：

```text
任务 A 的 1.0 是相对优秀的回答。
任务 B 的 0.4 也是相对优秀的回答。
```

因此代码中必须明确：

```python
r = r.view(-1, G)

mean = r.mean(dim=1, keepdim=True)
```

这里要求相同 Prompt 的 G 条轨迹连续排列。

如果使用异步 Rollout，返回顺序被打乱，就必须根据 Prompt ID 重新分组，不能直接 `view()`。

这也是非常好的面试追问。

---

## 十一、不同长度的 Agent 轨迹怎么训练？

这是 Agentic RL 和普通单轮问答训练之间的一个重要区别。

假设采样得到了三条轨迹：

```text
轨迹 1：CHECK → REFUND
轨迹 2：DENY
轨迹 3：CHECK → CHECK → DENY
```

长度分别为：

```python
[2, 1, 3]
```

GPU 并行训练时需要组成规则的 Tensor。

于是进行 Padding：

```text
Action Tensor

[
  [CHECK, REFUND, PAD],
  [DENY,  PAD,    PAD],
  [CHECK, CHECK,  DENY]
]
```

对应 Mask：

```python
mask = torch.tensor([
    [1, 1, 0],
    [1, 0, 0],
    [1, 1, 1]
])
```

实际代码中用 0 填充 Action，因此需要依靠 Mask 来区分真实的 CHECK 动作和 Padding。

```python
gain * mask
```

确保 Padding 不参与最终损失。

### 训练时各个 Tensor 的形状

假设：

```python
B = 2
G = 32
T = 4
W = 6
```

| Tensor | Shape | 含义 |
|---|---|---|
| x | `[64,4,6]` | 每个动作对应的上下文 |
| a | `[64,4]` | 每一步选择的动作 |
| old | `[64,4]` | 采样时 LogP |
| mask | `[64,4]` | 有效动作位置 |
| r | `[2,32]` | 任务奖励 |
| adv | `[64,1]` | 每条轨迹的优势 |
| logits | `[64,4,3]` | 当前策略的动作分数 |
| new | `[64,4]` | 当前策略 LogP |
| ratio | `[64,4]` | 重要性采样比率 |
| loss | `[]` | 最终标量损失 |

检查形状时，请注意 G 只用于组内比较，T 对应各轨迹在本批次中补齐后的长度。

---

## 十二、如何取出模型实际选择的动作概率？

代码：

```python
new = F.log_softmax(
    logits,
    dim=-1
).gather(
    -1,
    a.unsqueeze(-1)
).squeeze(-1)
```

假设两个时间步的动作概率是：

```python
probs = torch.tensor([
    [0.7, 0.2, 0.1],
    [0.1, 0.8, 0.1]
])
```

模型实际采取的动作：

```python
actions = torch.tensor([0, 1])
```

我们只需要：

```text
第一步动作 CHECK  的概率 = 0.7
第二步动作 REFUND 的概率 = 0.8
```

所以：

```python
selected_probs = probs.gather(
    -1,
    actions.unsqueeze(-1)
)
```

得到：

```python
tensor([
    [0.7],
    [0.8]
])
```

对应的 LogP 为：

```python
[-0.3567, -0.2231]
```

真实大模型训练的逻辑完全类似，只是最后一维变成了词表大小：

```text
小型 Agent：
[B, T, 3]

真实 LLM：
[B, T, 151936]
```

---

## 十三、为什么 GRPO Loss 要使用 Clip？

核心代码：

```python
gain = torch.minimum(

    ratio * adv,

    ratio.clamp(
        1-eps,
        1+eps
    ) * adv
)
```

假设：

```python
eps = 0.2
```

那么 Clip 的范围是：

```text
[0.8, 1.2]
```

#### 情况一：正确动作

假设：

```text
Advantage = 1
ratio = 1.5
```

计算：

```text
未裁剪收益 = 1.5 × 1 = 1.5
裁剪后收益 = 1.2 × 1 = 1.2

min = 1.2
```

避免模型为了提高正确动作的概率，一次更新过大。

#### 情况二：错误动作

假设：

```text
Advantage = -1
ratio = 0.5
```

计算：

```text
未裁剪收益 = 0.5 × (-1) = -0.5
裁剪后收益 = 0.8 × (-1) = -0.8

min = -0.8
```

避免一次性过度压低动作概率。

### 为什么使用 minimum？

PPO 的 Clip 目标会选取相对保守的收益估计。它限制继续沿有利方向扩大比率所带来的额外收益，同时保留对不利策略变化的惩罚。

---

## 十四、为什么打印的 Loss 接近 0？

先回看每批第一次更新前的输出。

```text
step=0 score=0.156 loss=-0.000000 grad=0.974
step=3 score=0.953 loss=-0.000000 grad=0.526
step=7 score=1.000 loss=-0.000000 grad=0.000
```

为什么 Loss 是 0，模型还在学习？

**这是非常值得准备的一道 GRPO 面试题。**

### 14.1 第一次更新之前

当前模型就是之前采样时的模型。

因此：

$$
\pi_\theta=\pi_{old}
$$

所以：

$$
ratio=1
$$

同时，组内 Advantage 的平均值为 0。

假设：

```python
adv = torch.tensor([1., -1.])
```

那么：

```python
loss = -(1 * adv).mean()
```

自然得到：

```text
Loss = 0
```

### 14.2 Loss 为 0，梯度不一定为 0

举个最简单的数学例子。

$$
f(x)=x
$$

当：

$$
x=0
$$

此时：

$$
f(0)=0
$$

但是：

$$
f'(0)=1
$$

GRPO 同理，不同动作对应的概率梯度不同。

$$
\nabla_\theta L=
-\mathbb E\left[
A_t\nabla_\theta\log\pi_\theta(a_t|s_t)
\right]
$$

虽然 Advantage 平均值为 0，它与各动作的梯度乘积的平均值仍可能不为 0。

代码打印的是每批数据第一次更新前的 Loss，因此你会看到它接近 0。第二次使用相同轨迹更新时，策略已经发生变化，Loss 可以变成非零值。

### 14.3 为什么第七轮之后 Grad 也变成 0？

因为此时采样出来的所有任务都成功了。

```text
Reward = [1, 1, 1, 1, ...]
```

那么：

```text
Mean = 1
Std  = 0
```

于是：

$$
A_i=\frac{1-1}{0+\epsilon}=0
$$

整个组都没有奖励差异，自然没有新的策略梯度信号。

这也解释了为什么真实 GRPO 训练中会重视：

- Reward 方差。
- 有效采样组比例。
- 动态采样。
- 难度分级。
- Curriculum Learning。
- 探索能力。

---

## 十五、换成真实大模型，代码需要怎么改？

前面的代码采用三个离散动作，目的是方便你在本地快速跑通完整的训练过程。

如果要接入真实 LLM，例如 Qwen 或其他自回归模型，主要需要修改四个地方。

### 15.1 Policy Model 替换成 Causal LM

当前模型：

```python
model = nn.Sequential(
    nn.Embedding(8, 8),
    nn.Flatten(),
    nn.Linear(48, 3)
)
```

真实模型：

```python
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

tokenizer = AutoTokenizer.from_pretrained(
    model_path
)

model = AutoModelForCausalLM.from_pretrained(
    model_path
)
```

此处仅展示接口替换，需要实际模型文件和额外依赖。

### 15.2 Action 从一个 Token 变成多个 Token

当前：

```python
action = 0
```

真实模型生成：

```json
{
    "name": "get_order",
    "arguments": {
        "order_id": "A"
    }
}
```

这个函数调用可能由几十个 Token 组成。

因此需要保存：

```python
action = {
    "token_ids": [...],
    "token_logps": [...],
    "tool_name": "get_order",
    "arguments": {
        "order_id": "A"
    }
}
```

### 15.3 增加 Token 级别的 Loss Mask

真实轨迹：

```text
System:
    你是一个售后助手。

User:
    帮我处理退款。

Assistant:
    <tool_call>get_order(...)</tool_call>

Tool:
    订单已支付，尚未发货。

Assistant:
    <tool_call>refund(...)</tool_call>

Tool:
    退款成功。

Assistant:
    已为您成功处理退款。
```

对应训练 Mask：

| 内容 | Loss Mask |
|---|---:|
| System Prompt | 0 |
| User Query | 0 |
| Assistant Tool Call | 1 |
| Tool Result | 0 |
| Assistant Tool Call | 1 |
| Tool Result | 0 |
| Assistant Final Answer | 1 |

训练时重新计算：

```python
def get_token_logps(model, input_ids, attention_mask):

    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask
    ).logits

    logits = logits[:, :-1].float()

    targets = input_ids[:, 1:]

    log_probs = F.log_softmax(
        logits,
        dim=-1
    )

    selected = log_probs.gather(
        -1,
        targets.unsqueeze(-1)
    ).squeeze(-1)

    return selected
```

需要同步移动生成位置的 Mask：

```python
loss_mask = loss_mask[:, 1:]
```

最终：

```python
ratio = torch.exp(new_logps - old_logps)

s1 = ratio * advantage

s2 = ratio.clamp(
    0.8, 1.2
) * advantage

loss = -(
    torch.minimum(s1, s2) * loss_mask
).sum() / loss_mask.sum().clamp_min(1)
```

最后这段采用整个 Batch 的有效 Token 归一化，与前面完整代码采用的按轨迹归一化有所不同。两者对长短回答的权重不同，训练时要明确选择。

另外，如果 Rollout 使用了上下文压缩或截断，训练时必须重建每一步模型实际看到的上下文。直接拼接全部历史消息可能导致行为策略概率和训练概率不一致。

### 15.4 从同步 Rollout 演进到异步 Rollout

当前代码中工具可以并发执行，但轨迹采样是顺序执行的。

实际系统可以进一步设计成：

```text
                    Task Queue
                         │
         ┌───────────────┼───────────────┐
         ▼               ▼               ▼
    Rollout 1        Rollout 2       Rollout 3
         │               │               │
         ▼               ▼               ▼
    Environment     Environment     Environment
         │               │               │
         └───────────────┼───────────────┘
                         ▼
                  Trajectory Buffer
                         │
                         ▼
                   Reward Service
                         │
                         ▼
                      Trainer
                         │
                         ▼
                   Weight Sync
                         │
                         └──→ Rollout Workers
```

这时需要额外解决：

- 采样策略版本管理。
- Rollout 和 Trainer 的参数同步。
- 过旧轨迹过滤。
- 长尾任务阻塞。
- 环境的独立性与隔离。
- 同一 Prompt 的轨迹重新分组。
- 推理引擎与训练引擎的概率一致性。

---

## 十六、面试官可能继续追问的 10 个问题

| 追问 | 标准回答要点 |
|---|---|
| 为什么需要保存每一步的上下文？ | 训练时需要重建行为策略实际看到的状态 |
| 为什么 Rollout 不保留计算图？ | 降低显存消耗，实现采样与训练解耦 |
| 为什么工具返回不计算 Loss？ | 工具输出由环境产生，不是策略采样动作 |
| 为什么要保存 Old LogP？ | 计算重要性采样比率，支持旧轨迹上的策略更新 |
| 为什么不用 Reward 直接训练？ | 组内相对优势提供基线，有助于降低估计方差 |
| 为什么 GRPO Loss 接近 0？ | 初始 Ratio 为 1，组内优势均值为 0，但梯度可能非零 |
| 工具调用超时怎么办？ | 区分读写操作，使用有限重试、幂等和结果核查 |
| 如何处理长轨迹？ | 上下文压缩、有效 Token Mask、明确长度归一化策略 |
| 如何解决 Reward Hacking？ | 环境真实结果校验、独立评测、异常轨迹分析 |
| 如何解决多轮信用分配？ | 过程奖励、Reward-to-Go、Value Model 或分阶段优势估计 |

---

## 十七、如果面试现场只有 60 分钟，怎么写？

真实面试时，你不需要把上面所有工程细节全部重新实现一遍。

可以按下表分配时间。

| 时间 | 内容 |
|---|---|
| 0～5 分钟 | 定义 State、Action、Trajectory 数据结构 |
| 5～15 分钟 | 实现 Agent Loop |
| 15～25 分钟 | 实现并行工具调用、重试和异常处理 |
| 25～35 分钟 | 实现 Context Manager、Checkpoint |
| 35～45 分钟 | 实现 Group Rollout 和训练数据构造 |
| 45～55 分钟 | 实现 GRPO Loss |
| 55～60 分钟 | 测试边界条件、解释生产优化方案 |

如果你只能记住一份核心代码，可以先复述下面的整体结构。

```python
for step in range(training_steps):

    trajectories = []

    # 1. 采样阶段
    for prompt in prompts:

        group = []

        for _ in range(group_size):

            state = env.reset(prompt)

            trace = []

            while not state.done:

                context = build_context(state)

                action, old_logp = policy.sample(context)

                observation = execute(action)

                trace.append(
                    (context, action, old_logp)
                )

                state.update(observation)

            reward = evaluate(state)

            group.append((trace, reward))

        # 2. 组内优势估计
        advantages = normalize_rewards(group)

        trajectories.extend(
            attach_advantages(group, advantages)
        )

    # 3. 训练阶段
    batch = collate(trajectories)

    new_logps = policy.compute_logps(batch)

    ratio = torch.exp(
        new_logps - batch.old_logps
    )

    loss = grpo_loss(
        ratio,
        batch.advantages,
        batch.mask
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()
```

这最后一段是为了方便记忆的伪代码，前面的完整程序可以直接运行。

---

### 四个组件的分工

| 组件 | 负责解决的问题 |
|---|---|
| Policy | 下一步应该做什么？ |
| Harness | 如何可靠地执行这个动作？ |
| Environment | 这个动作产生了什么结果？ |
| Trainer | 如何让模型下次做得更好？ |
