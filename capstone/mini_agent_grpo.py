"""仅使用本地模拟订单和内存 SQLite，运行方法见 README.md。"""

import asyncio
import json
import sqlite3

import torch
from torch import nn
import torch.nn.functional as F


# ============================================================
# 1. 全局配置
# ============================================================

CHECK, REFUND, DENY = range(3)

ORDERS = {
    "A": "paid",
    "B": "shipped"
}

W = 6       # 上下文长度
G = 32      # 每个任务采样的轨迹数量
LIMIT = 4   # 每条轨迹最大执行步数


# ============================================================
# 2. Checkpoint Manager
# ============================================================

def open_db(path):
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            id TEXT PRIMARY KEY,
            data TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS ledger (
            sandbox TEXT,
            oid TEXT,
            PRIMARY KEY(sandbox, oid)
        );
    """)
    return db


def save(db, rid, s):
    """原子保存当前任务状态。"""
    with db:
        db.execute(
            "INSERT OR REPLACE INTO runs VALUES (?, ?)",
            (rid, json.dumps(s))
        )


def load(db, rid, oid):
    """读取任务状态，没有记录则初始化。"""
    row = db.execute(
        "SELECT data FROM runs WHERE id=?",
        (rid,)
    ).fetchone()
    if row:
        s = json.loads(row[0])
        if s["oid"] != oid:
            raise ValueError(
                "run id belongs to another order"
            )
        return s
    return dict(
        oid=oid,
        fact=1,
        trace=[],
        pending=None,
        reward=None
    )


# ============================================================
# 3. Context Manager
# ============================================================

def context(s):
    # Token 定义
    # 0 = PAD
    # 1 = 订单状态未知
    # 2 = 符合退款规则
    # 3 = 不符合退款规则
    # 4 = 退款任务
    # 5 = CHECK
    # 6 = REFUND
    # 7 = DENY
    ids = [4, s["fact"]]
    # 只保留最近两轮完整的动作和观察
    for x, a, lp, obs in s["trace"][-2:]:
        ids += [5 + a, obs]
    # Padding 到固定长度
    return ids + [0] * (W - len(ids))


# ============================================================
# 4. 模拟业务工具
# ============================================================

async def read_tool(name, oid):
    # 模拟异步 IO
    await asyncio.sleep(0)
    if name == "order":
        return ORDERS[oid]
    # 允许退款的订单状态
    if name == "rule":
        return {"paid"}
    raise ValueError("unknown read tool")


# ============================================================
# 5. 工具超时与重试
# ============================================================

async def retry(fn, attempts=3):
    for i in range(attempts):
        try:
            return await asyncio.wait_for(
                fn(),
                timeout=1
            )
        except (
            asyncio.TimeoutError,
            ConnectionError
        ):
            if i + 1 == attempts:
                raise
            # 指数退避
            await asyncio.sleep(
                0.01 * 2**i
            )


# ============================================================
# 6. 并行工具调用
# ============================================================

async def check(oid):
    status, allowed = await asyncio.gather(
        retry(
            lambda: read_tool("order", oid)
        ),
        retry(
            lambda: read_tool("rule", oid)
        )
    )
    return 2 if status in allowed else 3


# ============================================================
# 7. 模拟系统崩溃
# ============================================================

class Crash(Exception):
    pass


# ============================================================
# 8. Policy Model 采样
# ============================================================

@torch.no_grad()
def sample(model, x):
    # [1, W] -> [1, 3]
    logits = model(
        torch.tensor([x])
    )[0]
    # 构造分类分布
    d = torch.distributions.Categorical(
        logits=logits
    )
    # 从策略分布采样动作
    a = d.sample()
    # 保存采样时的 log probability
    return a.item(), d.log_prob(a).item()


# ============================================================
# 9. 核心 Agent Loop
# ============================================================

async def run(
    db,
    rid,
    oid,
    choose,
    crash=False
):
    # 从 Checkpoint 恢复
    s = load(db, rid, oid)
    while s["reward"] is None:
        # -------------------------------------
        # 9.1 如果没有待执行动作，则调用模型
        # -------------------------------------
        if s["pending"] is None:
            x = context(s)
            a, lp = choose(x)
            # 动作执行前就保存
            s["pending"] = [x, a, lp]
            save(db, rid, s)
        # -------------------------------------
        # 9.2 读取待执行动作
        # -------------------------------------
        x, a, lp = s["pending"]
        # -------------------------------------
        # 9.3 执行工具
        # -------------------------------------
        if a == CHECK:
            s["fact"] = await check(oid)
        elif a == REFUND:
            # 模型不能绕过业务校验
            if (
                s["fact"] == 2
                and ORDERS[oid] == "paid"
            ):
                # SQLite 唯一键保证模拟退款幂等
                with db:
                    db.execute(
                        """
                        INSERT OR IGNORE
                        INTO ledger VALUES (?, ?)
                        """,
                        (rid, oid)
                    )
                # 模拟退款成功但状态尚未保存时崩溃
                if crash:
                    raise Crash()
                s["reward"] = 1
            else:
                s["reward"] = 0
        elif a == DENY:
            s["reward"] = int(
                s["fact"] == 3
                and ORDERS[oid] != "paid"
            )
        else:
            raise ValueError("unknown action")
        # -------------------------------------
        # 9.4 保存执行轨迹
        # -------------------------------------
        s["trace"].append([
            x,            # 当前上下文
            a,            # 实际动作
            lp,           # 行为策略 log probability
            s["fact"]     # 环境观察
        ])
        s["pending"] = None
        # -------------------------------------
        # 9.5 最大执行步数限制
        # -------------------------------------
        if (
            len(s["trace"]) >= LIMIT
            and s["reward"] is None
        ):
            s["reward"] = 0
        # -------------------------------------
        # 9.6 保存 Checkpoint
        # -------------------------------------
        save(db, rid, s)
    return s


# ============================================================
# 10. GRPO Loss
# ============================================================

def loss_fn(model, rows, eps=0.2):
    # 总轨迹数
    n = len(rows)
    # 当前 Batch 中最长轨迹
    t = max(
        len(s["trace"]) for s in rows
    )
    # -----------------------------------------
    # 10.1 构造 Padding 后的训练数据
    # -----------------------------------------
    x = torch.zeros(
        n, t, W, dtype=torch.long
    )
    a = torch.zeros(
        n, t, dtype=torch.long
    )
    old = torch.zeros(n, t)
    mask = torch.zeros(n, t)
    for i, s in enumerate(rows):
        for j, (ctx, action, lp, obs) in enumerate(
            s["trace"]
        ):
            x[i, j] = torch.tensor(ctx)
            a[i, j] = action
            old[i, j] = lp
            mask[i, j] = 1
    # -----------------------------------------
    # 10.2 获取 Reward
    # -----------------------------------------
    r = torch.tensor(
        [s["reward"] for s in rows],
        dtype=torch.float32
    )
    # [B*G] -> [B, G]
    r = r.view(-1, G)
    # -----------------------------------------
    # 10.3 组内 Advantage
    # -----------------------------------------
    adv = (
        r - r.mean(1, keepdim=True)
    ) / (
        r.std(
            1,
            keepdim=True,
            unbiased=False
        ) + 1e-6
    )
    # [B,G] -> [B*G,1]
    adv = adv.reshape(n, 1)
    # -----------------------------------------
    # 10.4 当前 Policy 重新计算动作概率
    # -----------------------------------------
    logits = model(
        x.reshape(-1, W)
    ).view(n, t, 3)
    new = F.log_softmax(
        logits,
        dim=-1
    ).gather(
        -1,
        a.unsqueeze(-1)
    ).squeeze(-1)
    # -----------------------------------------
    # 10.5 重要性采样
    # -----------------------------------------
    ratio = (new - old).exp()
    # -----------------------------------------
    # 10.6 PPO-style Clip
    # -----------------------------------------
    gain = torch.minimum(
        ratio * adv,
        ratio.clamp(
            1-eps,
            1+eps
        ) * adv
    )
    # -----------------------------------------
    # 10.7 Mask + 按轨迹归一化
    # -----------------------------------------
    loss = -(
        (gain * mask).sum(1)
        / mask.sum(1)
    ).mean()
    return loss, r.mean().item()


# ============================================================
# 11. 测试断点恢复和失败重试
# ============================================================

async def test(db):
    # 强制执行 CHECK -> REFUND
    actions = iter([CHECK, REFUND])
    choose = lambda x: (next(actions), 0.0)
    try:
        await run(
            db,
            "demo",
            "A",
            choose,
            crash=True
        )
    except Crash:
        pass
    # 验证崩溃时仍然保留待执行动作
    assert (
        load(db, "demo", "A")["pending"][1]
        == REFUND
    )
    # 从断点恢复
    s = await run(
        db,
        "demo",
        "A",
        choose
    )
    count = db.execute(
        """
        SELECT COUNT(*)
        FROM ledger
        WHERE sandbox='demo'
        """
    ).fetchone()[0]
    # 恢复后仍然只有一笔模拟退款
    assert count == 1
    assert s["reward"] == 1
    print("resume OK, ledger:", count)
    # -----------------------------------------
    # 测试失败重试
    # -----------------------------------------
    attempts = 0
    async def flaky():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError()
        return 42
    result = await retry(flaky)
    assert result == 42
    assert attempts == 3
    print("retry OK")


# ============================================================
# 12. Training Loop
# ============================================================

async def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    # 内存数据库，每次运行相互独立
    db = open_db(":memory:")
    # 先测试 Harness
    await test(db)
    # -----------------------------------------
    # 12.1 初始化 Policy Model
    # -----------------------------------------
    model = nn.Sequential(
        nn.Embedding(
            8,
            8,
            padding_idx=0
        ),
        nn.Flatten(),
        nn.Linear(W * 8, 3)
    )
    # 初始化为均匀动作分布
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.03
    )
    # -----------------------------------------
    # 12.2 采样 + 强化学习训练
    # -----------------------------------------
    for step in range(16):
        rows = []
        # 每个订单各采样 G 条轨迹
        for oid in ORDERS:
            for j in range(G):
                rid = f"{step}-{oid}-{j}"
                s = await run(
                    db,
                    rid,
                    oid,
                    lambda x: sample(model, x)
                )
                rows.append(s)
        # 同一批轨迹更新两次
        for epoch in range(2):
            loss, score = loss_fn(
                model,
                rows
            )
            optimizer.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )
            if (
                epoch == 0
                and step in (0, 3, 7, 15)
            ):
                print(
                    f"step={step} "
                    f"score={score:.3f} "
                    f"loss={loss.item():.6f} "
                    f"grad={norm.item():.3f}"
                )
            optimizer.step()
    # -----------------------------------------
    # 12.3 使用贪心策略评估
    # -----------------------------------------
    def greedy(x):
        with torch.no_grad():
            y = model(
                torch.tensor([x])
            )[0]
            a = y.argmax()
            return (
                a.item(),
                y.log_softmax(0)[a].item()
            )
    names = [
        "CHECK",
        "REFUND",
        "DENY"
    ]
    for oid in ORDERS:
        s = await run(
            db,
            "eval-" + oid,
            oid,
            greedy
        )
        print(
            oid,
            [names[z[1]] for z in s["trace"]],
            s["reward"]
        )
    db.close()


# ============================================================
# 13. 程序入口
# ============================================================

if __name__ == "__main__":
    asyncio.run(main())
