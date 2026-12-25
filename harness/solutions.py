"""A01–A12 Agent Harness 手写题。模型、工具等接口示例见 test_harness.py。"""

import asyncio
import json
import random
from math import comb

import numpy as np
from pydantic import BaseModel, ConfigDict


# A01 · ReAct Agent Loop
def run_agent(query, llm, tools, max_steps=10):

    messages = [
        {"role": "user", "content": query}
    ]

    for step in range(max_steps):

        response = llm.chat(
            messages=messages,
            tools=tools.schemas()
        )

        # 保存模型原始响应，包括 tool_calls
        messages.append(response)

        calls = response.get("tool_calls", [])

        # 没有工具调用，结束本轮任务
        if not calls:
            return {
                "status": "finished",
                "answer": response.get("content"),
                "steps": step + 1
            }

        for call in calls:

            try:
                result = tools.execute(
                    call["name"],
                    call["arguments"]
                )

            except (ValueError, KeyError):

                result = {
                    "error": "invalid_tool_request"
                }

            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(
                    result, ensure_ascii=False
                )
            })

    return {
        "status": "max_steps_exceeded"
    }


# A02 · Tool Registry
class ToolRegistry:

    def __init__(self):
        self.tools = {}

    def register(self, name, description, schema):

        def decorator(func):

            if name in self.tools:
                raise ValueError("duplicate tool")

            self.tools[name] = {
                "func": func,
                "description": description,
                "schema": schema
            }

            return func

        return decorator

    def schemas(self):

        return [
            {
                "name": name,
                "description": tool["description"],
                "parameters":
                    tool["schema"].model_json_schema()
            }
            for name, tool in self.tools.items()
        ]

    def execute(self, name, args):

        if name not in self.tools:
            raise ValueError("unknown tool")

        tool = self.tools[name]

        params = tool["schema"].model_validate(args)

        return tool["func"](**params.model_dump())


registry = ToolRegistry()


class OrderArgs(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    order_id: int


@registry.register(
    "get_order",
    "查询订单信息",
    OrderArgs
)
def get_order(order_id):

    return {
        "order_id": order_id,
        "status": "已发货"
    }


# A03 · 并行工具调用
async def run_tools(calls, execute, concurrency=3):

    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(call):

        async with semaphore:

            try:

                result = await asyncio.wait_for(
                    execute(call),
                    timeout=5
                )

                return {
                    "id": call["id"],
                    "result": result
                }

            except asyncio.TimeoutError:

                return {
                    "id": call["id"],
                    "error": "timeout"
                }

            except Exception:

                return {
                    "id": call["id"],
                    "error": "tool_failed"
                }

    return await asyncio.gather(
        *(run_one(call) for call in calls)
    )


# A04 · 超时与重试
class TransientError(Exception):
    pass


async def retry_read(
    func,
    attempts=3,
    timeout=5,
    base_delay=0.5
):

    if attempts < 1:
        raise ValueError("attempts must be positive")
    for i in range(attempts):

        try:

            return await asyncio.wait_for(
                func(),
                timeout=timeout
            )

        except (
            asyncio.TimeoutError,
            TransientError
        ):

            if i == attempts - 1:
                raise

            delay = min(
                10,
                base_delay * (2 ** i)
            )

            await asyncio.sleep(
                random.uniform(0, delay)
            )


# A05 · Context Manager
def build_context(
    system,
    task,
    turns,
    count,
    summarize,
    max_tokens=32768,
    reserve=4096
):

    budget = max_tokens - reserve

    fixed = [system, task]

    if count(fixed) > budget:
        raise ValueError("fixed context too large")

    recent = []
    split = len(turns)

    for i in range(len(turns) - 1, -1, -1):

        candidate = turns[i] + recent

        if count(fixed + candidate) > budget:
            break

        recent = candidate
        split = i

    if split == 0:
        return fixed + recent

    # 为摘要额外腾出空间
    while split < len(turns):

        remaining = budget - count(fixed + recent)

        if remaining >= 512:
            break

        recent = recent[len(turns[split]):]
        split += 1

    remaining = budget - count(fixed + recent)

    if remaining <= 0:
        raise ValueError("no summary budget")

    summary = summarize(
        turns[:split],
        max_tokens=remaining
    )

    messages = fixed + [summary] + recent

    if count(messages) > budget:
        raise ValueError("summary exceeds budget")

    return messages


# A06 · Agent Memory
class Memory:

    def __init__(self, embed):

        self.embed = embed
        self.data = []

    def vector(self, text):

        v = np.asarray(
            self.embed(text), dtype=float
        )

        return v / max(
            np.linalg.norm(v), 1e-12
        )

    def add(self, user_id, text):

        self.data.append({
            "user_id": user_id,
            "text": text,
            "vector": self.vector(text)
        })

    def search(self, user_id, query, k=5):

        q = self.vector(query)

        candidates = [
            item for item in self.data
            if item["user_id"] == user_id
        ]

        ranked = sorted(
            candidates,
            key=lambda item: q @ item["vector"],
            reverse=True
        )

        return [
            item["text"] for item in ranked[:k]
        ]


# A07 · Agent State Machine
class StateMachine:

    def __init__(self):

        self.nodes = {}
        self.routers = {}

    def add_node(self, name, func):
        self.nodes[name] = func

    def add_router(self, name, router):
        self.routers[name] = router

    def run(self, state, start, max_steps=20):

        current = start

        for _ in range(max_steps):

            if current == "END":
                return state

            state = self.nodes[current](state)

            current = self.routers[current](state)

        if current == "END":
            return state

        raise RuntimeError("step limit exceeded")


# A08 · Checkpoint & Resume
def run_with_checkpoint(
    task_id,
    nodes,
    store,
    initial_state
):

    checkpoint = store.load(task_id)

    if checkpoint is None:

        state = initial_state
        start = 0

    else:

        state = checkpoint["state"]
        start = checkpoint["next_step"]

    for i in range(start, len(nodes)):

        state = nodes[i](state)

        store.save(
            task_id,
            {
                "next_step": i + 1,
                "state": state
            }
        )

    return state


# A09 · Multi-Agent Scheduler
async def run_dag(tasks, dependencies):

    results = {}
    pending = set(tasks)

    while pending:

        ready = [
            name
            for name in pending
            if set(dependencies.get(name, []))
            <= results.keys()
        ]

        if not ready:
            raise ValueError(
                "cycle or missing dependency"
            )

        async def run_one(name):

            inputs = {
                dep: results[dep]
                for dep in dependencies.get(name, [])
            }

            return await tasks[name](inputs)

        outputs = await asyncio.gather(
            *(run_one(name) for name in ready)
        )

        for name, output in zip(ready, outputs):

            results[name] = output

            pending.remove(name)

    return results


# A10 · Guardrails
POLICY = {
    "get_order": "READ",
    "query_logistics": "READ",
    "create_refund": "APPROVAL",
    "send_message": "APPROVAL"
}


def guarded_execute(
    user,
    action,
    registry,
    permissions,
    approvals
):

    name = action["name"]
    args = action["arguments"]

    if name not in POLICY:
        raise PermissionError("unknown tool")

    if not permissions.allowed(user, name, args):
        raise PermissionError("access denied")

    if POLICY[name] == "APPROVAL":

        approved = approvals.consume_if_matches(
            user=user,
            action_id=action["id"],
            tool=name,
            arguments=args
        )

        if not approved:

            return {
                "status": "waiting_for_approval",
                "tool": name,
                "arguments": args
            }

    return registry.execute(name, args)


# A11 · Agent Evaluation
def pass_at_k(n, c, k):

    assert 0 <= c <= n
    assert 1 <= k <= n

    if n - c < k:
        return 1.0

    return 1 - comb(n-c, k) / comb(n, k)


def pass_power_k(n, c, k):

    assert 0 <= c <= n
    assert 1 <= k <= n

    if c < k:
        return 0.0

    return comb(c, k) / comb(n, k)


# A12 · Agentic RL Rollout
def rollout(
    env,
    policy,
    task,
    max_steps=10
):

    prompt_ids = env.reset(task)

    tokens = list(prompt_ids)

    loss_mask = [0] * len(tokens)

    old_logps = [0.0] * len(tokens)

    trajectory = []

    done = False
    total_reward = 0.0

    for _ in range(max_steps):

        # 使用当前完整上下文进行采样
        action = policy.generate(tokens)

        action_ids = action["token_ids"]
        action_logps = action["logps"]

        assert len(action_ids) == len(action_logps)

        tokens.extend(action_ids)

        loss_mask.extend([1] * len(action_ids))

        old_logps.extend(action_logps)

        # 环境执行动作
        obs_ids, reward, done, info = env.step(
            action
        )

        total_reward += reward

        trajectory.append({
            "action": action,
            "observation": obs_ids,
            "reward": reward
        })

        # 环境返回的 token 不参与策略损失
        tokens.extend(obs_ids)

        loss_mask.extend([0] * len(obs_ids))

        old_logps.extend([0.0] * len(obs_ids))

        if done:
            break

    return {
        "tokens": tokens,
        "loss_mask": loss_mask,
        "old_logps": old_logps,
        "reward": total_reward,
        "trajectory": trajectory,
        "terminated": done,
        "truncated": not done
    }
