"""提供最小模拟接口，所有场景均在本地完成。"""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

if __package__:
    from . import solutions as s
else:
    import solutions as s


class HarnessTests(unittest.IsolatedAsyncioTestCase):
    def test_A01_loop(self):
        request = {"role": "assistant", "tool_calls": [
            {"id": "q1", "name": "get_order", "arguments": {"order_id": 7}}
        ]}

        def chat(messages, tools):
            if len(messages) == 1:
                return request
            self.assertEqual(messages[-1]["tool_call_id"], "q1")
            self.assertIn("已发货", messages[-1]["content"])
            return {"role": "assistant", "content": "已发货"}

        model = SimpleNamespace(chat=chat)
        result = s.run_agent("查订单", model, s.registry)
        self.assertEqual(result, dict(status="finished", answer="已发货", steps=2))
        self.assertEqual(s.run_agent("查订单", model, s.registry, 1)["status"], "max_steps_exceeded")

    def test_A02_registry(self):
        self.assertEqual(s.registry.execute("get_order", {"order_id": 7})["order_id"], 7)
        for name, args in [("other", {}), ("get_order", {"order_id": "7"}),
                           ("get_order", {"order_id": 7, "extra": 1})]:
            with self.assertRaises(ValueError):
                s.registry.execute(name, args)

    async def test_A03_concurrent_tools(self):
        active = peak = 0

        async def execute(call):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1
            if call["id"] == 1:
                raise ValueError("mock failure")
            return call["id"]

        results = await s.run_tools([{"id": i} for i in range(4)], execute, concurrency=2)
        self.assertEqual([r["id"] for r in results], [0, 1, 2, 3])
        self.assertEqual(results[1]["error"], "tool_failed")
        self.assertEqual(results[3]["result"], 3)
        self.assertEqual(peak, 2)

    async def test_A04_retry(self):
        calls = []

        async def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise s.TransientError()
            return 7

        async def invalid():
            calls.append(1)
            raise ValueError()

        self.assertEqual(await s.retry_read(flaky, base_delay=0), 7)
        with self.assertRaises(ValueError):
            await s.retry_read(invalid, base_delay=0)
        self.assertEqual(len(calls), 4)

    def test_A05_context(self):
        turns = [["old" * 400], ["call", "result"]]
        count = lambda xs: sum(map(len, xs))
        summary = lambda xs, max_tokens: "summary"
        ctx = s.build_context("system", "task", turns, count, summary, 700, 100)
        self.assertEqual(ctx, ["system", "task", "summary", "call", "result"])
        with self.assertRaises(ValueError):
            s.build_context("system", "task", [], count, summary, 10, 5)

    def test_A06_memory(self):
        vectors = {"a": [1, 0], "b": [0, 1], "c": [2, 0], "zero": [0, 0]}
        mem = s.Memory(vectors.get)
        mem.add("u1", "a")
        mem.add("u1", "b")
        mem.add("u2", "c")
        self.assertEqual(mem.search("u1", "c"), ["a", "b"])
        self.assertEqual(mem.search("u3", "a"), [])
        self.assertEqual(mem.vector("zero").tolist(), [0, 0])

    def test_A07_state_machine(self):
        graph = s.StateMachine()
        graph.add_node("act", lambda x: x+1)
        graph.add_router("act", lambda x: "END" if x == 2 else "act")
        self.assertEqual(graph.run(0, "act", max_steps=2), 2)
        with self.assertRaises(RuntimeError):
            graph.run(0, "act", max_steps=1)

    def test_A08_checkpoint(self):
        db = {}
        store = SimpleNamespace(load=db.get, save=db.__setitem__)
        first = Mock(return_value=1)
        second = Mock(side_effect=[RuntimeError(), 2])
        with self.assertRaises(RuntimeError):
            s.run_with_checkpoint("job", [first, second], store, 0)
        self.assertEqual(s.run_with_checkpoint("job", [first, second], store, 0), 2)
        first.assert_called_once_with(0)
        self.assertEqual(second.call_count, 2)

    async def test_A09_dag(self):
        async def task(inputs):
            return 1+sum(inputs.values())

        tasks = dict.fromkeys("abcd", task)
        deps = {"b": ["a"], "c": ["a"], "d": ["b", "c"]}
        self.assertEqual((await s.run_dag(tasks, deps))["d"], 5)
        with self.assertRaises(ValueError):
            await s.run_dag(tasks, dict(deps, a=["d"]))

    def test_A10_approval(self):
        pending = {("alice", "op1", "create_refund", 5)}

        def consume_if_matches(user, action_id, tool, arguments):
            key = user, action_id, tool, arguments["amount"]
            if key not in pending:
                return False
            pending.remove(key)
            return True

        approvals = SimpleNamespace(consume_if_matches=consume_if_matches)
        permissions = SimpleNamespace(allowed=lambda user, name, args: user == "alice")
        registry = Mock()
        registry.execute.return_value = {"status": "ok"}

        def call(user, amount):
            action = dict(id="op1", name="create_refund", arguments={"amount": amount})
            return s.guarded_execute(user, action, registry, permissions, approvals)["status"]

        with self.assertRaises(PermissionError):
            call("bob", 5)
        self.assertEqual(call("alice", 9), "waiting_for_approval")
        self.assertEqual(call("alice", 5), "ok")
        self.assertEqual(call("alice", 5), "waiting_for_approval")
        registry.execute.assert_called_once_with("create_refund", {"amount": 5})

    def test_A11_metrics(self):
        self.assertAlmostEqual(s.pass_at_k(5, 3, 2), .9)
        self.assertAlmostEqual(s.pass_power_k(5, 3, 2), .3)
        self.assertEqual(s.pass_at_k(5, 0, 3), 0)
        self.assertEqual(s.pass_power_k(5, 5, 3), 1)

    def test_A12_rollout(self):
        policy = SimpleNamespace(generate=lambda ids: dict(token_ids=[3, 4], logps=[-.2, -.4]))
        env = SimpleNamespace(reset=lambda task: [1, 2], step=lambda act: ([5], 1., True, {}))
        result = s.rollout(env, policy, "demo")
        self.assertEqual(result["tokens"], [1, 2, 3, 4, 5])
        self.assertEqual(result["loss_mask"], [0, 0, 1, 1, 0])
        self.assertEqual(result["old_logps"], [0., 0., -.2, -.4, 0.])
        self.assertTrue(result["terminated"])
        env.step = lambda act: ([5], 0., False, {})
        self.assertTrue(s.rollout(env, policy, "demo", max_steps=1)["truncated"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
