"""综合题补充测试。使用临时文件验证关闭数据库、重连后的恢复。"""
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

if __package__:
    from . import mini_agent_grpo as m
else:
    import mini_agent_grpo as m


class CapstoneTests(unittest.IsolatedAsyncioTestCase):
    async def test_resume_from_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "demo.sqlite"
            db = m.open_db(path)
            choices = iter([m.CHECK, m.REFUND])

            def choose(context):
                return next(choices), 0.

            try:
                with self.assertRaises(m.Crash):
                    await m.run(db, "demo", "A", choose, crash=True)
                self.assertEqual(m.load(db, "demo", "A")["pending"][1], m.REFUND)
            finally:
                db.close()

            db = m.open_db(path)
            try:
                for _ in range(2):
                    result = await m.run(db, "demo", "A", choose)
                    self.assertEqual(result["reward"], 1)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM ledger").fetchone()[0], 1)
                with self.assertRaises(ValueError):
                    m.load(db, "demo", "B")
            finally:
                db.close()

    async def test_rules_and_limit(self):
        db = m.open_db(":memory:")
        self.addCleanup(db.close)
        early = await m.run(db, "early", "A", lambda x: (m.REFUND, 0.))
        self.assertEqual(early["reward"], 0)
        shipped = iter([m.CHECK, m.REFUND])
        blocked = await m.run(db, "blocked", "B", lambda x: (next(shipped), 0.))
        self.assertEqual(blocked["reward"], 0)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM ledger").fetchone()[0], 0)
        loop = await m.run(db, "loop", "B", lambda x: (m.CHECK, 0.))
        self.assertEqual(len(loop["trace"]), m.LIMIT)
        self.assertEqual(loop["reward"], 0)

    async def test_old_logp_and_gradient(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        db = m.open_db(":memory:")
        self.addCleanup(db.close)
        model = nn.Sequential(nn.Embedding(8, 8, padding_idx=0), nn.Flatten(), nn.Linear(m.W*8, 3))
        rows = []
        for oid in m.ORDERS:
            for j in range(m.G):
                row = await m.run(db, f"{oid}/{j}", oid, lambda x: m.sample(model, x))
                rows.append(row)
        ctx, act, old, _ = zip(*(step for row in rows for step in row["trace"]))
        logits = model(torch.tensor(ctx))
        new = logits.log_softmax(-1).gather(1, torch.tensor(act)[:, None]).squeeze(1)
        torch.testing.assert_close(new, torch.tensor(old), atol=2e-6, rtol=1e-6)
        loss, _ = m.loss_fn(model, rows)
        self.assertLess(abs(loss.item()), 1e-5)
        loss.backward()
        self.assertGreater(model[-1].weight.grad.norm().item(), 0)
        for row in rows:
            row["reward"] = 1
        model.zero_grad()
        loss, _ = m.loss_fn(model, rows)
        loss.backward()
        self.assertEqual(model[-1].weight.grad.norm().item(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
