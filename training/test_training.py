"""在仓库根目录运行 python3 training/test_training.py。"""
import math
import unittest

import torch
from torch import nn

if __package__:
    from . import solutions as s
else:
    import solutions as s


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        self.x = torch.randn(2, 4, 8)

    def test_T01_causal(self):
        layer = s.MHA(8, 2)
        changed = self.x.clone()
        changed[:, -1] += 50
        torch.testing.assert_close(layer(self.x)[:, :-1], layer(changed)[:, :-1])

    def test_T02_head_sharing(self):
        mha = s.MHA(8, 4)
        for kv in (1, 2, 4):
            gqa = s.GQA(8, 4, kv)
            with torch.no_grad():
                def expand(weight):
                    return weight.view(kv, 2, 8).repeat_interleave(4//kv, dim=0).reshape(8, 8)
                mha.qkv.weight.copy_(torch.cat([gqa.wq.weight, expand(gqa.wk.weight),
                                                expand(gqa.wv.weight)]))
                mha.out.weight.copy_(gqa.wo.weight)
                torch.testing.assert_close(mha(self.x), gqa(self.x))

    def test_T03_positions(self):
        x = self.x.reshape(2, 2, 4, 4)
        full = s.rope(x)
        torch.testing.assert_close(full.norm(dim=-1), x.norm(dim=-1))
        torch.testing.assert_close(full[:, :, 2:], s.rope(x[:, :, 2:], offset=2))

    def test_T04_rms(self):
        norm = s.RMSNorm(8)
        torch.testing.assert_close(norm(self.x), self.x / (self.x.square().mean(-1, True) + 1e-6).sqrt())
        z = torch.zeros_like(self.x, dtype=torch.float16)
        torch.testing.assert_close(norm(z), z)

    def test_T05_gate(self):
        layer = s.SwiGLU(8, 16)
        y = layer(self.x)
        self.assertEqual(y.shape, self.x.shape)
        y.sum().backward()
        self.assertTrue(all(p.grad.abs().sum() > 0 for p in layer.parameters()))

    def test_T06_shift_and_mask(self):
        x = torch.randn(1, 4, 5, requires_grad=True)
        labels = torch.tensor([[-100, -100, 2, -100]])
        loss = s.sft_loss(x, labels)
        torch.testing.assert_close(loss, -x[0, 1].log_softmax(0)[2])
        loss.backward()
        self.assertEqual(x.grad[0, [0, 2, 3]].abs().sum().item(), 0)
        self.assertEqual(s.sft_loss(x, labels.fill_(-100)).item(), 0)

    def test_T07_lora(self):
        base = nn.Linear(8, 5)
        layer = s.LoRALinear(base, r=2)
        torch.testing.assert_close(base(self.x), layer(self.x))
        layer(self.x).sum().backward()
        self.assertIsNone(base.weight.grad)
        self.assertEqual(layer.A.grad.abs().sum().item(), 0)
        self.assertGreater(layer.B.grad.abs().sum().item(), 0)

    def test_T08_dpo(self):
        x = torch.zeros(1, 3, 4)
        chosen = s.sequence_logps(x, torch.tensor([[-100, -100, 1]]))
        self.assertAlmostEqual(chosen.item(), -math.log(4), places=6)
        rejected = chosen - 1
        loss = s.dpo_loss(chosen, rejected, chosen, rejected)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        self.assertLess(s.dpo_loss(chosen+1, rejected, chosen, rejected).item(), loss.item())

    def test_T09_relative_gradient(self):
        x = torch.zeros(2, 2, 2, requires_grad=True)
        reward = torch.tensor([[0., 1.], [1., 1.]])
        mask = torch.tensor([[[1, 0], [1, 1]], [[1, 1], [1, 1]]])
        loss = s.grpo_loss(x, x.detach(), reward, mask)
        self.assertAlmostEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(x.grad[1].abs().sum().item(), 0)
        self.assertEqual(x.grad[0, 0, 1].item(), 0)
        self.assertLess(x.grad[0, 1, 0].item(), 0)
        self.assertGreater(x.grad[0, 0, 0].item(), 0)

    def test_T10_gae_terminal_and_ppo_clip(self):
        adv, returns = s.compute_gae(torch.tensor([[1., 2.]]), torch.tensor([[0., 1., 100.]]),
                                     torch.tensor([[False, True]]), gamma=1., lam=1.)
        torch.testing.assert_close(adv, torch.tensor([[3., 1.]]))
        torch.testing.assert_close(returns, torch.tensor([[3., 2.]]))
        loss = s.ppo_loss(torch.tensor([0.]), torch.tensor([-math.log(2)]), torch.ones(1))
        self.assertAlmostEqual(loss.item(), -1.2, places=5)

    def test_T11_filter(self):
        x = torch.tensor([[0., 3., 1.]])
        for kwargs in (dict(temperature=0), dict(k=1), dict(p=.1)):
            self.assertEqual(s.sample(x, **kwargs).item(), 1)

    def test_T12_incremental(self):
        q, k, v = (torch.randn(2, 2, 5, 4) for _ in range(3))
        full, _ = s.cached_attention(q, k, v)
        first, cache = s.cached_attention(q[:, :, :2], k[:, :, :2], v[:, :, :2])
        last, cache = s.cached_attention(q[:, :, 2:], k[:, :, 2:], v[:, :, 2:], cache)
        torch.testing.assert_close(full, torch.cat([first, last], dim=-2))
        self.assertEqual(cache[0].shape[-2], 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
