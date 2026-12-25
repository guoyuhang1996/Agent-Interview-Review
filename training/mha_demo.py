import math
import torch
from torch import nn


class MHA(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert n_heads > 0 and d_model % n_heads == 0
        self.h = n_heads
        self.d = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, causal=True):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split(t):
            return t.reshape(B, T, self.h, self.d).transpose(1, 2)

        q, k, v = split(q), split(k), split(v)  # [B,H,T,D]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d)
        if causal:
            mask = torch.ones(T, T, device=x.device, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))

        weights = scores.softmax(dim=-1)  # [B,H,T,T]
        y = weights @ v                   # [B,H,T,D]
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.out(y)


if __name__ == "__main__":
    torch.manual_seed(42)
    model = MHA(8, 2)
    ref = nn.MultiheadAttention(8, 2, bias=False, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(model.qkv.weight)
        ref.out_proj.weight.copy_(model.out.weight)
        x = torch.randn(2, 4, 8)
        for causal in (True, False):
            mask = torch.ones(4, 4, dtype=torch.bool).triu(1) if causal else None
            expected, _ = ref(x, x, x, attn_mask=mask)
            actual = model(x, causal=causal)
            torch.testing.assert_close(actual, expected)
            print("causal =", causal, actual.shape, "max error =", (actual-expected).abs().max().item())
        # 改动最后一个 token，因果注意力下前面的输出应保持不变。
        changed = x.clone()
        changed[:, -1] += 10
        torch.testing.assert_close(model(x)[:, :-1], model(changed)[:, :-1])
        print("Causal mask test passed.")
