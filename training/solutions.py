"""T01–T12 训练手写题。每一节可独立练习，单元测试见 test_training.py。"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# T01 · Multi-Head Attention
class MHA(nn.Module):

    def __init__(self, dim, heads):
        super().__init__()

        assert dim % heads == 0

        self.h = heads
        self.d = dim // heads

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x):

        B, T, C = x.shape

        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split(t):
            return t.reshape(
                B, T, self.h, self.d
            ).transpose(1, 2)

        q, k, v = split(q), split(k), split(v)

        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.d)

        mask = torch.ones(
            T, T, device=x.device, dtype=torch.bool
        ).triu(1)

        scores = scores.masked_fill(mask, float("-inf"))

        attn = scores.softmax(dim=-1)

        y = attn @ v

        y = y.transpose(1, 2).reshape(B, T, C)

        return self.out(y)


# T02 · GQA、MQA
class GQA(nn.Module):

    def __init__(self, dim, n_heads, n_kv_heads):
        super().__init__()

        assert dim % n_heads == 0
        assert n_heads % n_kv_heads == 0

        self.h = n_heads
        self.kv = n_kv_heads
        self.d = dim // n_heads

        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(
            dim, self.kv * self.d, bias=False
        )
        self.wv = nn.Linear(
            dim, self.kv * self.d, bias=False
        )
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x):

        B, T, C = x.shape

        q = self.wq(x).view(
            B, T, self.h, self.d
        ).transpose(1, 2)

        k = self.wk(x).view(
            B, T, self.kv, self.d
        ).transpose(1, 2)

        v = self.wv(x).view(
            B, T, self.kv, self.d
        ).transpose(1, 2)

        repeat = self.h // self.kv

        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)

        scores = q @ k.transpose(-2, -1)
        scores /= math.sqrt(self.d)

        mask = torch.ones(
            T, T, device=x.device, dtype=torch.bool
        ).triu(1)

        scores = scores.masked_fill(mask, float("-inf"))

        out = scores.softmax(dim=-1) @ v

        out = out.transpose(1, 2).reshape(B, T, C)

        return self.wo(out)


# T03 · RoPE
def rope(x, base=10000, offset=0):

    B, H, T, D = x.shape
    assert D % 2 == 0

    # 每一组维度对应一个频率
    freq = 1.0 / (
        base ** (
            torch.arange(
                0, D, 2, device=x.device
            ).float() / D
        )
    )

    # 每个 token 的位置
    pos = torch.arange(
        offset, offset + T, device=x.device
    ).float()

    # [T, D/2]
    angle = torch.outer(pos, freq)

    cos = angle.cos()
    sin = angle.sin()

    x1 = x[..., 0::2].float()
    x2 = x[..., 1::2].float()

    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos

    return torch.stack(
        [y1, y2], dim=-1
    ).flatten(-2).to(x.dtype)


# T04 · RMSNorm
class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-6):
        super().__init__()

        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):

        dtype = x.dtype

        x = x.float()

        rms = x.pow(2).mean(dim=-1, keepdim=True)

        x = x * torch.rsqrt(rms + self.eps)

        return (x * self.weight.float()).to(dtype)


# T05 · SwiGLU
class SwiGLU(nn.Module):

    def __init__(self, dim, hidden_dim):
        super().__init__()

        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):

        gate = F.silu(self.gate(x))

        value = self.up(x)

        return self.down(gate * value)


# T06 · SFT Loss
def sft_loss(logits, labels):

    # 当前 token 预测下一个 token
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]

    x = shift_logits.flatten(0, 1)
    y = shift_labels.reshape(-1)

    total_loss = F.cross_entropy(
        x,
        y,
        ignore_index=-100,
        reduction="sum"
    )

    valid_tokens = (y != -100).sum()

    return total_loss / valid_tokens.clamp_min(1)


# T07 · LoRA
class LoRALinear(nn.Module):

    def __init__(self, base, r=8, alpha=16):
        super().__init__()

        self.base = base
        self.base.requires_grad_(False)

        self.scale = alpha / r

        self.A = nn.Parameter(
            base.weight.new_empty(r, base.in_features)
        )

        self.B = nn.Parameter(
            base.weight.new_zeros(base.out_features, r)
        )

        nn.init.kaiming_uniform_(
            self.A, a=math.sqrt(5)
        )

    def forward(self, x):

        original = self.base(x)

        delta = (x @ self.A.T) @ self.B.T

        return original + self.scale * delta


# T08 · DPO Loss
def sequence_logps(logits, labels):

    logits = logits[:, :-1].float()
    labels = labels[:, 1:]

    mask = labels != -100

    safe_labels = labels.masked_fill(~mask, 0)

    log_probs = F.log_softmax(logits, dim=-1)

    token_logps = log_probs.gather(
        dim=-1,
        index=safe_labels.unsqueeze(-1)
    ).squeeze(-1)

    return (token_logps * mask).sum(dim=-1)


def dpo_loss(
    policy_chosen,
    policy_rejected,
    ref_chosen,
    ref_rejected,
    beta=0.1
):

    policy_ratio = policy_chosen - policy_rejected

    ref_ratio = (
        ref_chosen - ref_rejected
    ).detach()

    margin = policy_ratio - ref_ratio

    return -F.logsigmoid(beta * margin).mean()


# T09 · GRPO Loss
def grpo_loss(
    new_logps,
    old_logps,
    rewards,
    mask,
    eps=0.2
):

    # 1. 组内优势估计
    rewards = rewards.float()

    mean = rewards.mean(dim=1, keepdim=True)

    std = rewards.std(
        dim=1,
        keepdim=True,
        unbiased=False
    )

    adv = (rewards - mean) / (std + 1e-6)

    adv = adv.detach().unsqueeze(-1)

    # 2. 重要性采样
    ratio = torch.exp(
        new_logps.float() - old_logps.detach().float()
    )

    # 3. Clip
    surr1 = ratio * adv

    surr2 = ratio.clamp(
        1 - eps, 1 + eps
    ) * adv

    gain = torch.minimum(surr1, surr2)

    # 4. 只计算需要训练的 token
    lengths = mask.sum(dim=-1)

    seq_gain = (
        (gain * mask).sum(dim=-1)
        / lengths.clamp_min(1)
    )

    valid = (lengths > 0).sum()

    return -seq_gain.sum() / valid.clamp_min(1)


# T10 · PPO + GAE
@torch.no_grad()
def compute_gae(
    rewards,
    values,
    dones,
    gamma=0.99,
    lam=0.95
):

    # rewards: [B, T]
    # values:  [B, T+1]

    rewards = rewards.float()
    B, T = rewards.shape

    adv = torch.zeros_like(rewards)

    gae = torch.zeros_like(rewards[:, 0])

    for t in reversed(range(T)):

        alive = 1 - dones[:, t].float()

        delta = (
            rewards[:, t]
            + gamma * values[:, t + 1] * alive
            - values[:, t]
        )

        gae = delta + gamma * lam * alive * gae

        adv[:, t] = gae

    returns = adv + values[:, :-1]

    return adv, returns


def ppo_loss(new_logps, old_logps, adv, eps=0.2):

    ratio = (new_logps - old_logps.detach()).exp()

    a = adv.detach()

    s1 = ratio * a
    s2 = ratio.clamp(1-eps, 1+eps) * a

    return -torch.minimum(s1, s2).mean()


# T11 · Top-K、Top-P Sampling
def sample(logits, temperature=1.0, k=0, p=1.0):

    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)

    assert temperature > 0
    assert 0 < p <= 1

    logits = logits.float() / temperature

    # Top-K
    if k > 0:

        k = min(k, logits.size(-1))

        values, indices = torch.topk(
            logits, k, dim=-1
        )

        logits = torch.full_like(
            logits, float("-inf")
        ).scatter(-1, indices, values)

    # Top-P
    if p < 1.0:

        values, indices = torch.sort(
            logits, descending=True, dim=-1
        )

        probs = values.softmax(dim=-1)

        cumulative = probs.cumsum(dim=-1)

        remove = cumulative >= p

        # 保留第一个达到阈值的 token
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False

        values = values.masked_fill(
            remove, float("-inf")
        )

        logits = torch.full_like(
            logits, float("-inf")
        ).scatter(-1, indices, values)

    probs = logits.softmax(dim=-1)

    return torch.multinomial(probs, 1)


# T12 · KV Cache
def cached_attention(q, k, v, cache=None):

    past_len = 0

    if cache is not None:

        past_k, past_v = cache

        past_len = past_k.size(-2)

        k = torch.cat([past_k, k], dim=-2)
        v = torch.cat([past_v, v], dim=-2)

    new_cache = (k, v)

    scores = q @ k.transpose(-2, -1)
    scores /= math.sqrt(q.size(-1))

    q_pos = past_len + torch.arange(
        q.size(-2), device=q.device
    )

    k_pos = torch.arange(
        k.size(-2), device=q.device
    )

    mask = k_pos[None, :] > q_pos[:, None]

    scores = scores.masked_fill(mask, float("-inf"))

    out = scores.softmax(dim=-1) @ v

    return out, new_cache
