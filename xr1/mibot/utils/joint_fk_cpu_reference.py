"""CPU-only Qwen reference operators for full-weight CPU qualification.

Never imported or installed by training/inference GPU entrypoints. These are
mathematical references, not a claim of Liger CUDA numerical parity.
"""
import torch
from torch import nn


class CPUReferenceRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        if hidden_states.device.type != "cpu" or self.weight.device.type != "cpu":
            raise RuntimeError("CPU-only RMSNorm reference used on non-CPU device")
        x = hidden_states.float()
        y = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (y.to(hidden_states.dtype) * self.weight).to(hidden_states.dtype)


def cpu_reference_rope(q, k, cos, sin, unsqueeze_dim=1):
    if any(t.device.type != "cpu" for t in (q, k, cos, sin)):
        raise RuntimeError("CPU-only RoPE reference used on non-CPU device")
    cos, sin = cos.unsqueeze(unsqueeze_dim).float(), sin.unsqueeze(unsqueeze_dim).float()

    def apply(x):
        if x.shape[-1] % 2:
            raise ValueError("RoPE head dimension must be even")
        xf = x.float()
        a, b = xf.chunk(2, dim=-1)
        return (xf * cos + torch.cat((-b, a), dim=-1) * sin).to(x.dtype)

    return apply(q), apply(k)
