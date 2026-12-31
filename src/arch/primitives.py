"""Clean primitive vocabulary for tabular child architectures.

Every primitive is strictly compatible with:
- ``torch.fx.symbolic_trace`` (plain and custom primitive tracer)
- ``torch.func.functional_call`` (pure functional weight injection)
- Automatic DAG feature extraction and per-layer activation statistics hooking
"""

from __future__ import annotations

import torch
import torch.nn as nn


# Re-export standard PyTorch primitives so the vocabulary lives in one place
Linear = nn.Linear
LayerNorm = nn.LayerNorm
GELU = nn.GELU
SiLU = nn.SiLU


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"


class ResidualAdd(nn.Module):
    """Explicit residual addition node for clear DAG skip-edge extraction."""

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return x + residual


def make_activation(name: str) -> nn.Module:
    """Instantiate an activation primitive by canonical name."""
    key = name.lower()
    if key == "gelu":
        return GELU()
    if key == "silu":
        return SiLU()
    raise ValueError(f"Unsupported activation primitive: {name!r}")


def make_norm(name: str, dim: int) -> nn.Module:
    """Instantiate a normalization primitive by canonical name."""
    key = name.lower()
    if key == "layernorm":
        return LayerNorm(dim)
    if key == "rmsnorm":
        return RMSNorm(dim)
    raise ValueError(f"Unsupported norm primitive: {name!r}")


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward primitive: w_down(SiLU(w_gate(x)) * w_up(x))."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int | None = None) -> None:
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.w_gate = Linear(self.in_dim, self.hidden_dim)
        self.w_up = Linear(self.in_dim, self.hidden_dim)
        self.act = SiLU()
        self.w_down = Linear(self.hidden_dim, self.out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.act(self.w_gate(x)) * self.w_up(x))


PRIMITIVE_LEAF_TYPES: tuple[type[nn.Module], ...] = (
    Linear,
    LayerNorm,
    RMSNorm,
    GELU,
    SiLU,
    ResidualAdd,
)

PRIMITIVE_NAMES: tuple[str, ...] = (
    "Linear",
    "RMSNorm",
    "LayerNorm",
    "GELU",
    "SiLU",
    "ResidualAdd",
    "SwiGLU",
)
