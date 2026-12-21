"""The gate of ``helion_swiglu`` in eager PyTorch.

``helion_swiglu._gate_forward`` spells selected FP32 roundings in PTX.
The eager SiTU forward uses the same fused denominator, whose last bit can
affect the FP8 payload when the gate is requantized. Other FP32 gate
operations can still differ in the last place between implementations.
"""

from __future__ import annotations

import torch


def forward(
    x: torch.Tensor,
    y: torch.Tensor,
    clamped: bool,
    alpha: float,
    limit: float,
    situ: bool,
    gate_beta: float,
    up_beta: float,
) -> torch.Tensor:
    """The FP32 activation of a widened gate/up pair: clamped SwiGLU, SiTU-GLU
    or plain SwiGLU, as the constants say."""
    if clamped:
        g = torch.clamp_max(x, limit)
        u = torch.clamp(y, -limit, limit)
        s = 1.0 / (1.0 + torch.exp(-alpha * g))
        return g * s * (u + 1.0)
    if situ:
        # A CUDA tensor divisor preserves the kernel's round-to-nearest division.
        tg = torch.tanh(x / x.new_full((), gate_beta))
        tu = torch.tanh(y / y.new_full((), up_beta))
        if gate_beta == 4.0:
            # The forward kernels round the multiply-add in the denominator once.
            s = tg / torch.addcmul(torch.ones_like(tg), tg, tg) + 0.5
        else:
            s = 1.0 / (1.0 + torch.exp(-x))
        return gate_beta * tg * s * (up_beta * tu)
    s = 1.0 / (1.0 + torch.exp(-x))
    return x * s * y


def backward(
    x: torch.Tensor,
    y: torch.Tensor,
    dz: torch.Tensor,
    clamped: bool,
    alpha: float,
    limit: float,
    situ: bool,
    gate_beta: float,
    up_beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The FP32 gate and up gradients of a widened gate/up pair
    (``helion_swiglu._gate_backward``)."""
    if clamped:
        g = torch.clamp_max(x, limit)
        u = torch.clamp(y, -limit, limit)
        s = 1.0 / (1.0 + torch.exp(-alpha * g))
        gate = g * s
        dx = torch.where(
            x > limit, 0.0, dz * (u + 1.0) * (s + alpha * g * s * (1.0 - s))
        )
        dy = torch.where((y >= -limit) & (y <= limit), dz * gate, 0.0)
        return dx, dy
    if situ:
        tg = torch.tanh(x / gate_beta)
        tu = torch.tanh(y / up_beta)
        if gate_beta == 4.0:
            square = tg * tg
            s = tg / (1.0 + square) + 0.5
        else:
            square = tg * tg
            s = 1.0 / (1.0 + torch.exp(-x))
        bounded = gate_beta * tg
        gate = bounded * s
        up = up_beta * tu
        dx = dz * up * ((1.0 - square) * s + gate * (1.0 - s))
        dy = dz * gate * (1.0 - tu * tu)
        return dx, dy
    s = 1.0 / (1.0 + torch.exp(-x))
    return dz * y * s * (1.0 + x - x * s), dz * x * s
