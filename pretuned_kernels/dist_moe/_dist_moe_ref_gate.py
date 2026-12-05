"""The gate of ``helion_swiglu`` in eager PyTorch.

``helion_swiglu._gate_forward`` is device code: it spells some FP32
operations as single PTX instructions so that no product is fused.  This is
the same arithmetic in FP32 tensors, without that control over rounding, so
a value can differ from the kernel's in the last place.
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
        tg = torch.tanh(x / gate_beta)
        tu = torch.tanh(y / up_beta)
        if gate_beta == 4.0:
            # sigmoid(x) from tanh(x / 4), as the kernel forms it.
            s = tg / (tg * tg + 1.0) + 0.5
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
        dy = torch.where((y > limit) | (y < -limit), 0.0, dz * gate)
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
