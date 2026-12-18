# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""SwiGLU-family FP32 producers for the staged block-scaled quantizers."""

from __future__ import annotations


import helion
import helion.language as hl
import torch


def _activation_terms(x, y, clamped, alpha, limit, situ, gate_beta, up_beta, fast):
    """Compute the unrounded gate and the factors needed for its derivative."""
    if clamped:
        # The native min/max select their numeric operand for unordered input.
        g = torch.where(x < limit, x, limit)
        y_lo = torch.where(y > -limit, y, -limit)
        u = torch.where(y_lo < limit, y_lo, limit) + 1.0
        sigmoid_arg = alpha * g
    elif situ:
        # Torch decomposes division by a compile-time beta into reciprocal
        # multiplication. Native SiTU rounds x/beta and y/beta once before
        # its precise tanhs; at FP8 boundaries an ulp can change the code.
        gx = hl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [x, torch.full_like(x, gate_beta)],
            torch.float32,
            True,
            1,
        )
        uy = hl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [y, torch.full_like(y, up_beta)],
            torch.float32,
            True,
            1,
        )
        tg = torch.tanh(gx)
        tu = torch.tanh(uy)
        g = gate_beta * tg
        u = up_beta * tu
        sigmoid_arg = x
    else:
        g = x
        u = y
        sigmoid_arg = x
    if situ and gate_beta == 4.0:
        s = 0.5 + tg / torch.addcmul(torch.full_like(tg, 1.0), tg, tg)
    elif fast:
        # Helion's FP32 sigmoid lowers to ex2.approx/rcp.approx.ftz.
        # Avoid globally enabling fast math: SiTU's tanhs are always precise.
        s = torch.sigmoid(sigmoid_arg)
    else:
        s = 1.0 / (1.0 + torch.exp(-sigmoid_arg))
    gate = g * s
    if situ:
        return u, s, gate, sigmoid_arg, tg, tu
    else:
        return u, s, gate, sigmoid_arg, x, y


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    config=helion.Config(block_sizes=[]),
)
def _fill_situ_bf16_factors(
    domain, gate_table, up_table, gate_beta: hl.constexpr, up_beta: hl.constexpr
):
    """Evaluate each BF16 encoding with the same CuTe arithmetic as the direct product."""
    for i in hl.tile(domain.numel(), block_size=256):
        x = domain[i].float()
        u, _, g, _, _, _ = _activation_terms(
            x, x, False, 0.0, 0.0, True, gate_beta, up_beta, False
        )
        gate_table[i] = g
        up_table[i] = u


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    config=helion.Config(block_sizes=[]),
)
def _fill_swiglu_bf16_gate(
    domain, gate_table, clamped: hl.constexpr, alpha: hl.constexpr, limit: hl.constexpr
):
    """Fill the FP32 gate factors read by the G8 projection.

    `domain` holds all 65,536 BF16 encodings, with bit pattern i at
    position i. The projection uses the same clamped mode and coefficients.
    """
    for i in hl.tile(domain.numel(), block_size=256):
        value = domain[i].float()
        # The SiTU coefficients are unused for ordinary and clamped SwiGLU.
        _, _, gate, _, _, _ = _activation_terms(
            value, value, clamped, alpha, limit, False, 4.0, 25.0, False
        )
        gate_table[i] = gate


def _gradient_pair(x, y, dz, u, s, gate, sigmoid_arg, tg, tu, clamped, limit, situ):
    """Differentiate one gate/up pair with the native operation and rounding order."""
    if clamped:
        ds = hl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [sigmoid_arg * s, 1.0 - s, s],
            torch.float32,
            True,
            1,
        )
        dx = torch.where(x > limit, 0.0, (dz * u) * ds)
        dy = torch.where((y > limit) | (y < -limit), 0.0, dz * gate)
    elif situ:
        ds = (1.0 - tg * tg) * s + gate * (1.0 - s)
        dx = (dz * u) * ds
        dy = (dz * gate) * (1.0 - tu * tu)
    else:
        ds = hl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [-x, s, 1.0 + x],
            torch.float32,
            True,
            1,
        )
        dx = ((dz * y) * s) * ds
        dy = (dz * x) * s
    return dx, dy
