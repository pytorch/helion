"""better-benchmark repro var_mean_1af9add64387 (hf/infer/YituTechConvBert).

Inductor emits one persistent reduction,
``triton_per_fused_add_convert_element_type_mul_rsqrt_sub_var_mean_view_0``:
the transformer block's residual add (a bf16 ``[batch * seq, hidden]``
projection output viewed to ``[batch, seq, hidden]`` plus the bf16 stream of
that shape) feeding a LayerNorm over the hidden dim. The sum is computed in
fp32 and stays in registers: the graph adds in bf16 and converts the result to
fp32, and Inductor (no ``emulate_precision_casts``) keeps the fp32 sum without
that rounding. Each row's population ``var_mean`` is computed in two passes
(``mean = sum(x) / hidden``, ``var = sum((x - mean)**2) / hidden``, both true
divisions by the count) and ``(x - mean) * rsqrt(var + 1e-12) * weight + bias``
with the bf16 weight and bias is stored in bf16. The kernel writes that one
buffer, which the graph returns six times: as ``[batch, seq, hidden]``, as
four ``[batch * seq, hidden]`` views and as the ``[batch, hidden, seq]``
permuted view.

Inductor's fp fusion contracts the affine into one fma,
``fma(normalized, weight, bias)``, and the port states it with
``torch.addcmul``. On rows whose statistics are exact in any summation order
(small integers that sum to zero) the port's output then equals Inductor's in
every element on both backends; written as a product and an add, the Triton
backend rounds twice and 253 of 12.6M bf16 elements differ (CuTe contracts
that form itself).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def residual_add_layernorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # x, residual: [rows, hidden] bf16; weight, bias: [hidden] bf16.
    rows, hidden = x.shape
    norm_out = torch.empty([rows, hidden], dtype=x.dtype, device=x.device)
    for tile_r in hl.tile(rows):
        summed = x[tile_r, :].to(torch.float32) + residual[tile_r, :].to(torch.float32)
        # torch.mean divides by the count, correctly rounded (a constant
        # divisor would become a reciprocal multiply).
        mean = torch.mean(summed, dim=-1, keepdim=True)
        centered = summed - mean
        var = torch.mean(centered * centered, dim=-1, keepdim=True)
        normalized = centered * torch.rsqrt(var + 1e-12)
        # mul(mul, weight) + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(normalized, weight, bias).
        y = torch.addcmul(
            bias[None, :].to(torch.float32),
            normalized,
            weight[None, :].to(torch.float32),
        )
        norm_out[tile_r, :] = y.to(norm_out.dtype)
    return norm_out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    x, residual, weight, bias = inputs[:4]
    # _shape_param_1.._shape_param_4 = [batch * seq, hidden]
    shape_1, shape_2, shape_3, shape_4 = inputs[5:9]
    batch, seq, hidden = residual.shape
    norm_out = residual_add_layernorm(
        x, residual.view(batch * seq, hidden), weight, bias
    )
    out = norm_out.view(batch, seq, hidden)
    return (
        out,
        out.view(shape_1),
        out.view(shape_2),
        out.view(shape_3),
        out.view(shape_4),
        out.permute(0, 2, 1),
    )
