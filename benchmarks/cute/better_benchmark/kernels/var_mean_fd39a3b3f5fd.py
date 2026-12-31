"""better-benchmark repro var_mean_fd39a3b3f5fd (hf/train/GoogleFnet).

Inductor emits one persistent reduction,
``triton_per_fused_add_div_mul_rsqrt_select_sub_var_mean_0``: an FNet
residual add feeding a LayerNorm over the hidden dim, in the
training graph that also returns what the backward needs. Everything is fp32.
The fp32 ``[batch, seq, hidden]`` stream is added to element 0 of the last dim
of an fp32 ``[batch, seq, hidden, 2]`` tensor (the graph's ``select(x, 3, 0)``,
a load with stride 2 in the kernel); the sum stays in registers. Each row's
population ``var_mean`` is computed in two passes (``mean = sum(x) / hidden``,
``var = sum((x - mean)**2) / hidden``, both true divisions by the count). The
kernel stores three fp32 buffers: the normalized value
``(x - mean) * rsqrt(var + 1e-12)``, that value times the weight plus the bias
(returned as ``[batch, seq, hidden]`` and as a ``[batch * seq, hidden]`` view
of the same buffer), and the per-row ``rsqrt(var + 1e-12) / 768`` as
``[batch, seq, 1]``. The divisor 768 is a literal of the graph, so Inductor
multiplies by its reciprocal, as Helion does for a Python number.

Inductor's fp fusion contracts the affine into one fma of the stored
normalized value, ``fma(normalized, weight, bias)`` (every element of its
output equals that fma of its normalized output), and the port states it with
``torch.addcmul``: written as a product and an add, both backends round twice
(a quarter of the fp32 elements differ, mean error 0.84 against 0.80 ulp).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def select_residual_add_layernorm_train(
    residual: torch.Tensor,
    pairs: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # residual: [rows, hidden] fp32; pairs: [rows, hidden, 2] fp32; weight,
    # bias: [hidden] fp32.
    rows, hidden = residual.shape
    normalized_out = torch.empty(
        [rows, hidden], dtype=torch.float32, device=residual.device
    )
    norm_out = torch.empty([rows, hidden], dtype=torch.float32, device=residual.device)
    rstd_div_out = torch.empty([rows], dtype=torch.float32, device=residual.device)
    for tile_r in hl.tile(rows):
        # add(residual, select(pairs, 3, 0)): the select is a stride-2 load.
        summed = residual[tile_r, :] + pairs[tile_r, :, 0]
        # torch.mean divides by the count, correctly rounded (a constant
        # divisor would become a reciprocal multiply).
        mean = torch.mean(summed, dim=-1)
        centered = summed - mean[:, None]
        var = torch.mean(centered * centered, dim=-1)
        rstd = torch.rsqrt(var + 1e-12)
        normalized = centered * rstd[:, None]
        normalized_out[tile_r, :] = normalized
        # mul(mul, weight) + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(normalized, weight, bias),
        # one rounding where the fp32 output shows two.
        norm_out[tile_r, :] = torch.addcmul(bias[None, :], normalized, weight[None, :])
        # div(rsqrt, 768): the graph's literal divisor, a reciprocal multiply
        # in Inductor too.
        rstd_div_out[tile_r] = rstd / 768
    return normalized_out, norm_out, rstd_div_out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    pairs, residual, weight, bias = inputs[:4]
    out_shape = inputs[4]  # _shape_param_0 = [batch * seq, hidden]
    batch, seq, hidden = residual.shape
    normalized_out, norm_out, rstd_div_out = select_residual_add_layernorm_train(
        residual.view(batch * seq, hidden),
        pairs.view(batch * seq, hidden, 2),
        weight,
        bias,
    )
    norm_out = norm_out.view(batch, seq, hidden)
    return (
        normalized_out.view(batch, seq, hidden),
        norm_out,
        norm_out.view(out_shape),
        rstd_div_out.view(batch, seq, 1),
    )
