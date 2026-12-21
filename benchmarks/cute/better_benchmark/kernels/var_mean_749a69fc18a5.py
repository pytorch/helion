"""better-benchmark repro var_mean_749a69fc18a5 (hf/train/GPTNeoForCausalLM).

Inductor emits one looped reduction,
``triton_red_fused_add_convert_element_type_div_mul_rsqrt_sub_var_mean_view_0``:
the GPT block's residual add (a bf16 ``[batch * seq, hidden]`` projection
output viewed to ``[batch, seq, hidden]`` plus the fp32 stream of that shape)
feeding a LayerNorm over the hidden dim, in the training graph that also
returns what the backward needs. At hidden 2048 the reduction is looped, with
two passes over each row:

- the first loads both inputs, adds them in fp32, stores the fp32 sum (an
  output) and folds it into the row's population ``var_mean``;
- the second reloads the stored fp32 sum (not the two inputs) with the fp32
  weight and bias and stores the fp32 normalized value
  ``(sum - mean) * rsqrt(var + 1e-5)`` and, in bf16, that value times the
  weight plus the bias (returned as a ``[batch * seq, hidden]`` view).

After the loops it stores the per-row ``rsqrt(var + 1e-5) / 2048`` in fp32 as
``[batch, seq, 1]`` (the graph's literal divisor, a multiply by its reciprocal
in Inductor). So the kernel reads the two inputs, its own first output, the
weight and the bias, and writes four buffers. Inductor's fp fusion contracts
the affine into ``fma(normalized, weight, bias)`` of the stored normalized
value, which the port states with ``torch.addcmul``.

The row statistics are not computed the way Inductor's kernel computes them.
Inductor runs a Welford recurrence in fp32 (``welford_reduce`` per element in
lanes, a ``welford_combine`` tree over the lanes). The port takes a row's
moments in one pass and in fp64: the sum of the elements' deviations from the
row's first element (the pivot) and the sum of their squares. The mean (the
pivot plus the mean deviation), the variance (``(sum_sq - sum * sum / hidden)
/ hidden``, whose cancellation is harmless about a pivot that is one of the
row's values) and ``rstd = rsqrt(var + eps)`` are fp64 values, each rounded
once to fp32, with the graph's eps as the fp32 constant it is in the graph:
the fp32 sums' deviations and their squares round at 2**-53 there, far below
an fp32 ulp, and fp64 ``rsqrt`` is within an fp64 ulp where fp32's is the
GPU's approximation. The pivot is the sum's first element formed again from
the two inputs: two one-element loads per row that Inductor's kernel does not
make, beside the row's ``2 * hidden``. The normalize, the affine and the
division by 2048 are fp32, as in Inductor's kernel. A row that holds an
infinity or a NaN gets NaN in all three outputs that depend on its statistics,
as in Inductor and eager (its variance is NaN).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# The graph's eps as the fp32 constant it is in its fp32 add, in eager on CUDA
# and in Inductor's kernel alike. The kernel adds it in fp64, where the
# literal 1e-05 would be another number.
EPS = torch.tensor(1e-05, dtype=torch.float32).item()


@helion.kernel(static_shapes=True)
def residual_add_layernorm_train(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # x: [rows, hidden] bf16; residual: [rows, hidden] fp32; weight, bias:
    # [hidden] fp32.
    rows, hidden = x.shape
    add_out = torch.empty([rows, hidden], dtype=torch.float32, device=x.device)
    normalized_out = torch.empty([rows, hidden], dtype=torch.float32, device=x.device)
    norm_out = torch.empty([rows, hidden], dtype=x.dtype, device=x.device)
    rstd_div_out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        summed = x[tile_r, :].to(torch.float32) + residual[tile_r, :]
        add_out[tile_r, :] = summed
        # The row's moments about its first element, in fp64: the deviations
        # of the fp32 sums and their squares round at 2**-53 there.
        pivot = (x[tile_r, 0].to(torch.float32) + residual[tile_r, 0]).to(torch.float64)
        shifted = summed.to(torch.float64) - pivot[:, None]
        shifted_sum = torch.sum(shifted, dim=-1)
        shifted_sq = torch.sum(shifted * shifted, dim=-1)
        offset = shifted_sum / hidden
        var = (shifted_sq - shifted_sum * offset) / hidden
        # The mean and rstd round once, to fp32. fp64 rsqrt is within an fp64
        # ulp; fp32 rsqrt is the GPU's approximation (in Inductor's too).
        mean = (pivot + offset).to(torch.float32)
        rstd = torch.rsqrt(var + eps).to(torch.float32)
        # Inductor's second loop normalizes the fp32 sum it stored, read back
        # from the output buffer.
        stored = add_out[tile_r, :]
        normalized = (stored - mean[:, None]) * rstd[:, None]
        normalized_out[tile_r, :] = normalized
        # mul(mul, weight) + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(normalized, weight, bias).
        y = torch.addcmul(bias[None, :], normalized, weight[None, :])
        norm_out[tile_r, :] = y.to(norm_out.dtype)
        # div(rsqrt, 2048): the graph's literal divisor, a reciprocal multiply
        # in Inductor too.
        rstd_div_out[tile_r] = rstd / 2048
    return add_out, normalized_out, norm_out, rstd_div_out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    x, residual, weight, bias = inputs[:4]
    out_shape = inputs[5]  # _shape_param_1 = [batch * seq, hidden]
    batch, seq, hidden = residual.shape
    add_out, normalized_out, norm_out, rstd_div_out = residual_add_layernorm_train(
        x, residual.view(batch * seq, hidden), weight, bias, EPS
    )
    return (
        add_out.view(batch, seq, hidden),
        normalized_out.view(batch, seq, hidden),
        norm_out.view(out_shape),
        rstd_div_out.view(batch, seq, 1),
    )
