"""better-benchmark repro var_mean_bc6c8d6fc71e (hf/train Blenderbot, MBart, Pegasus).

A decoder block's dropout, residual add and LayerNorm in training: the bf16
``[batch * seq, hidden]`` sublayer output is dropped out (p = 0.1) and added
to the fp32 ``[batch, seq, hidden]`` stream, and the sum is normalized over
the hidden dim (population ``var_mean``, eps 1e-5, fp32 affine). The graph
returns the seed table, the dropout mask, the fp32 sum, the row mean and
``rsqrt(var + 1e-5)`` (both ``[batch, seq, 1]``) and the bf16 LayerNorm output
as a ``[batch * seq, hidden]`` view.

Inductor's wrapper first draws the two-entry int64 seed table on the host,
``aten.randint.low_out(-2**63, 2**63 - 1, [2])`` (the graph's
``inductor_seeds``, an output), and ``forward()`` makes the same ATen call at
the same place: it draws from PyTorch's global generator, which a Helion
kernel cannot read. Then, at the ported shape point (7f3761d4, hidden 2560),
Inductor emits one looped reduction,
``triton_red_fused_add_convert_element_type_gt_inductor_lookup_seed_inductor_random_mul_rsqrt_sub_var_mean_view_0``,
with two passes over each row:

- the first draws the mask with ``tl.rand(seeds[0], flat_index)``, compared
  with 0.1 at bf16 precision (against 0.1 rounded to bf16, with the sample
  left in fp32 as Inductor does), forms ``residual + mask * x *
  1.1111111111111112`` in fp32 (the graph's bf16 dropout product stays fp32,
  as Inductor leaves it), stores the mask and the fp32 sum and folds the sum
  into the row's ``var_mean``;
- after it the kernel stores the row's mean and ``rsqrt(m2 / hidden + 1e-5)``;
- the second reloads the stored fp32 sum (not the inputs) with the fp32
  weight and bias and stores ``(sum - mean) * rstd * weight + bias`` in bf16.

So per element the kernel loads the residual and the sublayer output once
each, draws once, stores the mask and the fp32 sum, reads the stored sum back
once, loads the weight and the bias and stores the bf16 output; per row it
stores the mean and ``rstd``. The port's kernel makes the same loads, draws,
stores and read-back, in that order. Inductor's fp fusion contracts two
products into the adds that read them: the dropout scale, ``fma(mask * x,
1.1111111111111112, residual)``, and the affine, ``fma(normalized, weight,
bias)``. The port states them with ``torch.add(..., alpha=)`` and
``torch.addcmul``; written as a product and an add, Helion's Triton backend
rounds both twice (a quarter of the fp32 sums an ulp off Inductor's), and with
them the port's sum equals Inductor's bit for bit.

Both backends compile the kernel with this traffic. On CuTe a row that holds
an ``hl.rand`` draw stays persistent and runs in lanes, in two passes like
Inductor's two loops. The first pass loads the inputs, draws the mask, stores
the mask and the sum and folds the row's moments: the lane-loop split issues
stores that read no reduction in its accumulate pass, and runs the pivot's
draw (below) once ahead of it. The statistics and their stores follow once,
then one barrier, and the second pass reads the stored sum back. Normalizing
the sum the kernel still holds instead of reading it back would make that
second pass load both inputs and draw the mask again, where Inductor's second
loop loads the stored sum.

``hl.rand([tile, hidden], seed)`` uses the row-major flat index as its Philox
offset, like Inductor, and ``cute_rng_stream="word0"`` keeps Inductor's stream
on both backends (one Philox4x32-10 evaluation per element, keeping word 0;
see PORTING.md), so the mask is bit-identical to Inductor's. Eager PyTorch
draws ``inductor_seeds`` from another range (``randint(2**63 - 1)``) and
``inductor_random`` from its global generator, so the checks compare all six
outputs with Inductor's compiled outputs (``common.AnchoredGate``), the seeds
and the mask exactly.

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
its inputs, with the element's own Philox draw (``hl.rand`` at the explicit
offset ``row * hidden``): two one-element loads and one draw per row beside
the row's ``2 * hidden`` loads and ``hidden`` draws. On the repro's inputs the
mean and ``rstd`` are 0.25 ulp from an exact evaluation of the stored sums on
average (Inductor's: about 9 and 0.5; the rows are centered, so its mean is
small). The normalize and the affine are fp32, as in Inductor's kernel. A row
that holds an infinity or a NaN gets NaN for the mean, ``rstd`` and the
LayerNorm output, which is what Inductor's recurrence returns (inf - inf)
unless the infinity is the last element it folds (eager's mean is infinite).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# The graph's eps as the fp32 constant it is in its fp32 add, in eager on CUDA
# and in Inductor's kernel alike. The kernel adds it in fp64, where the
# literal 1e-05 would be another number.
EPS = torch.tensor(1e-05, dtype=torch.float32).item()


@helion.kernel(static_shapes=True, cute_rng_stream="word0")
def dropout_residual_add_layernorm(
    x: torch.Tensor,
    seeds: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    seed_index: hl.constexpr,
    eps: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # x: [rows, hidden] bf16; residual: [rows, hidden] fp32; weight, bias:
    # [hidden] fp32; seeds: Inductor's int64 seed table.
    rows, hidden = x.shape
    keep_out = torch.empty([rows, hidden], dtype=torch.bool, device=x.device)
    add_out = torch.empty([rows, hidden], dtype=torch.float32, device=x.device)
    mean_out = torch.empty([rows], dtype=torch.float32, device=x.device)
    rstd_out = torch.empty([rows], dtype=torch.float32, device=x.device)
    norm_out = torch.empty([rows, hidden], dtype=x.dtype, device=x.device)
    for tile_r in hl.tile(rows):
        seed = seeds[seed_index]
        # gt(convert_element_type(rand, bf16), 0.1) runs at bf16 precision:
        # 0.1 rounds to 0.10009765625; like Inductor, the sample stays fp32.
        keep = hl.rand([tile_r, hidden], seed=seed) > 0.10009765625
        # residual + (mask * x) * 1.1111111111111112 as Inductor's kernel
        # computes it: fp fusion contracts the scale into the add,
        # fma(mask * x, 1.1111111111111112, residual).
        summed = torch.add(
            residual[tile_r, :],
            keep.to(torch.float32) * x[tile_r, :].to(torch.float32),
            alpha=1.1111111111111112,
        )
        keep_out[tile_r, :] = keep
        add_out[tile_r, :] = summed
        # The pivot of the row's fp64 moments: the sum's first element formed
        # again from its inputs, with the element's own draw (flat index
        # row * hidden).
        keep_first = (
            hl.rand([], seed=seed, offsets=tile_r.index.to(torch.int64) * hidden)
            > 0.10009765625
        )
        pivot = torch.add(
            residual[tile_r, 0],
            keep_first.to(torch.float32) * x[tile_r, 0].to(torch.float32),
            alpha=1.1111111111111112,
        ).to(torch.float64)
        # The row's moments about the pivot, in fp64: the deviations of the
        # fp32 sums and their squares round at 2**-53 there.
        shifted = summed.to(torch.float64) - pivot[:, None]
        shifted_sum = torch.sum(shifted, dim=-1)
        shifted_sq = torch.sum(shifted * shifted, dim=-1)
        offset = shifted_sum / hidden
        var = (shifted_sq - shifted_sum * offset) / hidden
        # A row that holds an infinity has an infinite or NaN mean here and a
        # NaN variance (inf - inf); its mean is stored as NaN, as Inductor's
        # recurrence returns it.
        mean64 = pivot + offset
        spread = mean64 - mean64
        # The mean and rstd round once, to fp32. fp64 rsqrt is within an fp64
        # ulp; fp32 rsqrt is the GPU's approximation (in Inductor's too).
        mean = torch.where(torch.isnan(spread), spread, mean64).to(torch.float32)
        rstd = torch.rsqrt(var + eps).to(torch.float32)
        mean_out[tile_r] = mean
        rstd_out[tile_r] = rstd
        # Inductor's second loop normalizes the fp32 sum it stored, read back
        # from the output buffer.
        stored = add_out[tile_r, :]
        normalized = (stored - mean[:, None]) * rstd[:, None]
        # mul(mul_2, weight) + bias as Inductor's kernel computes it: fp
        # fusion contracts the product into the add,
        # fma(normalized, weight, bias).
        y = torch.addcmul(bias[None, :], normalized, weight[None, :])
        norm_out[tile_r, :] = y.to(norm_out.dtype)
    return keep_out, add_out, mean_out, rstd_out, norm_out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    x, residual, weight, bias = inputs[:4]
    # _shape_param_1 = [batch, seq, hidden], the random tensor's shape;
    # _shape_param_2 = [batch * seq, hidden].
    rand_shape, out_shape = inputs[5:7]
    batch, seq, hidden = residual.shape
    # inductor_seeds(2): the wrapper's aten.randint.low_out over the int64
    # range, from PyTorch's global generator.
    limits = torch.iinfo(torch.int64)
    seeds = torch.randint(
        limits.min, limits.max, [2], dtype=torch.int64, device=x.device
    )
    keep, add, mean, rstd, norm = dropout_residual_add_layernorm(
        x, seeds, residual.view(batch * seq, hidden), weight, bias, 0, EPS
    )
    return (
        seeds,
        keep.view(rand_shape),
        add.view(batch, seq, hidden),
        mean.view(batch, seq, 1),
        rstd.view(batch, seq, 1),
        norm.view(out_shape),
    )
