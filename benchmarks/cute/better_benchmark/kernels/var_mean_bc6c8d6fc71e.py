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

So per element that kernel loads the residual and the sublayer output once
each, draws once, stores the mask and the fp32 sum, reads the stored sum back
once, loads the weight and the bias and stores the bf16 output; per row it
stores the mean and ``rstd``. The port's kernel makes the same loads, draws
and stores, in that order, and does not read the stored sum back (below).
Inductor's fp fusion contracts two products into the adds that read them: the
dropout scale, ``fma(mask * x, 1.1111111111111112, residual)``, and the
affine, ``fma(normalized, weight, bias)``. The port states them with
``torch.add(..., alpha=)`` and ``torch.addcmul``; written as a product and an
add, Helion's Triton backend rounds both twice (a quarter of the fp32 sums an
ulp off Inductor's), and with them the port's sum equals Inductor's bit for
bit.

``hl.rand([tile, hidden], seed)`` uses the row-major flat index as its Philox
offset, like Inductor, and ``cute_rng_stream="word0"`` keeps Inductor's stream
on both backends (one Philox4x32-10 evaluation per element, keeping word 0;
see PORTING.md), so the mask is bit-identical to Inductor's. Eager PyTorch
draws ``inductor_seeds`` from another range (``randint(2**63 - 1)``) and
``inductor_random`` from its global generator, so the checks compare all six
outputs with Inductor's compiled outputs (``common.AnchoredGate``), the seeds
and the mask exactly.

The row statistics and the normalize are those of Inductor's persistent
kernel for this graph, not of the looped one. The looped kernel folds a
row's ``var_mean`` with a Welford recurrence in fp32 (``welford_reduce`` per
element in lanes, a ``welford_combine`` tree over the lanes) and normalizes
the stored sum it reads back. A persistent kernel of Inductor's takes the
graph's ``var_mean`` in its two reductions instead (``welford_reduce_fallback``:
the sum over the count, then the sum of the squared deviations from that
mean) and normalizes the row it holds, with no read-back: it is the compile
``inductor_cdmk`` times at this shape point, and the repro's hand-written
oracle, the fastest baseline here, computes the same statements. The port's
kernel takes those two reductions too, in fp32: ``torch.mean`` of the sum,
the mean of the squared deviations from it, ``rsqrt(var + 1e-5)`` and the
normalize of the row it holds. Between the two reductions it takes one
more, the mean of the deviations from the first mean: what the fp32 sum
lost. It is added to the first mean, and taken from the deviations before
they are squared. With that a row of one fp32 value (whose sum does not
overflow) has its value as the mean and no variance, as a Welford
recurrence gives them, at any config,
and a row of two adjacent fp32 values in equal numbers the variance of
half an ulp's deviations: the sum of 2560 equal values is no fp32 number in
general, so the plain two reductions, the oracle's and the persistent
kernel's, leave such a row's mean an ulp off (hundreds where one thread
adds a row in order) and its LayerNorm output at 316 times that instead
of the bias. The correction has limits of its own. Each deviation is
rounded once, at up to half an ulp of the deviation, so where the first
mean as computed is below a quarter of an ulp of every element of the row
the deviations are the elements and the correction adds that first mean a
second time. And the first sum is a plain fp32 sum, as the oracle's and the
persistent kernel's: a finite row whose sum overflows (2560 values above
1.3e35) is NaN, where eager's and Inductor's recurrences keep its mean.
Taking the row's statistics in fp32 is the user's decision of 2026-12-26
for this port (PORTING.md, "Counts and statistics"); the correction is the
port's own, a trade of the mean's readings below for the rows of one and of
two values. Before that decision the
port took the row's moments about a pivot in fp64, exact and rounded once,
and kept the looped kernel's read-back, which cost its kernel some 7 us of
43 on a GB300.
With fp32 statistics the CuTe backend takes neither the recurrence nor the
read-back here: it has no lowering for an ``hl.reduce`` combine function
over a row that holds an ``hl.rand`` draw (such a row stays persistent, split
across per-thread lanes), and it declines two reductions followed by a
read-back of the stored sum; an inner loop over the row with a Welford fold
of each chunk compiles, and at the default config its mean and ``rstd`` are
eight times further from the default compile's than Inductor's other
compiles are.

On the repro's inputs the gate reads the port's mean 3.5e-8 and its ``rstd``
1.2e-7 from the default compile's (the largest difference of a row, at the
pick of a cold search), where it reads Inductor's other compiles 1.5e-8 to
2.1e-8 and 1.2e-7, and the fp64 moments 1.5e-8 and 1.2e-7. Against the
float64 statistics of the sum a call stored, the mean is 1.0e-8 off on
average at that pick and ``rstd`` 0.46 ulp, where Inductor's compiles read
2.1e-9 to 2.8e-9 and 0.46 to 0.49 ulp and the plain two reductions 2.3e-9
and 0.46: the correction's own fp32 sum is the difference on these centered
rows, a tenth of an fp32 ulp of their values. The order of the fp32 adds is
the config's: on rows that are not centered (ReLU outputs, a coarse grid)
the mean and ``rstd`` are 0.28 and 0.47 ulp from the exact ones on Triton
and 0.79 and 0.90 at CuTe's default config
(``test/test_better_benchmark_statistics.py``).
A row that holds an infinity or a NaN gets NaN for the mean, ``rstd`` and
the LayerNorm output (the deviations from an infinite first mean are not
numbers), which is what Inductor's recurrence returns unless the infinity
is the last element it folds.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True, cute_rng_stream="word0")
def dropout_residual_add_layernorm(
    x: torch.Tensor,
    seeds: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    seed_index: hl.constexpr,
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
        # The row's statistics in the reductions of the graph's var_mean, in
        # fp32: the mean of the sum, then the mean of the squared deviations
        # from it. Between the two, the mean of the deviations from the first
        # mean says what the fp32 sum lost. It is added to the first mean for
        # the mean the kernel returns and normalizes with, and it is taken
        # from the deviations before they are squared (before the mean is
        # rounded: a row of two adjacent fp32 values in equal numbers has
        # deviations of half an ulp). A row of one value has that value as
        # its mean and no variance, as a Welford recurrence gives them.
        first = torch.mean(summed, dim=-1)
        shifted = summed - first[:, None]
        offset = torch.mean(shifted, dim=-1)
        mean = first + offset
        deviation = shifted - offset[:, None]
        var = torch.mean(deviation * deviation, dim=-1)
        rstd = torch.rsqrt(var + 1e-05)
        mean_out[tile_r] = mean
        rstd_out[tile_r] = rstd
        normalized = (summed - mean[:, None]) * rstd[:, None]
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
        x, seeds, residual.view(batch * seq, hidden), weight, bias, 0
    )
    return (
        seeds,
        keep.view(rand_shape),
        add.view(batch, seq, hidden),
        mean.view(batch, seq, 1),
        rstd.view(batch, seq, 1),
        norm.view(out_shape),
    )
