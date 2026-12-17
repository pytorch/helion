"""better-benchmark repro var_mean_2e254a2827d8 (timm/train/mobilenetv2_100).

A BatchNorm training forward (eps 1e-5, momentum 0.1) on a channels-last bf16
activation, followed by ReLU6. At the ported shape point (46238279,
128x144x56x56) Inductor emits four kernels:

- ``triton_red_fused_convert_element_type_var_mean_0``: the first level of a
  split ``var_mean`` over (N, H, W). The ``N*H*W`` rows of the
  ``[N*H*W, C]`` view are cut into blocks of ``rows_per_split`` (680) rows,
  the last one partial, and a looped Welford reduction writes each block's
  per-channel mean, m2 and weight to three fp32 ``[splits, C]`` workspaces.
- ``triton_red_fused_convert_element_type_var_mean_1``: the second level, a
  looped Welford combine of blocks of ``partials_per_split`` (119) of those
  partials (the last block partial) into three fp32 ``[splits2, C]``
  workspaces.
- ``triton_per_fused_add_convert_element_type_copy__mul_rsqrt_squeeze_var_mean_2``:
  a persistent combine of the remaining partials per channel into the mean and
  ``rsqrt(m2 / (N*H*W) + 1e-5)``, updating the running mean and running
  variance inputs in place (the graph's Bessel factor is the literal
  1.0001594642002871, 6272 / 6271 from the captured 128x7x7 activation, at
  every shape point).
- ``triton_poi_fused_add_clamp_max_clamp_min_convert_element_type_mul_sub_unsqueeze_3``:
  pointwise ``y = (x - mean) * rstd * weight + bias`` and
  ``clamp_max(clamp_min(y, 0), 6)`` stored in bf16. Like Inductor (no
  ``emulate_precision_casts``), the graph's bf16 rounding of ``y`` before the
  clamps is not materialized; with bounds that bf16 represents exactly the
  stored value is the same either way. Inductor's fp fusion contracts the
  affine's last product into its add, ``fma((x - mean) * rstd, weight,
  bias)``, which the port states with ``torch.addcmul``: every element of
  Inductor's output and of both backends' equals the clamp of that fma,
  recomputed from the implementation's own mean and rstd outputs. Written as
  a product and an add, both backends round twice (644 of the 57802752 bf16
  elements differ).

The port handles the repro's channels-last points (timm's, the ported one
among them); ``forward()`` rejects the contiguous NCHW ones (torchbench
mobilenet_v2's) before its first launch, which would update the running
statistics.

The split blocks are not whole tensor dims (the last block of each level is
partial), so the two split kernels loop over a block's rows with an explicit
``hl.tile`` and masked loads, adding each chunk's sums to the block's.

The batch statistics are not computed the way Inductor's kernels compute
them (PORTING.md, Counts and statistics). Inductor's reduction kernels run
Welford recurrences in fp32 (``welford_combine`` per element in lanes, and
trees over the lanes and the partials). The port takes a block's moments in
one pass and in fp64: the sum of the rows' deviations from the block's first
row (the pivot) and the sum of their squares. For bf16 values these
deviations and their squares are exact in fp64 (while the block's values stay
within a factor 2**17 of the pivot), and so are their sums while they fit 53
bits; past that, and for other dtypes, they round at 2**-53. The chunks that
the loop cuts a block into add their sums to the block's, without a fold. The
block's sum (the pivot times its count plus the summed deviations), its mean
(the pivot plus the mean deviation) and its m2 (``sum_sq - sum * sum /
count``, whose cancellation is harmless about a pivot that is one of the
block's values) go on in fp64 workspaces: four workspaces per level where
Inductor passes three, three of them in fp64. The second level adds the block
sums of each of its blocks (exactly) and combines their second moments the
same way; the last statistics kernel adds the block sums and divides once for
the mean, takes the second moment about the first block's mean from the block
means' deviations (the stored means: no division per block), and computes the
variance and ``rstd = rsqrt(var + eps)`` in fp64 as well, so each statistic
it returns is rounded once, to fp32, from an fp64 value. The running
statistics' momentum updates are fp64 too (the variance's from the fp64
variance, the mean's from the stored mean, the tensor the graph's update
reads), with the graph's scalars as the fp32 constants they are in the graph,
and rounded once. A channel that holds an infinity or a NaN gets NaN for the
mean, rstd and both running statistics, which is what Inductor's recurrence
returns (inf - inf): its block stores a NaN sum and m2. Finite values give a
finite mean and rstd.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split for this shape: 591 blocks of 680 rows (401408 rows), then
# 5 blocks of 119 of those partials.
ROWS_PER_SPLIT = 680
PARTIALS_PER_SPLIT = 119
# The graph's scalars as the fp32 constants they are in its fp32 ops, in eager
# on CUDA and in Inductor's kernels alike: eps, the momentum weights of the
# batch and of the running statistics, and the unbiased-variance factor (the
# graph's literal, 6272 / 6271, at every shape point). The last statistics
# kernel computes with them in fp64, where the literals would be other numbers
# (fp64's 0.9 is 0.4 fp32 ulps above fp32's).
EPS, MOMENTUM, KEEP, UNBIAS = torch.tensor(
    [1e-05, 0.1, 0.9, 1.0001594642002871], dtype=torch.float32
).tolist()


@helion.kernel(static_shapes=True)
def bn_welford_row_partials(
    x_flat: torch.Tensor, rows_per_split: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # x_flat: [N*H*W, C] bf16, a view of the channels-last input.
    rows, channels = x_flat.shape
    splits = (rows + rows_per_split - 1) // rows_per_split
    sum_p = torch.empty([splits, channels], dtype=torch.float64, device=x_flat.device)
    mean_p = torch.empty([splits, channels], dtype=torch.float64, device=x_flat.device)
    m2_p = torch.empty([splits, channels], dtype=torch.float64, device=x_flat.device)
    weight_p = torch.empty(
        [splits, channels], dtype=torch.float32, device=x_flat.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        # The block's moments about its first row, in fp64: the deviations of
        # bf16 values and their squares are exact there, and so are their sums
        # while they fit 53 bits, whatever chunks the block is cut into.
        first = tile_s.index * rows_per_split
        pivot = hl.load(x_flat, [first, tile_c], extra_mask=(first < rows)[:, None]).to(
            torch.float64
        )
        shifted_sum = hl.zeros([tile_s, tile_c], dtype=torch.float64)
        shifted_sq = hl.zeros([tile_s, tile_c], dtype=torch.float64)
        for tile_r in hl.tile(rows_per_split):
            row = first[:, None] + tile_r.index[None, :]
            valid = (row < rows) & (tile_r.index[None, :] < rows_per_split)
            values = hl.load(x_flat, [row, tile_c], extra_mask=valid[:, :, None]).to(
                torch.float64
            )
            # A masked load reads zeros: the deviations are selected, so
            # that a masked lane adds nothing to either sum.
            shifted = torch.where(valid[:, :, None], values - pivot[:, None, :], 0.0)
            shifted_sum = shifted_sum + torch.sum(shifted, dim=1)
            shifted_sq = shifted_sq + torch.sum(shifted * shifted, dim=1)
        # The block's rows: rows_per_split, fewer in the last block.
        count = torch.clamp(rows - first, max=rows_per_split).to(torch.float64)[:, None]
        offset = shifted_sum / count
        block_sum = pivot * count + shifted_sum
        # A block that holds an infinity has an infinite or NaN sum here and
        # a NaN m2 (inf - inf); its sum is stored as NaN, as Inductor's
        # recurrence returns the mean.
        spread = block_sum - block_sum
        sum_p[tile_s, tile_c] = torch.where(torch.isnan(spread), spread, block_sum)
        # The block's mean rides along: the combines take the block means'
        # deviations from it, without a division per block.
        mean_p[tile_s, tile_c] = pivot + offset
        m2_p[tile_s, tile_c] = shifted_sq - shifted_sum * offset
        weight_p[tile_s, tile_c] = hl.zeros(
            [tile_s, tile_c], dtype=torch.float32
        ) + count.to(torch.float32)
    return sum_p, mean_p, m2_p, weight_p


@helion.kernel(static_shapes=True)
def bn_welford_combine_partials(
    sum_p: torch.Tensor,
    mean_p: torch.Tensor,
    m2_p: torch.Tensor,
    weight_p: torch.Tensor,
    partials_per_split: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # sum_p, mean_p, m2_p: [partials, C] fp64 partials, weight_p their fp32
    # counts.
    partials, channels = sum_p.shape
    splits = (partials + partials_per_split - 1) // partials_per_split
    sum_q = torch.empty([splits, channels], dtype=torch.float64, device=sum_p.device)
    mean_q = torch.empty([splits, channels], dtype=torch.float64, device=sum_p.device)
    m2_q = torch.empty([splits, channels], dtype=torch.float64, device=sum_p.device)
    weight_q = torch.empty([splits, channels], dtype=torch.float32, device=sum_p.device)
    for tile_s, tile_c in hl.tile([splits, channels]):
        # The n-way (Chan) combine in fp64: the sums add exactly, and the
        # second moment is taken about the block's first partial mean, a
        # pivot again, from the partial means' deviations.
        first = tile_s.index * partials_per_split
        pivot = hl.load(mean_p, [first, tile_c], extra_mask=(first < partials)[:, None])
        total = hl.zeros([tile_s, tile_c], dtype=torch.float64)
        total_sum = hl.zeros([tile_s, tile_c], dtype=torch.float64)
        shifted_sum = hl.zeros([tile_s, tile_c], dtype=torch.float64)
        m2 = hl.zeros([tile_s, tile_c], dtype=torch.float64)
        for tile_r in hl.tile(partials_per_split):
            idx = first[:, None] + tile_r.index[None, :]
            valid = (idx < partials) & (tile_r.index[None, :] < partials_per_split)
            mask = valid[:, :, None]
            # A masked load reads zeros: a masked lane has no weight, and
            # adds nothing to any of the sums.
            sums = hl.load(sum_p, [idx, tile_c], extra_mask=mask)
            means = hl.load(mean_p, [idx, tile_c], extra_mask=mask)
            m2s = hl.load(m2_p, [idx, tile_c], extra_mask=mask)
            weights = hl.load(weight_p, [idx, tile_c], extra_mask=mask).to(
                torch.float64
            )
            shifted = means - pivot[:, None, :]
            weighted = weights * shifted
            total = total + torch.sum(weights, dim=1)
            total_sum = total_sum + torch.sum(sums, dim=1)
            shifted_sum = shifted_sum + torch.sum(weighted, dim=1)
            m2 = m2 + torch.sum(m2s + weighted * shifted, dim=1)
        sum_q[tile_s, tile_c] = total_sum
        mean_q[tile_s, tile_c] = total_sum / total
        m2_q[tile_s, tile_c] = (m2 * total - shifted_sum * shifted_sum) / total
        weight_q[tile_s, tile_c] = total.to(torch.float32)
    return sum_q, mean_q, m2_q, weight_q


@helion.kernel(static_shapes=True)
def bn_stats_running_update(
    sum_q: torch.Tensor,
    mean_q: torch.Tensor,
    m2_q: torch.Tensor,
    weight_q: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    eps: hl.constexpr,
    momentum: hl.constexpr,
    keep: hl.constexpr,
    unbias: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    # sum_q, mean_q, m2_q: [splits, C] fp64 partials, weight_q their fp32
    # counts; running_*: [C] fp32, updated in place.
    splits, channels = sum_q.shape
    mean_out = torch.empty([channels], dtype=torch.float32, device=sum_q.device)
    rstd_out = torch.empty([channels], dtype=torch.float32, device=sum_q.device)
    for tile_c in hl.tile(channels):
        # The n-way (Chan) combine in fp64. The mean is the sum of the block
        # sums (exact, like them) over the count; the second moment is taken
        # about the first block's mean, a pivot again, from the block means'
        # deviations. The mean, the variance and rstd round once, to fp32.
        weights = weight_q[:, tile_c].to(torch.float64)
        total = torch.sum(weights, dim=0)
        mean64 = torch.sum(sum_q[:, tile_c], dim=0) / total
        pivot = mean_q[0, tile_c]
        shifted = mean_q[:, tile_c] - pivot[None, :]
        shifted_sum = torch.sum(weights * shifted, dim=0)
        m2 = torch.sum(m2_q[:, tile_c] + weights * shifted * shifted, dim=0)
        mean = mean64.to(torch.float32)
        # The weights sum to N*H*W exactly; m2 - shifted_sum**2 / total over
        # total, in one division.
        var64 = (m2 * total - shifted_sum * shifted_sum) / (total * total)
        # rstd from the fp64 variance, rounded once: fp64 rsqrt is within an
        # fp64 ulp; fp32 rsqrt is the GPU's approximation (in Inductor's too).
        rstd_out[tile_c] = torch.rsqrt(var64 + eps).to(torch.float32)
        # The momentum updates in fp64, rounded once: of the fp64 variance,
        # and of the mean as it is stored. In fp32 the two products' sum rounds
        # two or three times (Inductor's kernel: twice, the running one fused).
        running_var[tile_c] = (
            var64 * unbias * momentum + running_var[tile_c].to(torch.float64) * keep
        ).to(torch.float32)
        running_mean[tile_c] = (
            mean.to(torch.float64) * momentum
            + running_mean[tile_c].to(torch.float64) * keep
        ).to(torch.float32)
        mean_out[tile_c] = mean
    return mean_out, rstd_out


@helion.kernel(static_shapes=True)
def bn_normalize_relu6(
    x_flat: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # x_flat: [N*H*W, C] bf16, a view of the channels-last input.
    rows, channels = x_flat.shape
    out = torch.empty([rows, channels], dtype=x_flat.dtype, device=x_flat.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        y = (x_flat[tile_r, tile_c].to(torch.float32) - mean[tile_c]) * rstd[tile_c]
        # mul(mul, weight) + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(y, weight, bias).
        y = torch.addcmul(bias[tile_c], y, weight[tile_c])
        y = torch.clamp_max(torch.clamp_min(y, 0.0), 6.0)
        out[tile_r, tile_c] = y.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    x, running_mean, running_var, weight, bias = inputs[:5]
    if not x.is_contiguous(memory_format=torch.channels_last):
        # The repro's torchbench mobilenet_v2 shape points are contiguous
        # NCHW; timm's, the ported point among them, are channels-last.
        raise ValueError("this port handles channels-last activations")
    n, c, h, w = x.shape
    rows = n * h * w
    x_flat = x.permute(0, 2, 3, 1).view(rows, c)
    sum_p, mean_p, m2_p, weight_p = bn_welford_row_partials(x_flat, ROWS_PER_SPLIT)
    sum_q, mean_q, m2_q, weight_q = bn_welford_combine_partials(
        sum_p, mean_p, m2_p, weight_p, PARTIALS_PER_SPLIT
    )
    mean, rstd = bn_stats_running_update(
        sum_q,
        mean_q,
        m2_q,
        weight_q,
        running_mean,
        running_var,
        EPS,
        MOMENTUM,
        KEEP,
        UNBIAS,
    )
    out = bn_normalize_relu6(x_flat, mean, rstd, weight, bias)
    return (
        mean.view(1, c, 1, 1),
        rstd.view(1, c, 1, 1),
        out.view(n, h, w, c).permute(0, 3, 1, 2),
        running_mean,
        running_var,
    )
