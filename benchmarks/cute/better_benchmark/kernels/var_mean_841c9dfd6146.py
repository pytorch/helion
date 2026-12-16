"""better-benchmark repro var_mean_841c9dfd6146 (timm visformer_small training).

A residual join followed by a BatchNorm training forward (eps 1e-5, momentum
0.1): an fp32 and a bf16 channels-last activation are added in fp32, and the
sum, which the graph also returns, is normalized with its batch statistics
over (N, H, W). The graph returns the sum, ``rstd``, the affine output in
bf16 and the centered sum ``add - mean`` in fp32, and updates the running
mean and running variance inputs in place. At 128x192x28x28 (e3b6f6ad)
Inductor emits five kernels:

- ``triton_poi_fused_add_0``: ``x + y`` over the flat dense storage of the
  channels-last activations (the bf16 one widened to fp32), stored in fp32:
  the sum is an output, and the statistics and the normalize read it.
- ``triton_red_fused_var_mean_1``: the first level of a split ``var_mean``
  over (N, H, W). The ``N*H*W`` rows of the sum's ``[N*H*W, C]`` view are cut
  into ``SPLITS`` (512) blocks of 196 rows, and a looped Welford reduction
  writes each block's per-channel mean, m2 and weight to three fp32
  ``[SPLITS, C]`` workspaces. The port's kernel writes four: the block's sum,
  mean and m2 in fp64 and its count in fp32 (below).
- ``triton_red_fused_var_mean_2``: the second level, a looped Welford combine
  of each of ``SPLITS2`` (4) blocks of 128 of those partials into three fp32
  ``[SPLITS2, C]`` workspaces.
- ``triton_per_fused_add_copy__mul_rsqrt_squeeze_var_mean_3``: a persistent
  combine of the remaining partials per channel into the mean and
  ``rsqrt(m2 / (N*H*W) + 1e-5)``, updating the running mean and running
  variance inputs in place (the graph's Bessel factor is the literal
  1.0001594642002871, 6272 / 6271 from the captured 128x7x7 activation, at
  every shape point).
- ``triton_poi_fused_add_convert_element_type_mul_squeeze_sub_unsqueeze_4``:
  one load of the sum and four per-channel loads: ``centered = add - mean``
  stored in fp32, and ``centered * rstd * weight + bias`` stored in bf16.
  Inductor's fp fusion contracts the affine's last product into its add,
  ``fma(centered * rstd, weight, bias)``, which the port states with
  ``torch.addcmul``: given the same mean and rstd, both backends' kernels
  store Inductor's bf16 values bit for bit (the twice-rounded affine differs
  from the fma in 107 of 4816896 stored elements of a 16x96x56x56
  activation). Inductor indexes the dense storage as one flat dimension with
  ``channel = index % C``; the port tiles the same storage as ``[N*H*W, C]``.

Both split levels divide evenly at this shape point, so each block is a whole
dim of a view (``[SPLITS, rows / SPLITS, C]`` and ``[SPLITS2,
SPLITS / SPLITS2, C]``) and the block statistics are reductions over that
dim, and the partials combine with the n-way (Chan) formula. Inductor splits
the repro's other two shape points differently: 128x384x14x14 (cf9ba6ac)
into 196 blocks of 128 rows and then 2 blocks of 98 partials, where the port
runs its own split (512 blocks of 49 rows, 4 of 128 partials), and
128x768x7x7 (d9d8b8eb) into 49 blocks of 128 rows that the persistent kernel
combines, four kernels in all, which ``forward()`` rejects before its first
launch (512 does not divide its 6272 rows).

The batch statistics are not computed the way Inductor's kernels compute
them. Inductor's reduction kernels run Welford recurrences in fp32
(``welford_reduce`` per element in lanes, ``welford_combine`` trees over the
lanes and the partials). The port takes a block's moments in one pass and in
fp64: the sum of the rows' deviations from the block's first row (the pivot)
and the sum of their squares, which round at 2**-53 for the fp32 sums this
port reduces, far below an fp32 ulp. The block's sum (the pivot times its
count plus the summed deviations), its mean (the pivot plus the mean
deviation) and its m2 (``sum_sq - sum * sum / count``, whose cancellation is
harmless about a pivot that is one of the block's values) go on in fp64
workspaces: partials rounded to fp32 add their own roundings to the result.
The second level adds the block sums of each of its blocks and combines their
second moments the same way; the last kernel adds the block sums and divides
once for the mean, takes the second moment about the first block's mean from
the block means' deviations (the stored means: no division per block), and
computes the variance and ``rstd = rsqrt(var + eps)`` in fp64 as well, so
each statistic it returns is rounded once, to fp32, from an fp64 value: in
fp32, ``torch.rsqrt`` is the GPU's approximate reciprocal square root on both
backends and in Inductor's kernel. The running statistics' momentum updates
are fp64 too (the variance's from the fp64 variance, the mean's from the
stored mean, the tensor the graph's update reads), with the graph's scalars
as the fp32 constants they are in the graph, and rounded once: in fp32 the
update rounds two or three times, depending on which product a compiler
contracts into the sum. No statistic is taken in fp32: an fp32 mean of a sum
carries the bias of the count's rounded reciprocal (fp32 ``/`` multiplies by
it on both backends, as in Inductor's Triton). A channel that holds an
infinity or a NaN gets NaN for the mean, rstd and both running statistics,
which is what Inductor's recurrence returns (inf - inf): its block stores a
NaN sum and m2 (the block's stored mean is infinite when the infinity sits
outside the pivot row). Finite values give a finite mean and rstd.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split for this shape: 512 blocks of 196 rows (100352 rows), then
# 4 blocks of 128 of those partials.
SPLITS = 512
SPLITS2 = 4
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
def residual_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # x (fp32), y (bf16): the flat storage of the channels-last activations.
    (numel,) = x.shape
    out = torch.empty([numel], dtype=x.dtype, device=x.device)
    for tile in hl.tile(numel):
        out[tile] = x[tile] + y[tile].to(torch.float32)
    return out


@helion.kernel(static_shapes=True)
def bn_welford_row_partials(
    x_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # x_rows: [SPLITS, rows_per_split, C] fp32, a view of the residual sum.
    splits, rows, channels = x_rows.shape
    sum_p = torch.empty([splits, channels], dtype=torch.float64, device=x_rows.device)
    mean_p = torch.empty([splits, channels], dtype=torch.float64, device=x_rows.device)
    m2_p = torch.empty([splits, channels], dtype=torch.float64, device=x_rows.device)
    weight_p = torch.empty(
        [splits, channels], dtype=torch.float32, device=x_rows.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        # The block's moments about its first row, in fp64: the deviations,
        # their squares and the sums of both round at 2**-53.
        pivot = x_rows[tile_s, 0, tile_c].to(torch.float64)
        shifted = x_rows[tile_s, :, tile_c].to(torch.float64) - pivot[:, None, :]
        shifted_sum = torch.sum(shifted, dim=1)
        shifted_sq = torch.sum(shifted * shifted, dim=1)
        offset = shifted_sum / rows
        block_sum = pivot * rows + shifted_sum
        # A block that holds an infinity has an infinite or NaN sum here and
        # a NaN m2 (inf - inf); its sum is stored as NaN, as Inductor's
        # recurrence returns the mean.
        spread = block_sum - block_sum
        sum_p[tile_s, tile_c] = torch.where(torch.isnan(spread), spread, block_sum)
        # The block's mean rides along: the combines take the block means'
        # deviations from it, without a division per block.
        mean_p[tile_s, tile_c] = pivot + offset
        m2_p[tile_s, tile_c] = shifted_sq - shifted_sum * offset
        weight_p[tile_s, tile_c] = hl.full([tile_s, tile_c], rows, torch.float32)
    return sum_p, mean_p, m2_p, weight_p


@helion.kernel(static_shapes=True)
def bn_welford_combine_partials(
    sum_p: torch.Tensor,
    mean_p: torch.Tensor,
    m2_p: torch.Tensor,
    weight_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # sum_p, mean_p, m2_p, weight_p: [SPLITS2, partials_per_split, C] views of
    # the first level's partials (fp64 sums, means and m2, fp32 counts).
    splits, partials, channels = sum_p.shape
    sum_q = torch.empty([splits, channels], dtype=torch.float64, device=sum_p.device)
    mean_q = torch.empty([splits, channels], dtype=torch.float64, device=sum_p.device)
    m2_q = torch.empty([splits, channels], dtype=torch.float64, device=sum_p.device)
    weight_q = torch.empty([splits, channels], dtype=torch.float32, device=sum_p.device)
    for tile_s, tile_c in hl.tile([splits, channels]):
        # The n-way (Chan) combine in fp64: the sums add, and the second
        # moment is taken about the block's first partial mean, a pivot
        # again, from the partial means' deviations.
        weights = weight_p[tile_s, :, tile_c].to(torch.float64)
        total = torch.sum(weights, dim=1)
        total_sum = torch.sum(sum_p[tile_s, :, tile_c], dim=1)
        pivot = mean_p[tile_s, 0, tile_c]
        shifted = mean_p[tile_s, :, tile_c] - pivot[:, None, :]
        shifted_sum = torch.sum(weights * shifted, dim=1)
        m2 = torch.sum(m2_p[tile_s, :, tile_c] + weights * shifted * shifted, dim=1)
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
    # sum_q, mean_q, m2_q: [SPLITS2, C] fp64 partials, weight_q their fp32
    # counts; running_*: [C] fp32, updated in place.
    splits, channels = sum_q.shape
    mean_out = torch.empty([channels], dtype=torch.float32, device=sum_q.device)
    rstd_out = torch.empty([channels], dtype=torch.float32, device=sum_q.device)
    for tile_c in hl.tile(channels):
        # The n-way (Chan) combine in fp64. The mean is the sum of the block
        # sums over the count; the second moment is taken about the first
        # block's mean, a pivot again, from the block means' deviations. The
        # mean, the variance and rstd round once, to fp32.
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
def bn_center_normalize(
    x_flat: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # x_flat: [N*H*W, C] fp32, a view of the residual sum; the rest [C] fp32.
    rows, channels = x_flat.shape
    # The graph's convert_element_type(..., torch.bfloat16).
    out = torch.empty([rows, channels], dtype=torch.bfloat16, device=x_flat.device)
    centered = torch.empty([rows, channels], dtype=x_flat.dtype, device=x_flat.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        diff = x_flat[tile_r, tile_c] - mean[tile_c]
        # mul(mul, weight) + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(diff * rstd, weight, bias).
        y = torch.addcmul(bias[tile_c], diff * rstd[tile_c], weight[tile_c])
        out[tile_r, tile_c] = y.to(out.dtype)
        centered[tile_r, tile_c] = diff
    return out, centered


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    x, y, running_mean, running_var, weight, bias = inputs[:6]
    n, c, h, w = x.shape
    rows = n * h * w
    # Checked before the statistics kernels update the running statistics in
    # place: the kernels read views of the channels-last storage, and both
    # split levels' blocks are a dim of one.
    if not (
        x.is_contiguous(memory_format=torch.channels_last)
        and y.is_contiguous(memory_format=torch.channels_last)
    ):
        raise ValueError("this port handles channels-last activations")
    if rows % SPLITS != 0:
        raise ValueError(f"this port splits N*H*W into {SPLITS} blocks")
    add = residual_add(x.permute(0, 2, 3, 1).view(-1), y.permute(0, 2, 3, 1).view(-1))
    sum_p, mean_p, m2_p, weight_p = bn_welford_row_partials(
        add.view(SPLITS, rows // SPLITS, c)
    )
    sum_q, mean_q, m2_q, weight_q = bn_welford_combine_partials(
        sum_p.view(SPLITS2, SPLITS // SPLITS2, c),
        mean_p.view(SPLITS2, SPLITS // SPLITS2, c),
        m2_p.view(SPLITS2, SPLITS // SPLITS2, c),
        weight_p.view(SPLITS2, SPLITS // SPLITS2, c),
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
    out, centered = bn_center_normalize(add.view(rows, c), mean, rstd, weight, bias)
    return (
        add.view(n, h, w, c).permute(0, 3, 1, 2),
        rstd,
        out.view(n, h, w, c).permute(0, 3, 1, 2),
        centered.view(n, h, w, c).permute(0, 3, 1, 2),
        running_mean,
        running_var,
    )
