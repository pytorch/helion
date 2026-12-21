"""better-benchmark repro var_mean_302622e401f9 (timm inception_v3, adv_inception_v3 training).

A BatchNorm training forward (eps 1e-3, momentum 0.1) on a channels-last bf16
activation, followed by ReLU, a max pooling that also returns its window
offsets (3x3 window, stride 2, no padding, dilation 1, floor mode) and the
next block's 3x3 average pool of the pooled activation (stride 1, padding 1,
padded cells counted). Inductor emits six kernels:

- ``triton_red_fused_convert_element_type_var_mean_0``: the first level of a
  split ``var_mean`` over (N, H, W). The ``N*H*W`` rows of the ``[N*H*W, C]``
  view are cut into ``SPLITS`` (568) blocks of 1136 rows, and a looped Welford
  reduction writes each block's per-channel mean, m2 and weight to three fp32
  ``[SPLITS, C]`` workspaces.
- ``triton_red_fused_convert_element_type_var_mean_1``: the second level, a
  looped Welford combine of blocks of ``PARTIALS_PER_SPLIT`` (114) of those
  partials (the last block partial, its loads masked) into three fp32
  ``[splits2, C]`` workspaces (5 blocks).
- ``triton_per_fused_add_convert_element_type_copy__mul_rsqrt_squeeze_var_mean_2``:
  a persistent combine of the remaining partials per channel into the mean and
  ``rsqrt(m2 / (N*H*W) + 1e-3)``, updating the running mean and running
  variance inputs in place (the graph's Bessel factor is the literal
  1.00000154979411, 645248 / 645247).
- ``triton_poi_fused_add_convert_element_type_mul_relu_sub_unsqueeze_3``:
  ``relu((x - mean) * rstd * weight + bias)`` stored in a bf16 channels-last
  buffer. Like Inductor (no ``emulate_precision_casts``), the graph's bf16
  rounding before the ReLU stays in fp32. Inductor indexes the dense storage
  as one flat dimension with ``channel = index % C``; the port tiles the same
  storage as ``[N*H*W, C]``. Inductor's fp fusion contracts the affine's last
  product into its add, ``fma((x - mean) * rstd, weight, bias)``, which the
  port states with ``torch.addcmul``: every bf16 element that Inductor's
  kernel for these nodes stores equals the ReLU of that fma (compiled alone,
  4816896 elements), and so does the port's on both backends. Written as a
  product and an add, the Triton backend rounds twice (16 of those elements
  differ), while CuTe's compiler contracts the product itself.
- ``triton_poi_fused__low_memory_max_pool_with_offsets_add_convert_element_type_mul_relu_sub_unsqueeze_4``:
  each element of the dense channels-last ``[N, C, OH, OW]`` outputs loads its
  ``kernel_h * kernel_w`` window of the bf16 activation (nine unmasked loads,
  widened to fp32). The pooled value folds them with a NaN-propagating
  maximum in row-major window order and is stored in bf16. The int8 offset
  (the window position ``i * kernel_w + j`` of the maximum) comes from a
  second fold, Inductor's argmax combine: a running best value and its
  offset, where the best is kept when it is greater than or equal to the next
  value or is a NaN, so the first of equal values wins and the first NaN wins
  over everything. Inductor indexes the output as one flat dimension and
  recovers ``(n, oh, ow, c)`` from it with divisions and remainders; the port
  tiles those four dimensions of the same storage (``[N, H, W, C]`` and
  ``[N, OH, OW, C]`` views) and gathers the window with the same affine index
  math, ``(oh * stride_h + i, ow * stride_w + j)``.
- ``triton_poi_fused_avg_pool2d_5``: a pointwise kernel over the same
  ``[N, OH, OW, C]`` storage that reads the pooled activation at the nine
  window positions, each load masked to the image, sums them in fp32 in
  row-major window order and divides by the window's cell count
  ``(hend - hstart) * (wend - wstart)`` (computed from the output position,
  a true division; it is 9 everywhere for this pool) before the bf16 store.

The first split level divides evenly at the repro's shape point (645248 rows),
so each block is a whole dim of a ``[SPLITS, rows / SPLITS, C]`` view and the
block statistics are reductions over that dim. The second level's blocks are
not whole tensor dims (the last one holds 112 partials), so that kernel loops
over a block's partials with an explicit ``hl.tile`` and masked loads, adding
each chunk's sums to the block's.

The batch statistics are not computed the way Inductor's kernels compute
them. Inductor's reduction kernels run Welford recurrences in fp32
(``welford_reduce`` per element in lanes, ``welford_combine`` trees over the
lanes and the partials). The port takes a block's moments in one pass and in
fp64: the sum of the rows' deviations from the block's first row (the pivot)
and the sum of their squares. For bf16 values these deviations and their
squares are exact in fp64 (while the block's values stay within a factor
2**17 of the pivot), and so are their sums while they fit 53 bits; past that,
and for other dtypes, they round at 2**-53. The block's sum (the pivot times
its count plus the summed deviations), its mean (the pivot plus the mean
deviation) and its m2 (``sum_sq - sum * sum / count``, whose cancellation is
harmless about a pivot that is one of the block's values) go on in fp64
workspaces: partials rounded to fp32 add their own roundings to the result,
several ulps of the mean or of rstd where blocks have few rows. The second
level adds the block sums of each of its blocks (exactly) and combines their
second moments the same way; the last statistics kernel adds the block sums
and divides once for the mean, takes the second moment about the first
block's mean from the block means' deviations (the stored means: no division
per block), and computes the variance and ``rstd = rsqrt(var + eps)`` in fp64
as well, so each statistic it returns is rounded once, to fp32, from an fp64
value: in fp32, ``torch.rsqrt`` is the GPU's approximate reciprocal square
root on both backends and in Inductor's kernel, off by more than half an ulp
in one direction over ranges of its argument (in fp64 it measured within one
fp64 ulp on both). The running statistics' momentum updates are fp64 too (the
variance's from the fp64 variance, the mean's from the stored mean), with the
graph's scalars as the fp32 constants they are in the graph, and rounded
once: in fp32 the update rounds two or three times, depending on which
product a compiler contracts into the sum. The running mean's update reads
the stored fp32 mean, the tensor the graph's update reads: where ``0.1 *
mean`` and ``0.9 * running_mean`` cancel, that mean's half ulp is a larger
share of the result. No statistic is taken in fp32: an fp32 mean of a sum
carries the bias of the count's rounded reciprocal (fp32 ``/`` multiplies by
it on both backends, as in Inductor's Triton), and an fp32 sum of squared
deviations rounds one way on bf16 data, whose squares are exact numbers with
biased low bits. A channel that holds an infinity or a NaN gets NaN for the
mean, rstd and both running statistics, which is what Inductor's recurrence
returns (inf - inf), and ``torch.var_mean`` too unless the infinity is the
last element it folds: its block stores a NaN sum and m2 (the block's stored
mean is infinite when the infinity sits outside the pivot row). Finite values
give a finite mean and rstd.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split for this shape: 568 blocks of 1136 rows (645248 rows), then
# 5 blocks of 114 of those partials (the last one holds 112).
SPLITS = 568
PARTIALS_PER_SPLIT = 114
# The graph's scalars as the fp32 constants they are in its fp32 ops, in eager
# on CUDA and in Inductor's kernels alike: eps, the momentum weights of the
# batch and of the running statistics, and the unbiased-variance factor (the
# graph's literal, 645248 / 645247). The last statistics kernel computes with
# them in fp64, where the literals would be other numbers (fp64's 0.9 is 0.4
# fp32 ulps above fp32's).
EPS, MOMENTUM, KEEP, UNBIAS = torch.tensor(
    [0.001, 0.1, 0.9, 1.00000154979411], dtype=torch.float32
).tolist()


@helion.kernel(static_shapes=True)
def bn_welford_row_partials(
    x_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # x_rows: [SPLITS, rows_per_split, C] bf16, a view of the channels-last input.
    splits, rows, channels = x_rows.shape
    sum_p = torch.empty([splits, channels], dtype=torch.float64, device=x_rows.device)
    mean_p = torch.empty([splits, channels], dtype=torch.float64, device=x_rows.device)
    m2_p = torch.empty([splits, channels], dtype=torch.float64, device=x_rows.device)
    weight_p = torch.empty(
        [splits, channels], dtype=torch.float32, device=x_rows.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        # The block's moments about its first row, in fp64: the deviations of
        # bf16 values and their squares are exact there, and so are their sums
        # while they fit 53 bits.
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
def bn_normalize_relu(
    x_flat: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # x_flat: [N*H*W, C] bf16, a view of the channels-last input; the rest [C].
    rows, channels = x_flat.shape
    out = torch.empty([rows, channels], dtype=x_flat.dtype, device=x_flat.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        y = (x_flat[tile_r, tile_c].to(torch.float32) - mean[tile_c]) * rstd[tile_c]
        # mul(mul, weight) + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(y, weight, bias).
        y = torch.addcmul(bias[tile_c], y, weight[tile_c])
        out[tile_r, tile_c] = torch.relu(y).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def max_pool_with_offsets(
    x: torch.Tensor,
    kernel_h: hl.constexpr,
    kernel_w: hl.constexpr,
    stride_h: hl.constexpr,
    stride_w: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    # x: [N, H, W, C], the storage-order view of the channels-last activation.
    n, height, width, channels = x.shape
    out_h = (height - kernel_h) // stride_h + 1
    out_w = (width - kernel_w) // stride_w + 1
    out = torch.empty([n, out_h, out_w, channels], dtype=x.dtype, device=x.device)
    offsets = torch.empty(
        [n, out_h, out_w, channels], dtype=torch.int8, device=x.device
    )
    for tile_n, tile_h, tile_w, tile_c in hl.tile([n, out_h, out_w, channels]):
        # The window's first row and column.
        row = tile_h.index * stride_h
        col = tile_w.index * stride_w
        first = hl.load(x, [tile_n, row, col, tile_c]).to(torch.float32)
        # Two folds over the window, as in Inductor's kernel: the pooled value
        # (a NaN-propagating maximum) and the argmax's best value and offset.
        pooled = first
        best = first
        best_offset = hl.zeros([tile_n, tile_h, tile_w, tile_c], dtype=torch.int64)
        for offset in hl.static_range(1, kernel_h * kernel_w):
            i = offset // kernel_w
            j = offset % kernel_w
            value = hl.load(x, [tile_n, row + i, col + j, tile_c]).to(torch.float32)
            pooled = torch.maximum(pooled, value)
            # Inductor's argmax combine keeps the best when it is greater, when
            # it alone is a NaN, or when the two are equal or both NaN and the
            # best's offset is the smaller one, which it always is here.
            keep_best = (best >= value) | torch.isnan(best)
            best_offset = torch.where(keep_best, best_offset, offset)
            best = torch.where(keep_best, best, value)
        out[tile_n, tile_h, tile_w, tile_c] = pooled.to(out.dtype)
        offsets[tile_n, tile_h, tile_w, tile_c] = best_offset.to(torch.int8)
    return out, offsets


@helion.kernel(static_shapes=True)
def avg_pool_3x3(x: torch.Tensor) -> torch.Tensor:
    # x: [N, H, W, C], the storage-order view of the channels-last input.
    n, height, width, channels = x.shape
    out = torch.empty([n, height, width, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_h, tile_w, tile_c in hl.tile([n, height, width, channels]):
        h = tile_h.index
        w = tile_w.index
        # Which neighbours of each output position lie inside the image.
        above = (h >= 1)[None, :, None, None]
        below = (h + 1 < height)[None, :, None, None]
        left = (w >= 1)[None, None, :, None]
        right = (w + 1 < width)[None, None, :, None]

        # The 3x3 window in row-major order, v<row><col>.
        v00 = hl.load(x, [tile_n, h - 1, w - 1, tile_c], extra_mask=above & left)
        v01 = hl.load(x, [tile_n, h - 1, tile_w, tile_c], extra_mask=above)
        v02 = hl.load(x, [tile_n, h - 1, w + 1, tile_c], extra_mask=above & right)
        v10 = hl.load(x, [tile_n, tile_h, w - 1, tile_c], extra_mask=left)
        v11 = x[tile_n, tile_h, tile_w, tile_c]
        v12 = hl.load(x, [tile_n, tile_h, w + 1, tile_c], extra_mask=right)
        v20 = hl.load(x, [tile_n, h + 1, w - 1, tile_c], extra_mask=below & left)
        v21 = hl.load(x, [tile_n, h + 1, tile_w, tile_c], extra_mask=below)
        v22 = hl.load(x, [tile_n, h + 1, w + 1, tile_c], extra_mask=below & right)
        total = (
            v00.to(torch.float32)
            + v01.to(torch.float32)
            + v02.to(torch.float32)
            + v10.to(torch.float32)
            + v11.to(torch.float32)
            + v12.to(torch.float32)
            + v20.to(torch.float32)
            + v21.to(torch.float32)
            + v22.to(torch.float32)
        )

        # count_include_pad: the window [h - 1, h + 2) x [w - 1, w + 2)
        # clipped to the padded image [-1, H + 1) x [-1, W + 1).
        h_cells = torch.clamp(h + 2, max=height + 1) - (h - 1)
        w_cells = torch.clamp(w + 2, max=width + 1) - (w - 1)
        cells = (h_cells[:, None] * w_cells[None, :]).to(torch.float32)
        out[tile_n, tile_h, tile_w, tile_c] = (total / cells[None, :, :, None]).to(
            out.dtype
        )
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    x, running_mean, running_var, weight, bias = inputs[:5]
    kernel_h, kernel_w = inputs[5]  # _shape_param_0 = kernel_size
    stride_h, stride_w = inputs[6]  # _shape_param_1 = stride
    n, c, h, w = x.shape
    rows = n * h * w
    x_flat = x.permute(0, 2, 3, 1).view(rows, c)
    sum_p, mean_p, m2_p, weight_p = bn_welford_row_partials(
        x_flat.view(SPLITS, rows // SPLITS, c)
    )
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
    act = bn_normalize_relu(x_flat, mean, rstd, weight, bias)
    # The graph's max-pool padding is the literal [0, 0] (dilation [1, 1]).
    pooled, offsets = max_pool_with_offsets(
        act.view(n, h, w, c), kernel_h, kernel_w, stride_h, stride_w
    )
    # avg_pool2d(pooled, [3, 3], [1, 1], [1, 1]): graph literals.
    averaged = avg_pool_3x3(pooled)
    return (
        mean.view(1, c, 1, 1),
        rstd.view(1, c, 1, 1),
        pooled.permute(0, 3, 1, 2),
        offsets.permute(0, 3, 1, 2),
        averaged.permute(0, 3, 1, 2),
        running_mean,
        running_var,
    )
