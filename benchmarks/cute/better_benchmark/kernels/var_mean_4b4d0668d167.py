"""better-benchmark repro var_mean_4b4d0668d167 (torchbench resnet18 and others, training).

The ResNet stem after its first convolution, in training: a BatchNorm
training forward (eps 1e-5, momentum 0.1) on a contiguous NCHW bf16
activation, followed by ReLU and a max pooling with padding (3x3 window,
stride 2, padding 1, dilation 1, floor mode) whose window offsets are
returned with the pooled values. At the ported shape point (5e4f83d3,
16x64x112x112) Inductor emits four kernels:

- ``triton_red_fused_convert_element_type_var_mean_0``: the first level of a
  split ``var_mean`` over (N, H, W). Each channel's ``N*H*W`` elements,
  flattened in (n, h, w) order, are cut into ``splits`` (13) blocks of
  ``rows_per_split`` (15439) consecutive elements, the last one partial, and
  a looped Welford reduction writes each block's per-channel mean, m2 and
  weight to three fp32 ``[splits, C]`` workspaces. A block is not a tensor
  dim of the NCHW input (it starts and ends inside an image), so the port
  loops over the flattened block index with Inductor's index math (``n = r //
  (H*W)``, ``hw = r % (H*W)``) and masked loads, adding each chunk's sums to
  the block's.
- ``triton_per_fused_add_convert_element_type_copy__mul_rsqrt_squeeze_var_mean_1``:
  a persistent combine of the partials per channel into the mean and
  ``rsqrt(m2 / (N*H*W) + 1e-5)``, updating the running mean and running
  variance inputs in place (the graph's Bessel factor is the literal
  1.0000049824865598, 200704 / 200703 from the captured 16x112x112
  activation, at every shape point).
- ``triton_poi_fused_add_convert_element_type_mul_relu_sub_unsqueeze_2``:
  ``relu((x - mean) * rstd * weight + bias)``, computed in fp32 (the graph's
  bf16 rounding before the ReLU is not materialized) and stored in a bf16
  buffer: the pooling reads each activation element from several windows, so
  Inductor materializes the activation. Inductor indexes the contiguous
  activation as one flat dimension and recovers the channel with a division
  and a remainder; the port tiles the same storage as ``[N, C, H * W]``.
  Inductor's fp fusion contracts the affine's last product into its add,
  ``fma((x - mean) * rstd, weight, bias)``, which the port states with
  ``torch.addcmul``: every element of the activation that Inductor stores
  equals the ReLU of that fma, recomputed from its mean and rstd outputs, and
  so does the port's kernel on both backends. Written as a product and an
  add, the Triton backend rounds twice (124 of the 12845056 bf16 elements
  differ), while CuTe's compiler contracts the product itself.
- ``triton_poi_fused__low_memory_max_pool_with_offsets_add_convert_element_type_mul_relu_sub_unsqueeze_3``:
  each output element loads its ``kernel_h * kernel_w`` window of the bf16
  activation (nine loads), every load masked to the image with ``-inf`` in
  the padding, and folds the fp32 values twice in row-major window order:
  with a NaN-propagating maximum for the pooled value, stored in bf16, and
  with a compare-and-select chain for the offset ``i * kernel_w + j`` of the
  window's maximum (the first of equal values, a NaN counting as the
  largest), carried in int64 and stored in int8. Inductor indexes the
  contiguous outputs as one flat dimension and recovers ``(n * C + c, oh,
  ow)`` from it; the port tiles those three dimensions of the same storage
  (``[N*C, H, W]`` and ``[N*C, OH, OW]`` views) and gathers the window with
  the same affine index math, ``(oh * stride_h - pad_h + i, ow * stride_w -
  pad_w + j)``.

All five shape points are contiguous NCHW; ``forward()`` rejects other
layouts before its first launch, which would update the running statistics.

The batch statistics are not computed the way Inductor's kernels compute
them (PORTING.md, Counts and statistics). Inductor's reduction kernels run
Welford recurrences in fp32 (``welford_combine`` per element in lanes, and
trees over the lanes and the partials). The port takes a block's moments in
one pass and in fp64: the sum of the elements' deviations from the block's
first element (the pivot) and the sum of their squares. For bf16 values these
deviations and their squares are exact in fp64 (while the block's values stay
within a factor 2**17 of the pivot), and so are their sums while they fit 53
bits; past that, and for other dtypes, they round at 2**-53. The chunks that
the loop cuts a block into add their sums to the block's, without a fold. The
block's sum (the pivot times its count plus the summed deviations), its mean
(the pivot plus the mean deviation) and its m2 (``sum_sq - sum * sum /
count``, whose cancellation is harmless about a pivot that is one of the
block's values) go on in fp64 workspaces: four workspaces where Inductor
passes three, three of them in fp64. The combine adds the block sums and
divides once for the mean, takes the second moment about the first block's
mean from the block means' deviations (the stored means: no division per
block), and computes the variance and ``rstd = rsqrt(var + eps)`` in fp64 as
well, so each statistic it returns is rounded once, to fp32, from an fp64
value. The running statistics' momentum updates are fp64 too (the variance's
from the fp64 variance, the mean's from the stored mean, the tensor the
graph's update reads), with the graph's scalars as the fp32 constants they
are in the graph, and rounded once. A channel that holds an infinity or a NaN
gets NaN for the mean, rstd and both running statistics, which is what
Inductor's recurrence returns (inf - inf): its block stores a NaN sum and m2.
Finite values give a finite mean and rstd.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split of each channel's (N, H, W) reduction for this shape: 13
# blocks of 15439 elements (200704 elements; the last block has 15436).
SPLITS = 13
# The graph's scalars as the fp32 constants they are in its fp32 ops, in eager
# on CUDA and in Inductor's kernels alike: eps, the momentum weights of the
# batch and of the running statistics, and the unbiased-variance factor (the
# graph's literal, 200704 / 200703, at every shape point). The last statistics
# kernel computes with them in fp64, where the literals would be other numbers
# (fp64's 0.9 is 0.4 fp32 ulps above fp32's).
EPS, MOMENTUM, KEEP, UNBIAS = torch.tensor(
    [1e-05, 0.1, 0.9, 1.0000049824865598], dtype=torch.float32
).tolist()


@helion.kernel(static_shapes=True)
def bn_welford_partials(
    x_rows: torch.Tensor, splits: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # x_rows: [N, H*W, C] bf16, a permuted view of the NCHW input.
    batch, hw, channels = x_rows.shape
    total = batch * hw
    rows_per_split = (total + splits - 1) // splits
    sum_p = torch.empty([splits, channels], dtype=torch.float64, device=x_rows.device)
    mean_p = torch.empty([splits, channels], dtype=torch.float64, device=x_rows.device)
    m2_p = torch.empty([splits, channels], dtype=torch.float64, device=x_rows.device)
    weight_p = torch.empty(
        [splits, channels], dtype=torch.float32, device=x_rows.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        # The block's moments about its first element, in fp64: the
        # deviations of bf16 values and their squares are exact there, and so
        # are their sums while they fit 53 bits, whatever chunks the block is
        # cut into.
        # first, r: indices into the channel's flattened (n, h, w) elements.
        # The pivot is loaded as a [tile_s, 1, tile_c] chunk of one element,
        # like the loop's chunks, and summed over it (rank-one index tensors
        # for the view's two row indices give a load of another rank).
        first = tile_s.index[:, None] * rows_per_split
        pivot = torch.sum(
            hl.load(
                x_rows,
                [first // hw, first % hw, tile_c],
                extra_mask=(first < total)[:, :, None],
            ).to(torch.float64),
            dim=1,
        )
        shifted_sum = hl.zeros([tile_s, tile_c], dtype=torch.float64)
        shifted_sq = hl.zeros([tile_s, tile_c], dtype=torch.float64)
        for tile_r in hl.tile(rows_per_split):
            r = tile_s.index[:, None] * rows_per_split + tile_r.index[None, :]
            valid = (r < total) & (tile_r.index[None, :] < rows_per_split)
            values = hl.load(
                x_rows, [r // hw, r % hw, tile_c], extra_mask=valid[:, :, None]
            ).to(torch.float64)
            # A masked load reads zeros: the deviations are selected, so
            # that a masked lane adds nothing to either sum.
            shifted = torch.where(valid[:, :, None], values - pivot[:, None, :], 0.0)
            shifted_sum = shifted_sum + torch.sum(shifted, dim=1)
            shifted_sq = shifted_sq + torch.sum(shifted * shifted, dim=1)
        # The block's elements: rows_per_split, fewer in a partial last block
        # and none in a block past the end (which a channel of a few elements
        # can leave): such a block's statistics are zeros of zero weight.
        count = torch.clamp(total - first, min=0, max=rows_per_split).to(torch.float64)
        offset = torch.where(count > 0.0, shifted_sum / count, 0.0)
        block_sum = pivot * count + shifted_sum
        # A block that holds an infinity has an infinite or NaN sum here and
        # a NaN m2 (inf - inf); its sum is stored as NaN, as Inductor's
        # recurrence returns the mean.
        spread = block_sum - block_sum
        sum_p[tile_s, tile_c] = torch.where(torch.isnan(spread), spread, block_sum)
        # The block's mean rides along: the combine takes the block means'
        # deviations from it, without a division per block.
        mean_p[tile_s, tile_c] = pivot + offset
        m2_p[tile_s, tile_c] = shifted_sq - shifted_sum * offset
        weight_p[tile_s, tile_c] = hl.zeros(
            [tile_s, tile_c], dtype=torch.float32
        ) + count.to(torch.float32)
    return sum_p, mean_p, m2_p, weight_p


@helion.kernel(static_shapes=True)
def bn_welford_combine_update(
    sum_p: torch.Tensor,
    mean_p: torch.Tensor,
    m2_p: torch.Tensor,
    weight_p: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    eps: hl.constexpr,
    momentum: hl.constexpr,
    keep: hl.constexpr,
    unbias: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    # sum_p, mean_p, m2_p: [splits, C] fp64 partials, weight_p their fp32
    # counts (zero for a block past the end); running_*: [C] fp32, updated in
    # place.
    splits, channels = sum_p.shape
    mean_out = torch.empty([channels], dtype=torch.float32, device=sum_p.device)
    rstd_out = torch.empty([channels], dtype=torch.float32, device=sum_p.device)
    for tile_c in hl.tile(channels):
        # The n-way (Chan) combine in fp64. The mean is the sum of the block
        # sums (exact, like them) over the count; the second moment is taken
        # about the first block's mean, a pivot again, from the block means'
        # deviations. The mean, the variance and rstd round once, to fp32.
        weights = weight_p[:, tile_c].to(torch.float64)
        total = torch.sum(weights, dim=0)
        mean64 = torch.sum(sum_p[:, tile_c], dim=0) / total
        pivot = mean_p[0, tile_c]
        shifted = mean_p[:, tile_c] - pivot[None, :]
        shifted_sum = torch.sum(weights * shifted, dim=0)
        m2 = torch.sum(m2_p[:, tile_c] + weights * shifted * shifted, dim=0)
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
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # x: [N, C, H*W] bf16, a view of the contiguous input; the rest [C] fp32.
    batch, channels, plane = x.shape
    out = torch.empty([batch, channels, plane], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([batch, channels, plane]):
        centered = (
            x[tile_n, tile_c, tile_s].to(torch.float32) - mean[tile_c][None, :, None]
        )
        y = centered * rstd[tile_c][None, :, None]
        # mul(mul, weight) + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(y, weight, bias).
        y = torch.addcmul(bias[tile_c][None, :, None], y, weight[tile_c][None, :, None])
        out[tile_n, tile_c, tile_s] = torch.relu(y).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def max_pool_padded_with_offsets(
    x: torch.Tensor,
    kernel_h: hl.constexpr,
    kernel_w: hl.constexpr,
    stride_h: hl.constexpr,
    stride_w: hl.constexpr,
    pad_h: hl.constexpr,
    pad_w: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    # x: [N*C, H, W], a view of the contiguous activation.
    planes, height, width = x.shape
    out_h = (height + 2 * pad_h - kernel_h) // stride_h + 1
    out_w = (width + 2 * pad_w - kernel_w) // stride_w + 1
    out = torch.empty([planes, out_h, out_w], dtype=x.dtype, device=x.device)
    offsets = torch.empty([planes, out_h, out_w], dtype=torch.int8, device=x.device)
    for tile_p, tile_h, tile_w in hl.tile([planes, out_h, out_w]):
        # The window's first row and column; negative in the padding.
        top = tile_h.index * stride_h - pad_h
        left = tile_w.index * stride_w - pad_w
        inside = ((top >= 0) & (top < height))[None, :, None] & (
            (left >= 0) & (left < width)
        )[None, None, :]
        value = hl.load(x, [tile_p, top[:, None], left[None, :]], extra_mask=inside).to(
            torch.float32
        )
        first = torch.where(inside, value, float("-inf"))
        # Two folds over the window in row-major order, as in Inductor's
        # kernel: the pooled value, and the largest value so far with its
        # offset in the window.
        pooled = first
        best = first
        best_offset = hl.zeros([tile_p, tile_h, tile_w], dtype=torch.int64)
        for offset in hl.static_range(1, kernel_h * kernel_w):
            row = top + offset // kernel_w
            col = left + offset % kernel_w
            inside = ((row >= 0) & (row < height))[None, :, None] & (
                (col >= 0) & (col < width)
            )[None, None, :]
            value = hl.load(
                x, [tile_p, row[:, None], col[None, :]], extra_mask=inside
            ).to(torch.float32)
            value = torch.where(inside, value, float("-inf"))
            pooled = torch.maximum(pooled, value)
            # Inductor's combine keeps the earlier element when it is larger,
            # when it is a NaN and the later one is not, or when the two are
            # equal or both NaN and its offset is the smaller one, which it
            # always is here: the earlier one stays unless the later one is
            # larger or the window's first NaN.
            keep = (best >= value) | torch.isnan(best)
            best = torch.where(keep, best, value)
            best_offset = torch.where(keep, best_offset, offset)
        out[tile_p, tile_h, tile_w] = pooled.to(out.dtype)
        offsets[tile_p, tile_h, tile_w] = best_offset.to(torch.int8)
    return out, offsets


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    x, running_mean, running_var, weight, bias = inputs[:5]
    kernel_h, kernel_w = inputs[5]  # _shape_param_0 = kernel_size
    stride_h, stride_w = inputs[6]  # _shape_param_1 = stride
    if not x.is_contiguous():
        # The kernels read views of the contiguous NCHW storage; checked
        # before the combine kernel updates the running statistics in place.
        raise ValueError("this port handles contiguous NCHW activations")
    n, c, h, w = x.shape
    x_planes = x.view(n, c, h * w)
    sum_p, mean_p, m2_p, weight_p = bn_welford_partials(
        x_planes.permute(0, 2, 1), SPLITS
    )
    mean, rstd = bn_welford_combine_update(
        sum_p,
        mean_p,
        m2_p,
        weight_p,
        running_mean,
        running_var,
        EPS,
        MOMENTUM,
        KEEP,
        UNBIAS,
    )
    act = bn_normalize_relu(x_planes, mean, rstd, weight, bias)
    # The graph's max-pool padding is the literal [1, 1] (dilation [1, 1],
    # floor mode).
    pooled, offsets = max_pool_padded_with_offsets(
        act.view(n * c, h, w), kernel_h, kernel_w, stride_h, stride_w, 1, 1
    )
    out_h, out_w = pooled.size(1), pooled.size(2)
    return (
        mean.view(1, c, 1, 1),
        rstd.view(1, c, 1, 1),
        pooled.view(n, c, out_h, out_w),
        offsets.view(n, c, out_h, out_w),
        running_mean,
        running_var,
    )
