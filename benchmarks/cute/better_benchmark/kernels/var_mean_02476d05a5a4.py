"""better-benchmark repro var_mean_02476d05a5a4 (torchbench pytorch_CycleGAN_and_pix2pix).

A CycleGAN generator step: an InstanceNorm (no affine, eps 1e-5) of a
contiguous bf16 ``[1, C, H, W]`` activation, ReLU, and the next convolution's
``ReflectionPad2d(3)``, stored in bf16 as ``[1, C, H + 6, W + 6]``. The
instance statistics are a population ``var_mean`` over (N, H, W) of a batch of
one. Inductor emits three kernels:

- ``triton_red_fused_convert_element_type_var_mean_0``: the first level of a
  split ``var_mean``. Each channel's ``H*W`` elements are cut into ``SPLITS``
  (8) blocks of 8192 consecutive elements, and a looped Welford reduction
  writes each block's mean, m2 and weight to three fp32 ``[C, SPLITS]``
  workspaces. The port's kernel writes four: the block's sum, mean and m2 in
  fp64 and its count in fp32 (below).
- ``triton_per_fused_convert_element_type_var_mean_1``: a persistent Welford
  combine of the eight partials per channel into the fp32 mean and m2 (the sum
  of squared deviations, not yet divided by ``H*W``), two ``[C]`` buffers.
- ``triton_poi_fused__unsafe_index_abs_add_convert_element_type_iota_mul_relu_rsqrt_sub_var_mean_2``:
  pointwise over the padded output: each element gathers the activation at its
  reflected row and column (the graph's ``255 - |255 - |iota - 3||`` on both
  spatial dims) and stores ``relu((x - mean) * rsqrt(m2 / (H*W) + 1e-5))`` in
  bf16. The division by the count, the eps add and the rsqrt are this
  kernel's, in fp32, as in Inductor's. Like Inductor (no
  ``emulate_precision_casts``), the graph's bf16 rounding before the ReLU
  stays in fp32, which the ReLU commutes with.

The port tiles the last kernel's own dims, ``[C, H + 6, W + 6]`` (Inductor
indexes them as one flat dimension and recovers the channel, row and column
with divisions and remainders). A block of the split is a row of the
``[C * SPLITS, H*W / SPLITS]`` view of the contiguous activation, which
``forward()`` requires before its first launch, with a batch of one (an
InstanceNorm folds its batch into the channels).

The instance statistics are not computed the way Inductor's kernels compute
them. Inductor's reduction kernels run Welford recurrences in fp32
(``welford_reduce`` per element in lanes, ``welford_combine`` trees over the
lanes and the partials). The port takes a block's moments in one pass and in
fp64: the sum of the elements' deviations from the block's first element (the
pivot) and the sum of their squares. For bf16 values these deviations and
their squares are exact in fp64 (while the block's values stay within a factor
2**17 of the pivot), and so are their sums while they fit 53 bits; past that
they round at 2**-53. The block's sum (the pivot times its count plus the
summed deviations), its mean (the pivot plus the mean deviation) and its m2
(``sum_sq - sum * sum / count``, whose cancellation is harmless about a pivot
that is one of the block's values) go on in fp64 workspaces: partials rounded
to fp32 add their own roundings to the result. The combine adds the block sums
and divides once for the mean, and takes the second moment about the first
block's mean from the block means' deviations (the stored means: no division
per block), so the mean and m2 it stores are each rounded once, to fp32, from
an fp64 value. A channel that holds an infinity or a NaN gets a NaN mean and
m2, which is what Inductor's recurrence returns (inf - inf): its block stores
a NaN sum and m2.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split of each channel's H*W reduction at this shape point: 8
# blocks of 8192 elements (256 x 256).
SPLITS = 8


@helion.kernel(static_shapes=True)
def in_welford_partials(
    x_blocks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # x_blocks: [C * SPLITS, H*W / SPLITS] bf16, a view of the activation.
    blocks, elems = x_blocks.shape
    block_sums = torch.empty([blocks], dtype=torch.float64, device=x_blocks.device)
    block_means = torch.empty([blocks], dtype=torch.float64, device=x_blocks.device)
    m2 = torch.empty([blocks], dtype=torch.float64, device=x_blocks.device)
    weight = torch.empty([blocks], dtype=torch.float32, device=x_blocks.device)
    for tile_b in hl.tile(blocks):
        # The block's moments about its first element, in fp64: the deviations
        # of bf16 values and their squares are exact there, and so are their
        # sums while they fit 53 bits.
        pivot = x_blocks[tile_b, 0].to(torch.float64)
        shifted = x_blocks[tile_b, :].to(torch.float64) - pivot[:, None]
        shifted_sum = torch.sum(shifted, dim=1)
        shifted_sq = torch.sum(shifted * shifted, dim=1)
        offset = shifted_sum / elems
        block_sum = pivot * elems + shifted_sum
        # A block that holds an infinity has an infinite or NaN sum here and
        # a NaN m2 (inf - inf); its sum is stored as NaN, as Inductor's
        # recurrence returns the mean.
        spread = block_sum - block_sum
        block_sums[tile_b] = torch.where(torch.isnan(spread), spread, block_sum)
        # The block's mean rides along: the combine takes the block means'
        # deviations from it, without a division per block.
        block_means[tile_b] = pivot + offset
        m2[tile_b] = shifted_sq - shifted_sum * offset
        weight[tile_b] = hl.full([tile_b], elems, torch.float32)
    return block_sums, block_means, m2, weight


@helion.kernel(static_shapes=True)
def in_welford_combine(
    sum_p: torch.Tensor,
    mean_p: torch.Tensor,
    m2_p: torch.Tensor,
    weight_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # sum_p, mean_p, m2_p: [C, SPLITS] fp64 partials, weight_p their fp32
    # counts.
    channels, splits = sum_p.shape
    mean_out = torch.empty([channels], dtype=torch.float32, device=sum_p.device)
    m2_out = torch.empty([channels], dtype=torch.float32, device=sum_p.device)
    for tile_c in hl.tile(channels):
        # The n-way (Chan) combine in fp64. The mean is the sum of the block
        # sums (exact, like them) over the count; the second moment is taken
        # about the first block's mean, a pivot again, from the block means'
        # deviations. The mean and m2 round once, to fp32.
        weights = weight_p[tile_c, :].to(torch.float64)
        total = torch.sum(weights, dim=1)
        mean64 = torch.sum(sum_p[tile_c, :], dim=1) / total
        pivot = mean_p[tile_c, 0]
        shifted = mean_p[tile_c, :] - pivot[:, None]
        shifted_sum = torch.sum(weights * shifted, dim=1)
        m2 = torch.sum(m2_p[tile_c, :] + weights * shifted * shifted, dim=1)
        mean_out[tile_c] = mean64.to(torch.float32)
        # The weights sum to H*W exactly; m2 - shifted_sum**2 / total, in one
        # division.
        m2_out[tile_c] = ((m2 * total - shifted_sum * shifted_sum) / total).to(
            torch.float32
        )
    return mean_out, m2_out


@helion.kernel(static_shapes=True)
def instance_norm_relu_reflection_pad(
    x: torch.Tensor,
    mean: torch.Tensor,
    m2: torch.Tensor,
    pad: hl.constexpr,
) -> torch.Tensor:
    # x: [C, H, W] bf16; mean, m2: [C] fp32. The output is
    # [C, H + 2 * pad, W + 2 * pad] bf16.
    channels, height, width = x.shape
    out_h = height + 2 * pad
    out_w = width + 2 * pad
    out = torch.empty([channels, out_h, out_w], dtype=x.dtype, device=x.device)
    for tile_c, tile_h, tile_w in hl.tile([channels, out_h, out_w]):
        # The reflected source row and column of an output position, the
        # graph's (H - 1) - |(H - 1) - |iota - pad||.
        src_h = (height - 1) - torch.abs((height - 1) - torch.abs(tile_h.index - pad))
        src_w = (width - 1) - torch.abs((width - 1) - torch.abs(tile_w.index - pad))
        # _unsafe_index(x, [None, None, rows[:, None], cols]): one gather.
        value = x[tile_c, src_h[:, None], src_w[None, :]].to(torch.float32)
        # The variance is m2 over the count, as Inductor's kernel divides.
        rstd = torch.rsqrt(m2[tile_c] / (height * width) + 1e-5)
        y = (value - mean[tile_c][:, None, None]) * rstd[:, None, None]
        out[tile_c, tile_h, tile_w] = torch.relu(y).to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    (x,) = inputs[:1]
    n, c, h, w = x.shape
    if n != 1 or not x.is_contiguous() or (h * w) % SPLITS != 0:
        raise ValueError(
            "this port handles one contiguous [1, C, H, W] activation with "
            f"H*W a multiple of {SPLITS}"
        )
    sum_p, mean_p, m2_p, weight_p = in_welford_partials(
        x.view(c * SPLITS, (h * w) // SPLITS)
    )
    mean, m2 = in_welford_combine(
        sum_p.view(c, SPLITS),
        mean_p.view(c, SPLITS),
        m2_p.view(c, SPLITS),
        weight_p.view(c, SPLITS),
    )
    # iota(262, start=-3): ReflectionPad2d(3).
    out = instance_norm_relu_reflection_pad(x.view(c, h, w), mean, m2, 3)
    return (out.view(n, c, h + 6, w + 6),)
