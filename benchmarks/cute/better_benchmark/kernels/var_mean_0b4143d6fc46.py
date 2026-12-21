"""better-benchmark repro var_mean_0b4143d6fc46 (hf/infer/openai/whisper-tiny).

The Whisper encoder's first step: the conv stem's output, a bf16
``[1, T, C]`` permuted view of a ``[1, C, T]`` buffer (strides
``(C*T, 1, T)``), plus the ``[T, C]`` position embeddings, returned in bf16 in
the stream's layout, followed by the first layer's LayerNorm over C (eps 1e-5,
bf16 affine) stored in bf16 as a contiguous ``[T, C]`` buffer that the graph
returns three times. The hidden dim is the outer dim of the sum's memory, so
Inductor does not fuse the LayerNorm into one row reduction; it emits four
kernels:

- ``triton_poi_fused_add_view_0``: the add, in fp32, over the ``[C, T]``
  memory of the stream (the position embeddings read transposed), stored in
  bf16 in that layout.
- ``triton_red_fused_clone_convert_element_type_var_mean_1``: the first level
  of a split ``var_mean`` over C. The hidden dim is cut into ``SPLITS`` (3)
  blocks of 128 channels, and a looped Welford reduction over the stored bf16
  sum writes each block's per-token mean, m2 and weight to three fp32
  ``[SPLITS, T]`` workspaces. The port's kernel writes four: the block's sum,
  mean and m2 in fp64 and its count in fp32 (below).
- ``triton_per_fused_clone_convert_element_type_var_mean_2``: a persistent
  Welford combine of the three partials per token into the fp32 mean and m2
  (the sum of squared deviations, not yet divided by C), two ``[T]`` buffers.
- ``triton_poi_fused_add_clone_convert_element_type_mul_rsqrt_sub_var_mean_3``:
  pointwise over ``[T, C]``: reloads the stored bf16 sum (transposed), and
  stores ``(x - mean) * rsqrt(m2 / C + 1e-5) * weight + bias`` in bf16. The
  division by the count, the eps add and the rsqrt are this kernel's, in fp32,
  as in Inductor's. Inductor's fp fusion contracts two products of this
  kernel into their adds, and the port states both, so that both backends
  round as Inductor's kernel does (CuTe's compiler contracts them itself, the
  Triton backend rounds a product and an add twice). The affine's is
  ``fma((x - mean) * rstd, weight, bias)``, stated with ``torch.addcmul``
  (written out, 12 of the 576000 bf16 elements differ on the Triton backend).
  The variance's is ``fma(m2, 1 / C, 1e-5)``, stated with ``torch.add(...,
  alpha=)``: the division by the constant count multiplies by the count's
  rounded reciprocal, and that product is fused into the eps add (written as
  ``m2 / C + 1e-5``, the Triton backend's rstd is an ulp off Inductor's in
  about one row in seven over variances of 1e-3 to 100, and in none of the
  repro's rows, whose variances of 1.6 to 2.5 round alike either way).

The kernels work on the ``[C, T]`` memory of a batch of one, the captured
layout; ``forward()`` rejects anything else before its first launch.

The row statistics are not computed the way Inductor's kernels compute them.
Inductor's reduction kernels run Welford recurrences in fp32
(``welford_reduce`` per element in lanes, ``welford_combine`` trees over the
lanes and the partials). The port takes a block's moments in one pass and in
fp64: the sum of the channels' deviations from the block's first channel (the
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
an fp64 value. A token whose row holds an infinity or a NaN gets a NaN mean
and m2, which is what Inductor's recurrence returns (inf - inf): its block
stores a NaN sum and m2.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split of the hidden dim at this shape point: 3 blocks of 128
# channels (384 channels).
SPLITS = 3


@helion.kernel(static_shapes=True)
def residual_add(stream: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    # stream: [C, T] bf16, the memory of the [1, T, C] stream; positions:
    # [C, T] bf16, the transposed view of the [T, C] position embeddings.
    channels, tokens = stream.shape
    out = torch.empty([channels, tokens], dtype=stream.dtype, device=stream.device)
    for tile_c, tile_t in hl.tile([channels, tokens]):
        summed = stream[tile_c, tile_t].to(torch.float32) + positions[
            tile_c, tile_t
        ].to(torch.float32)
        out[tile_c, tile_t] = summed.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def ln_welford_partials(
    x_blocks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # x_blocks: [SPLITS, channels_per_split, T] bf16, a view of the stored sum.
    splits, cols, tokens = x_blocks.shape
    block_sums = torch.empty(
        [splits, tokens], dtype=torch.float64, device=x_blocks.device
    )
    block_means = torch.empty(
        [splits, tokens], dtype=torch.float64, device=x_blocks.device
    )
    m2 = torch.empty([splits, tokens], dtype=torch.float64, device=x_blocks.device)
    weight = torch.empty([splits, tokens], dtype=torch.float32, device=x_blocks.device)
    for tile_s, tile_t in hl.tile([splits, tokens]):
        # The block's moments about its first channel, in fp64: the deviations
        # of bf16 values and their squares are exact there, and so are their
        # sums while they fit 53 bits.
        pivot = x_blocks[tile_s, 0, tile_t].to(torch.float64)
        shifted = x_blocks[tile_s, :, tile_t].to(torch.float64) - pivot[:, None, :]
        shifted_sum = torch.sum(shifted, dim=1)
        shifted_sq = torch.sum(shifted * shifted, dim=1)
        offset = shifted_sum / cols
        block_sum = pivot * cols + shifted_sum
        # A block that holds an infinity has an infinite or NaN sum here and
        # a NaN m2 (inf - inf); its sum is stored as NaN, as Inductor's
        # recurrence returns the mean.
        spread = block_sum - block_sum
        block_sums[tile_s, tile_t] = torch.where(torch.isnan(spread), spread, block_sum)
        # The block's mean rides along: the combine takes the block means'
        # deviations from it, without a division per block.
        block_means[tile_s, tile_t] = pivot + offset
        m2[tile_s, tile_t] = shifted_sq - shifted_sum * offset
        weight[tile_s, tile_t] = hl.full([tile_s, tile_t], cols, torch.float32)
    return block_sums, block_means, m2, weight


@helion.kernel(static_shapes=True)
def ln_welford_combine(
    sum_p: torch.Tensor,
    mean_p: torch.Tensor,
    m2_p: torch.Tensor,
    weight_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # sum_p, mean_p, m2_p: [SPLITS, T] fp64 partials, weight_p their fp32
    # counts.
    splits, tokens = sum_p.shape
    mean_out = torch.empty([tokens], dtype=torch.float32, device=sum_p.device)
    m2_out = torch.empty([tokens], dtype=torch.float32, device=sum_p.device)
    for tile_t in hl.tile(tokens):
        # The n-way (Chan) combine in fp64. The mean is the sum of the block
        # sums (exact, like them) over the count; the second moment is taken
        # about the first block's mean, a pivot again, from the block means'
        # deviations. The mean and m2 round once, to fp32.
        weights = weight_p[:, tile_t].to(torch.float64)
        total = torch.sum(weights, dim=0)
        mean64 = torch.sum(sum_p[:, tile_t], dim=0) / total
        pivot = mean_p[0, tile_t]
        shifted = mean_p[:, tile_t] - pivot[None, :]
        shifted_sum = torch.sum(weights * shifted, dim=0)
        m2 = torch.sum(m2_p[:, tile_t] + weights * shifted * shifted, dim=0)
        mean_out[tile_t] = mean64.to(torch.float32)
        # The weights sum to C exactly; m2 - shifted_sum**2 / total, in one
        # division.
        m2_out[tile_t] = ((m2 * total - shifted_sum * shifted_sum) / total).to(
            torch.float32
        )
    return mean_out, m2_out


@helion.kernel(static_shapes=True)
def layernorm_affine(
    x: torch.Tensor,
    mean: torch.Tensor,
    m2: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # x: [T, C] bf16, the transposed view of the stored sum; mean, m2: [T]
    # fp32; weight, bias: [C] bf16.
    tokens, channels = x.shape
    out = torch.empty([tokens, channels], dtype=x.dtype, device=x.device)
    for tile_t, tile_c in hl.tile([tokens, channels]):
        # The variance is m2 over the count, and its eps add is rounded once,
        # as Inductor's kernel computes it: the division by its constant
        # count multiplies by the count's rounded reciprocal, and fp fusion
        # contracts that product into the add, fma(m2, 1 / C, 1e-5).
        var_eps = torch.add(
            hl.full([tile_t], 1e-5, torch.float32), m2[tile_t], alpha=1.0 / channels
        )
        rstd = torch.rsqrt(var_eps)
        normalized = (
            x[tile_t, tile_c].to(torch.float32) - mean[tile_t][:, None]
        ) * rstd[:, None]
        # mul(mul, weight) + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(normalized, weight, bias).
        y = torch.addcmul(
            bias[tile_c].to(torch.float32)[None, :],
            normalized,
            weight[tile_c].to(torch.float32)[None, :],
        )
        out[tile_t, tile_c] = y.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    positions, stream, weight, bias = inputs[:4]
    # _shape_param_1.._3 = [T, C], the three views of the LayerNorm output.
    flat_shape_1, flat_shape_2, flat_shape_3 = inputs[5:8]
    batch, tokens, channels = stream.shape
    stream_ct = stream.permute(0, 2, 1)
    if batch != 1 or not stream_ct.is_contiguous() or channels % SPLITS != 0:
        raise ValueError(
            "this port handles one [1, T, C] stream stored as [1, C, T] "
            f"with C a multiple of {SPLITS}"
        )
    add_ct = residual_add(stream_ct.view(channels, tokens), positions.permute(1, 0))
    sum_p, mean_p, m2_p, weight_p = ln_welford_partials(
        add_ct.view(SPLITS, channels // SPLITS, tokens)
    )
    mean, m2 = ln_welford_combine(sum_p, mean_p, m2_p, weight_p)
    norm_out = layernorm_affine(add_ct.permute(1, 0), mean, m2, weight, bias)
    return (
        add_ct.view(batch, channels, tokens).permute(0, 2, 1),
        norm_out.view(flat_shape_1),
        norm_out.view(flat_shape_2),
        norm_out.view(flat_shape_3),
    )
