"""better-benchmark repro sum_sum_f4b82dbfbec5 (timm tf_efficientnet_b0 training).

SiLU backward feeding the BatchNorm training backward on channels-last bf16
activations, where the incoming gradient is one row and one column larger
than the activations (the backward of a "same"-padded strided convolution)
and is cropped first: ``g = constant_pad_nd(grad_out, [0, -1, 0, -1])``, the
gradient without its last row and column. The BatchNorm output is recomputed
from its saved statistics, ``y = (x - mean) * invstd * weight + bias``; the
SiLU backward is ``grad = g * sigmoid(y) * (y * (1 - sigmoid(y)) + 1)``; the
BatchNorm backward takes the per-channel sums ``sum(grad)`` and
``sum(grad * (x - mean))`` over (N, H, W) and returns ``sum(grad)``, the
weight gradient ``sum(grad * (x - mean)) * invstd`` and the input gradient
``(grad - (x - mean) * (sum_dot * c) * invstd**2 - sum_grad * c) * invstd
* weight`` in bf16; ``c`` is the graph literal 6.228077168367346e-07 (1 /
1605632) at every shape point, not 1 / (N*H*W). Inductor emits five kernels:

- ``triton_poi_fused_add_convert_element_type_mul_sub_unsqueeze_0``: writes
  ``y`` to an fp32 buffer shaped like the activations. Inductor's fp fusion
  contracts the affine into ``fma((x - mean) * invstd, weight, bias)``.
- ``triton_red_fused_add_constant_pad_nd_convert_element_type_mul_sigmoid_squeeze_sub_sum_unsqueeze_1``:
  split reduction; each block of ``rows_per_split`` rows of the
  ``[N*H*W, C]`` view writes its per-channel partial
  ``sum(grad * (x - mean))`` and ``sum(grad)`` to two fp32 ``[splits, C]``
  workspaces. A row's cropped gradient is loaded at the image, row and
  column that Inductor takes from the row index by division and remainder.
- ``triton_red_fused_add_constant_pad_nd_convert_element_type_mul_sigmoid_squeeze_sub_sum_unsqueeze_2``:
  sums the ``grad * (x - mean)`` partials per channel and stores the sum and
  the weight gradient (the sum times ``invstd``).
- ``triton_red_fused_add_constant_pad_nd_convert_element_type_mul_sigmoid_sub_sum_3``:
  sums the ``grad`` partials per channel.
- ``triton_poi_fused_add_constant_pad_nd_convert_element_type_mul_sigmoid_squeeze_sub_unsqueeze_4``:
  recomputes ``grad`` and ``x - mean`` and writes the input gradient.

Like Inductor (no ``emulate_precision_casts``), the graph's bf16 round trips
of ``y`` and of ``grad`` stay in fp32. Inductor's fp fusion contracts the
adds and subtractions of these kernels with products they read; the port
states each such fma with ``torch.addcmul`` (``torch.add`` with ``alpha``
for the literal). With them its two pointwise kernels store what Inductor's
store, bit for bit on both backends at this shape point's inputs.

The split is Inductor's at shape point afb3f0db: 1181 blocks of 1360 rows,
the last one partial (1605632 rows). Elsewhere the port keeps 1360-row
blocks, so the split kernel loops over a block's rows with an explicit
``hl.tile`` and masked loads, as Inductor's looped split reduction does. The
kernels read ``[N*H*W, C]`` views of the channels-last activations, which
both shape points have; for another layout the view fails before the first
launch. The cropped gradient has no such view (its image rows are one column
apart in memory), so its element is not at a tile's row: the split kernel and
the last kernel load it from its storage-order ``[N, H, W, C]`` view at the
image, image row and image column of the row, which they take from the row
index by division and remainder as Inductor's kernels take them from their
flat index (``1225824 * (i // 1204224) + 10848 * ((i // 10752) % 112) +
i % 10752`` in the last one). Like Inductor's blocks, the last kernel's tiles
run across the ends of the image rows.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point afb3f0db: blocks of 1360 rows (1181 of them).
ROWS_PER_SPLIT = 1360


@helion.kernel(static_shapes=True)
def bn_affine(
    bn_input: torch.Tensor,
    mean: torch.Tensor,
    invstd: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # bn_input: [N*H*W, C] view of the channels-last activations; the rest: [C].
    rows, channels = bn_input.shape
    out = torch.empty([rows, channels], dtype=torch.float32, device=bn_input.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        centered = bn_input[tile_r, tile_c].to(torch.float32) - mean[tile_c]
        # mul(mul, weight) + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(normalized, weight, bias).
        normalized = centered * invstd[tile_c]
        out[tile_r, tile_c] = torch.addcmul(bias[tile_c], normalized, weight[tile_c])
    return out


@helion.kernel(static_shapes=True)
def silu_bn_bwd_partial_sums(
    grad_out: torch.Tensor,
    bn_out: torch.Tensor,
    bn_input: torch.Tensor,
    mean: torch.Tensor,
    rows_per_split: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    # grad_out: [N, H, W, C], the storage-order view of the cropped
    # channels-last gradient; bn_input: [N*H*W, C] view of the channels-last
    # activations; bn_out: [N*H*W, C] fp32; mean: [C].
    height = grad_out.size(1)
    width = grad_out.size(2)
    rows, channels = bn_input.shape
    splits = (rows + rows_per_split - 1) // rows_per_split
    dot_partial = torch.empty(
        [splits, channels], dtype=torch.float32, device=grad_out.device
    )
    grad_partial = torch.empty(
        [splits, channels], dtype=torch.float32, device=grad_out.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        mean_c = mean[tile_c]
        dot = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        total = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows_per_split):
            row = tile_s.index[:, None] * rows_per_split + tile_r.index[None, :]
            valid = (row < rows) & (tile_r.index[None, :] < rows_per_split)
            mask = valid[:, :, None]
            # The row's image, image row and image column, as Inductor
            # takes them from the row index.
            g = hl.load(
                grad_out,
                [row // (height * width), (row // width) % height, row % width, tile_c],
                extra_mask=mask,
            ).to(torch.float32)
            y = hl.load(bn_out, [row, tile_c], extra_mask=mask)
            sig = torch.sigmoid(y)
            # y * (1 - sig) + 1 as Inductor's kernel computes it: fp fusion
            # contracts the product into the add, fma(y, 1 - sig, 1).
            grad = g * sig * torch.addcmul(torch.ones_like(y), y, 1.0 - sig)
            x = hl.load(bn_input, [row, tile_c], extra_mask=mask).to(torch.float32)
            centered = x - mean_c[None, None, :]
            dot = dot + torch.sum(torch.where(mask, grad * centered, 0.0), dim=1)
            total = total + torch.sum(torch.where(mask, grad, 0.0), dim=1)
        dot_partial[tile_s, tile_c] = dot
        grad_partial[tile_s, tile_c] = total
    return dot_partial, grad_partial


@helion.kernel(static_shapes=True)
def bn_bwd_dot_sum_weight_grad(
    dot_partial: torch.Tensor, invstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    splits, channels = dot_partial.shape
    dot_sum = torch.empty([channels], dtype=torch.float32, device=dot_partial.device)
    weight_grad = torch.empty(
        [channels], dtype=torch.float32, device=dot_partial.device
    )
    for tile_c in hl.tile(channels):
        total = torch.sum(dot_partial[:, tile_c], dim=0)
        dot_sum[tile_c] = total
        weight_grad[tile_c] = total * invstd[tile_c]
    return dot_sum, weight_grad


@helion.kernel(static_shapes=True)
def bn_bwd_grad_sum(grad_partial: torch.Tensor) -> torch.Tensor:
    splits, channels = grad_partial.shape
    grad_sum = torch.empty([channels], dtype=torch.float32, device=grad_partial.device)
    for tile_c in hl.tile(channels):
        grad_sum[tile_c] = torch.sum(grad_partial[:, tile_c], dim=0)
    return grad_sum


@helion.kernel(static_shapes=True)
def silu_bn_bwd_grad_input(
    grad_out: torch.Tensor,
    bn_out: torch.Tensor,
    bn_input: torch.Tensor,
    mean: torch.Tensor,
    dot_sum: torch.Tensor,
    invstd: torch.Tensor,
    grad_sum: torch.Tensor,
    weight: torch.Tensor,
    inv_count: hl.constexpr,
) -> torch.Tensor:
    # grad_out: [N, H, W, C], the storage-order view of the cropped
    # channels-last gradient; bn_input: [N*H*W, C] view of the channels-last
    # activations; bn_out: [N*H*W, C] fp32; the rest: [C].
    height = grad_out.size(1)
    width = grad_out.size(2)
    rows, channels = bn_input.shape
    out = torch.empty([rows, channels], dtype=bn_input.dtype, device=bn_input.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        y = bn_out[tile_r, tile_c]
        sig = torch.sigmoid(y)
        # The row's image, image row and image column, as Inductor takes
        # them from its flat index.
        row = tile_r.index[:, None]
        g = hl.load(
            grad_out,
            [
                row // (height * width),
                (row // width) % height,
                row % width,
                tile_c.index[None, :],
            ],
        ).to(torch.float32)
        x = bn_input[tile_r, tile_c].to(torch.float32)
        centered = x - mean[tile_c]
        scale = invstd[tile_c]
        projection = dot_sum[tile_c] * inv_count * (scale * scale)
        # g * sig * (y * (1 - sig) + 1) - centered * projection - grad_sum *
        # inv_count as Inductor's kernel computes it: fp fusion contracts the
        # add and each subtraction with a product it reads, fma(y, 1 - sig,
        # 1), then fma(g * sig, ., -(centered * projection)), which fuses the
        # SiLU gradient's own product and rounds the projection's, and
        # fma(-grad_sum, inv_count, .).
        factor = torch.addcmul(torch.ones_like(y), y, 1.0 - sig)
        result = torch.addcmul(-(centered * projection), g * sig, factor)
        result = torch.add(result, grad_sum[tile_c], alpha=-inv_count)
        result = result * (scale * weight[tile_c])
        out[tile_r, tile_c] = result.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_out, bn_input, mean, invstd, weight, bias = inputs[:6]
    n, c, h, w = bn_input.shape
    rows = n * h * w
    # The [N*H*W, C] view exists for channels-last activations only.
    x_rows = bn_input.permute(0, 2, 3, 1).view(rows, c)
    # constant_pad_nd(grad_out, [0, -1, 0, -1]): a view without the last row
    # and column, in storage order [N, H, W, C].
    cropped = grad_out[:, :, :-1, :-1].permute(0, 2, 3, 1)
    mean_c = mean.view(c)
    invstd_c = invstd.view(c)
    bn_out = bn_affine(x_rows, mean_c, invstd_c, weight, bias)
    dot_partial, grad_partial = silu_bn_bwd_partial_sums(
        cropped, bn_out, x_rows, mean_c, ROWS_PER_SPLIT
    )
    dot_sum, weight_grad = bn_bwd_dot_sum_weight_grad(dot_partial, invstd_c)
    grad_sum = bn_bwd_grad_sum(grad_partial)
    grad_input = silu_bn_bwd_grad_input(
        cropped,
        bn_out,
        x_rows,
        mean_c,
        dot_sum,
        invstd_c,
        grad_sum,
        weight,
        6.228077168367346e-07,
    )
    grad_input = grad_input.view(n, h, w, c).permute(0, 3, 1, 2)
    return grad_sum, weight_grad, grad_input
