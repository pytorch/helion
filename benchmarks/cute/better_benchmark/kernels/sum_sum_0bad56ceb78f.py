"""better-benchmark repro sum_sum_0bad56ceb78f (timm mobilenetv2_100 training).

ReLU6 backward feeding the BatchNorm training backward on channels-last bf16
activations (mobilenetv2_100 and torchbench mobilenet_v2 training). The
BatchNorm output is recomputed from its saved statistics and rounded to bf16,
``y = bf16((x - mean) * invstd * weight + bias)``; the ReLU6 backward is
``grad = where((y <= 0) | (y >= 6), fill, grad_out)`` (``fill`` a 0-d bf16
tensor); the BatchNorm backward takes the per-channel sums ``sum(grad)`` and
``sum(grad * (x - mean))`` over (N, H, W) and returns ``sum(grad)``, the
weight gradient ``sum(grad * (x - mean)) * invstd`` and the input gradient
``(grad - (x - mean) * (sum_dot * c) * invstd**2 - sum_grad * c) * invstd
* weight`` in bf16; ``c`` is the graph literal 6.228077168367346e-07 (1 /
1605632, from the captured 128x112x112 activation) at every shape point, not
1 / (N*H*W). Inductor emits five kernels:

- ``triton_poi_fused_add_convert_element_type_mul_sub_unsqueeze_0``: writes
  ``y`` to a bf16 buffer shaped like the activations; the later kernels
  compare the rounded values. Inductor's fp fusion contracts the affine
  into ``fma((x - mean) * invstd, weight, bias)``, which the port states
  with ``torch.addcmul``.
- ``triton_red_fused_bitwise_or_convert_element_type_ge_le_mul_squeeze_sub_sum_unsqueeze_where_1``:
  split reduction; each block of ``rows_per_split`` rows of the
  ``[N*H*W, C]`` view writes its per-channel partial
  ``sum(grad * (x - mean))`` and ``sum(grad)`` to two fp32 ``[splits, C]``
  workspaces.
- ``triton_red_fused_bitwise_or_convert_element_type_ge_le_mul_squeeze_sub_sum_unsqueeze_where_2``:
  sums the ``grad * (x - mean)`` partials per channel and stores the sum and
  the weight gradient (the sum times ``invstd``).
- ``triton_red_fused_bitwise_or_convert_element_type_ge_le_sum_where_3``:
  sums the ``grad`` partials per channel.
- ``triton_poi_fused_bitwise_or_convert_element_type_ge_le_mul_squeeze_sub_unsqueeze_where_4``:
  recomputes ``grad`` and ``x - mean`` and writes the input gradient. Its
  two subtractions are fmas of the products they subtract (fp fusion
  again), which the port states with ``torch.addcmul`` and ``torch.add``
  with ``alpha``.

The split is Inductor's at shape point d3515732: 591 blocks of 680 rows, the
last one partial (401408 rows). Elsewhere the port keeps 680-row blocks, so
the split kernel loops over a block's rows with an explicit ``hl.tile`` and
masked loads, as Inductor's looped split reduction does. The kernels read
``[N*H*W, C]`` views of channels-last activations, which every shape point
has; for another layout the view fails before the first launch.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point d3515732: blocks of 680 rows (591 of them).
ROWS_PER_SPLIT = 680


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
    out = torch.empty([rows, channels], dtype=bn_input.dtype, device=bn_input.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        centered = bn_input[tile_r, tile_c].to(torch.float32) - mean[tile_c]
        # mul(mul, weight) + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(normalized, weight, bias).
        # The rounded product differs where it cancels against the bias,
        # next to the zero that the ReLU6 mask compares y with.
        normalized = centered * invstd[tile_c]
        y = torch.addcmul(bias[tile_c], normalized, weight[tile_c])
        out[tile_r, tile_c] = y.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def relu6_bn_bwd_partial_sums(
    bn_out: torch.Tensor,
    fill: torch.Tensor,
    grad_out: torch.Tensor,
    bn_input: torch.Tensor,
    mean: torch.Tensor,
    rows_per_split: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    # bn_out: [N*H*W, C] bf16; grad_out, bn_input: [N*H*W, C] views of the
    # channels-last activations; fill: 0-d; mean: [C].
    rows, channels = bn_out.shape
    splits = (rows + rows_per_split - 1) // rows_per_split
    dot_partial = torch.empty(
        [splits, channels], dtype=torch.float32, device=bn_out.device
    )
    grad_partial = torch.empty(
        [splits, channels], dtype=torch.float32, device=bn_out.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        fill_value = fill[()].to(torch.float32)
        mean_c = mean[tile_c]
        dot = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        total = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows_per_split):
            row = tile_s.index[:, None] * rows_per_split + tile_r.index[None, :]
            valid = (row < rows) & (tile_r.index[None, :] < rows_per_split)
            mask = valid[:, :, None]
            y = hl.load(bn_out, [row, tile_c], extra_mask=mask).to(torch.float32)
            g = hl.load(grad_out, [row, tile_c], extra_mask=mask).to(torch.float32)
            grad = torch.where((y <= 0.0) | (y >= 6.0), fill_value, g)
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
def relu6_bn_bwd_grad_input(
    bn_out: torch.Tensor,
    fill: torch.Tensor,
    grad_out: torch.Tensor,
    bn_input: torch.Tensor,
    mean: torch.Tensor,
    dot_sum: torch.Tensor,
    invstd: torch.Tensor,
    grad_sum: torch.Tensor,
    weight: torch.Tensor,
    inv_count: hl.constexpr,
) -> torch.Tensor:
    # bn_out: [N*H*W, C] bf16; grad_out, bn_input: [N*H*W, C] views of the
    # channels-last activations; fill: 0-d; the rest: [C].
    rows, channels = bn_out.shape
    out = torch.empty([rows, channels], dtype=grad_out.dtype, device=grad_out.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        y = bn_out[tile_r, tile_c].to(torch.float32)
        grad = torch.where(
            (y <= 0.0) | (y >= 6.0),
            fill[()].to(torch.float32),
            grad_out[tile_r, tile_c].to(torch.float32),
        )
        centered = bn_input[tile_r, tile_c].to(torch.float32) - mean[tile_c]
        scale = invstd[tile_c]
        projection = dot_sum[tile_c] * inv_count * (scale * scale)
        # grad - centered * projection - grad_sum * inv_count as Inductor's
        # kernel computes it: fp fusion contracts both products with their
        # subtractions, fma(-centered, projection, grad) and
        # fma(-grad_sum, inv_count, .).
        result = torch.addcmul(grad, centered, -projection)
        result = torch.add(result, grad_sum[tile_c], alpha=-inv_count)
        result = result * (scale * weight[tile_c])
        out[tile_r, tile_c] = result.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    bn_input, mean, invstd, weight, bias, fill, grad_out = inputs[:7]
    n, c, h, w = bn_input.shape
    rows = n * h * w

    def flat(t: torch.Tensor) -> torch.Tensor:
        return t.permute(0, 2, 3, 1).view(rows, c)

    mean_c = mean.view(c)
    invstd_c = invstd.view(c)
    # Both views before the first launch: an input of another layout fails
    # here.
    x_flat = flat(bn_input)
    grad_flat = flat(grad_out)
    bn_out = bn_affine(x_flat, mean_c, invstd_c, weight, bias)
    dot_partial, grad_partial = relu6_bn_bwd_partial_sums(
        bn_out, fill, grad_flat, x_flat, mean_c, ROWS_PER_SPLIT
    )
    dot_sum, weight_grad = bn_bwd_dot_sum_weight_grad(dot_partial, invstd_c)
    grad_sum = bn_bwd_grad_sum(grad_partial)
    grad_input = relu6_bn_bwd_grad_input(
        bn_out,
        fill,
        grad_flat,
        x_flat,
        mean_c,
        dot_sum,
        invstd_c,
        grad_sum,
        weight,
        6.228077168367346e-07,
    )
    grad_input = grad_input.view(n, h, w, c).permute(0, 3, 1, 2)
    return grad_sum, weight_grad, grad_input
