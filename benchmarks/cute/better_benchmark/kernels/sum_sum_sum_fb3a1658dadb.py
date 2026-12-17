"""better-benchmark repro sum_sum_sum_fb3a1658dadb (timm RepVGG, torchbench ResNets and LearningToPaint; training).

ReLU backward of a sum of two branches, feeding the training backward of the
two BatchNorms whose outputs were added, on channels-last bf16 activations.
With the two bf16 upstream gradients ``g_a`` and ``g_b`` of the ReLU output,
``grad = where(relu_out <= 0, fill, g_a + g_b)`` (``fill`` a 0-d bf16
tensor), and for each BatchNorm (its bf16 input ``x``, saved fp32 ``mean``,
``invstd`` and ``weight``) the per-channel sums ``sum(grad)`` and
``sum(grad * (x - mean))`` over (N, H, W), the weight gradient
``sum(grad * (x - mean)) * invstd`` and the input gradient
``(grad - (x - mean) * (sum_dot * c) * invstd**2 - sum_grad * c) * invstd
* weight`` in bf16; ``c`` is the graph literal 6.228077168367346e-07
(1 / 1605632, the captured N*H*W) at every shape point. The graph returns
``sum(grad)`` once per BatchNorm. Inductor emits four kernels in six
launches:

- ``triton_red_fused_add_convert_element_type_le_mul_sub_sum_where_0``: split
  reduction; each block of ``rows_per_split`` rows of the ``[N*H*W, C]``
  view writes its per-channel partials to four fp32 ``[splits, C]``
  workspaces: ``sum(grad * (x - mean))`` of the first BatchNorm,
  ``sum(grad)``, ``sum(grad * (x - mean))`` of the second BatchNorm and
  ``sum(grad)`` again (one accumulator stored to two buffers, one per
  ``sum(grad)`` of the graph).
- ``triton_red_fused_add_convert_element_type_le_mul_sub_sum_where_1``
  (launched for the first BatchNorm, and after the two launches of the next
  kernel for the second): sums the ``grad * (x - mean)`` partials per channel
  and stores the sum and the weight gradient (the sum times ``invstd``).
- ``triton_red_fused_add_convert_element_type_le_sum_where_2`` (two
  launches): sums one workspace of ``grad`` partials per channel.
- ``triton_poi_fused_add_convert_element_type_le_mul_sub_unsqueeze_where_3``:
  recomputes ``grad`` and both ``x - mean`` and writes the two input
  gradients, each from its own BatchNorm's sums.

Like Inductor (no ``emulate_precision_casts``), ``g_a + g_b`` is an fp32 sum
of the two bf16 loads that is not rounded to bf16, as the graph's bf16 add
would.

The split is Inductor's at shape point 7a67de76: 1181 blocks of 1360 rows,
the last one partial (832 rows). Elsewhere the port keeps 1360-row blocks,
so the split kernel loops over a block's rows with an explicit ``hl.tile``
and masked loads, as Inductor's looped split reduction does. The kernels read
``[N*H*W, C]`` views of channels-last activations, which 14 of the 20 shape
points have; at the 4 NCHW points and the 2 points whose first gradient
alone is NCHW the view fails before the first launch.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point 7a67de76: blocks of 1360 rows (1181 of them).
ROWS_PER_SPLIT = 1360


@helion.kernel(static_shapes=True)
def relu_two_bn_bwd_partial_sums(
    relu_out: torch.Tensor,
    fill: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    bn_input_1: torch.Tensor,
    mean_1: torch.Tensor,
    bn_input_2: torch.Tensor,
    mean_2: torch.Tensor,
    rows_per_split: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # relu_out, grad_a, grad_b, bn_input_1, bn_input_2: [N*H*W, C] views of
    # the channels-last activations; fill: 0-d; mean_1, mean_2: [C].
    rows, channels = relu_out.shape
    splits = (rows + rows_per_split - 1) // rows_per_split
    dot_partial_1 = torch.empty(
        [splits, channels], dtype=torch.float32, device=relu_out.device
    )
    grad_partial_1 = torch.empty(
        [splits, channels], dtype=torch.float32, device=relu_out.device
    )
    dot_partial_2 = torch.empty(
        [splits, channels], dtype=torch.float32, device=relu_out.device
    )
    grad_partial_2 = torch.empty(
        [splits, channels], dtype=torch.float32, device=relu_out.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        fill_value = fill[()].to(torch.float32)
        mean_1_c = mean_1[tile_c]
        mean_2_c = mean_2[tile_c]
        dot_1 = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        total = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        dot_2 = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows_per_split):
            row = tile_s.index[:, None] * rows_per_split + tile_r.index[None, :]
            valid = (row < rows) & (tile_r.index[None, :] < rows_per_split)
            mask = valid[:, :, None]
            relu = hl.load(relu_out, [row, tile_c], extra_mask=mask)
            grad = torch.where(
                relu.to(torch.float32) <= 0.0,
                fill_value,
                hl.load(grad_a, [row, tile_c], extra_mask=mask).to(torch.float32)
                + hl.load(grad_b, [row, tile_c], extra_mask=mask).to(torch.float32),
            )
            grad = torch.where(mask, grad, 0.0)
            x_1 = hl.load(bn_input_1, [row, tile_c], extra_mask=mask).to(torch.float32)
            centered_1 = x_1 - mean_1_c[None, None, :]
            x_2 = hl.load(bn_input_2, [row, tile_c], extra_mask=mask).to(torch.float32)
            centered_2 = x_2 - mean_2_c[None, None, :]
            # A row past the end of a block holds x = 0, so its centered
            # values are -mean: the products are masked as well (0 * inf).
            dot_1 = dot_1 + torch.sum(torch.where(mask, grad * centered_1, 0.0), dim=1)
            total = total + torch.sum(grad, dim=1)
            dot_2 = dot_2 + torch.sum(torch.where(mask, grad * centered_2, 0.0), dim=1)
        dot_partial_1[tile_s, tile_c] = dot_1
        grad_partial_1[tile_s, tile_c] = total
        dot_partial_2[tile_s, tile_c] = dot_2
        grad_partial_2[tile_s, tile_c] = total
    return dot_partial_1, grad_partial_1, dot_partial_2, grad_partial_2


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
def relu_two_bn_bwd_grad_inputs(
    relu_out: torch.Tensor,
    fill: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    bn_input_1: torch.Tensor,
    mean_1: torch.Tensor,
    dot_sum_1: torch.Tensor,
    invstd_1: torch.Tensor,
    grad_sum_1: torch.Tensor,
    bn_input_2: torch.Tensor,
    mean_2: torch.Tensor,
    dot_sum_2: torch.Tensor,
    invstd_2: torch.Tensor,
    grad_sum_2: torch.Tensor,
    weight_1: torch.Tensor,
    weight_2: torch.Tensor,
    inv_count: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    # relu_out, grad_a, grad_b, bn_input_1, bn_input_2: [N*H*W, C] views of
    # the channels-last activations; fill: 0-d; the rest: [C].
    rows, channels = relu_out.shape
    out_1 = torch.empty([rows, channels], dtype=grad_a.dtype, device=grad_a.device)
    out_2 = torch.empty([rows, channels], dtype=grad_a.dtype, device=grad_a.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        grad = torch.where(
            relu_out[tile_r, tile_c].to(torch.float32) <= 0.0,
            fill[()].to(torch.float32),
            grad_a[tile_r, tile_c].to(torch.float32)
            + grad_b[tile_r, tile_c].to(torch.float32),
        )
        centered_1 = bn_input_1[tile_r, tile_c].to(torch.float32) - mean_1[tile_c]
        scale_1 = invstd_1[tile_c]
        projection_1 = dot_sum_1[tile_c] * inv_count * (scale_1 * scale_1)
        y_1 = grad - centered_1 * projection_1
        y_1 = y_1 - grad_sum_1[tile_c] * inv_count
        centered_2 = bn_input_2[tile_r, tile_c].to(torch.float32) - mean_2[tile_c]
        scale_2 = invstd_2[tile_c]
        projection_2 = dot_sum_2[tile_c] * inv_count * (scale_2 * scale_2)
        y_2 = grad - centered_2 * projection_2
        y_2 = y_2 - grad_sum_2[tile_c] * inv_count
        y_1 = y_1 * (scale_1 * weight_1[tile_c])
        y_2 = y_2 * (scale_2 * weight_2[tile_c])
        out_1[tile_r, tile_c] = y_1.to(out_1.dtype)
        out_2[tile_r, tile_c] = y_2.to(out_2.dtype)
    return out_1, out_2


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_a, grad_b, relu_out, fill, bn_input_1, mean_1, invstd_1, weight_1 = inputs[:8]
    bn_input_2, mean_2, invstd_2, weight_2 = inputs[8:12]
    n, c, h, w = relu_out.shape
    rows = n * h * w

    def flat(t: torch.Tensor) -> torch.Tensor:
        return t.permute(0, 2, 3, 1).view(rows, c)

    mean_1_c = mean_1.view(c)
    mean_2_c = mean_2.view(c)
    dot_partial_1, grad_partial_1, dot_partial_2, grad_partial_2 = (
        relu_two_bn_bwd_partial_sums(
            flat(relu_out),
            fill,
            flat(grad_a),
            flat(grad_b),
            flat(bn_input_1),
            mean_1_c,
            flat(bn_input_2),
            mean_2_c,
            ROWS_PER_SPLIT,
        )
    )
    dot_sum_1, weight_grad_1 = bn_bwd_dot_sum_weight_grad(dot_partial_1, invstd_1)
    grad_sum_1 = bn_bwd_grad_sum(grad_partial_1)
    grad_sum_2 = bn_bwd_grad_sum(grad_partial_2)
    dot_sum_2, weight_grad_2 = bn_bwd_dot_sum_weight_grad(dot_partial_2, invstd_2)
    grad_input_1, grad_input_2 = relu_two_bn_bwd_grad_inputs(
        flat(relu_out),
        fill,
        flat(grad_a),
        flat(grad_b),
        flat(bn_input_1),
        mean_1_c,
        dot_sum_1,
        invstd_1,
        grad_sum_1,
        flat(bn_input_2),
        mean_2_c,
        dot_sum_2,
        invstd_2,
        grad_sum_2,
        weight_1,
        weight_2,
        6.228077168367346e-07,
    )
    grad_input_1 = grad_input_1.view(n, h, w, c).permute(0, 3, 1, 2)
    grad_input_2 = grad_input_2.view(n, h, w, c).permute(0, 3, 1, 2)
    return (
        grad_sum_1,
        weight_grad_1,
        grad_input_1,
        grad_sum_2,
        weight_grad_2,
        grad_input_2,
    )
