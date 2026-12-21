"""better-benchmark repro sum_sum_sum_5fbbe8587abc (hf/train/MobileBertForMaskedLM).

MobileBERT training backward: the graph reads like the backward of a NoNorm
layer (``y = x * w + b``) whose upstream gradient is the sum of two gradients
of the same activations, feeding the backward of the linear layer before it.
With the bf16 gradient ``g`` ``[rows, hidden]`` (``rows = batch * seq``), the
fp32 gradient ``other`` ``[batch, seq, hidden]``, the fp32 NoNorm input ``x``
``[batch, seq, hidden]`` and the fp32 NoNorm weight ``w`` ``[hidden]``:
``add = other + g``, the NoNorm bias and weight gradients
``sum(add, (0, 1))`` and ``sum(add * x, (0, 1))`` in fp32, the NoNorm input
gradient ``add * w`` in fp32 as ``[batch, seq, hidden]`` and in bf16 as
``[rows, hidden]`` with its transposed view, and the fp32 column sums of that
input gradient over the rows (the bias gradient of the linear layer).
Inductor emits three kernels in four launches:

- ``triton_red_fused_add_convert_element_type_mul_sum_view_0``: the first
  level of the three split column sums, fused with the pointwise work: a
  looped reduction over each block of ``ROWS_PER_SPLIT = 128`` consecutive
  rows stores ``add * w`` in fp32 and in bf16 and writes the block's
  per-column sums of ``add``, of ``add * x`` and of ``add * w`` to three fp32
  ``[rows / 128, hidden]`` workspaces.
- ``triton_red_fused_add_convert_element_type_sum_view_1``, launched twice: a
  looped reduction of the partials of ``add`` and then of ``add * x`` per
  column into the fp32 ``[hidden]`` outputs.
- ``triton_red_fused_convert_element_type_sum_view_2``: the same reduction of
  the partials of ``add * w``.

As in Inductor (no ``emulate_precision_casts``), the math stays in fp32
between loads and stores: the last column sum adds the fp32 products
``add * w`` of the first kernel (the graph sums their bf16 roundings), and
the graph's bf16 round trip of that sum is not materialized.

The split divides the rows evenly at the repro's shape point, so the first
kernel reads ``[splits, rows_per_split, hidden]`` views of the dense inputs
and sums a whole dim of its views.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split of the column sums over the rows at shape point f62c5e26:
# 256 blocks of 128 rows (32768 rows -> [256, 128] workspaces).
ROWS_PER_SPLIT = 128


@helion.kernel(static_shapes=True)
def nonorm_bwd_column_partials(
    other: torch.Tensor,
    grad: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # other, x (fp32) and grad (bf16): [splits, rows_per_split, hidden] views
    # of the [batch, seq, hidden] / [rows, hidden] inputs; weight: [hidden].
    splits, rows_per_split, hidden = grad.shape
    bias_partials = torch.empty(
        [splits, hidden], dtype=torch.float32, device=grad.device
    )
    weight_partials = torch.empty(
        [splits, hidden], dtype=torch.float32, device=grad.device
    )
    grad_input = torch.empty(
        [splits, rows_per_split, hidden], dtype=torch.float32, device=grad.device
    )
    grad_input_lowp = torch.empty(
        [splits, rows_per_split, hidden], dtype=grad.dtype, device=grad.device
    )
    column_partials = torch.empty(
        [splits, hidden], dtype=torch.float32, device=grad.device
    )
    for tile_s, tile_h in hl.tile([splits, hidden]):
        add = other[tile_s, :, tile_h] + grad[tile_s, :, tile_h].to(torch.float32)
        bias_partials[tile_s, tile_h] = torch.sum(add, dim=1)
        weight_partials[tile_s, tile_h] = torch.sum(add * x[tile_s, :, tile_h], dim=1)
        scaled = add * weight[tile_h][None, None, :]
        grad_input[tile_s, :, tile_h] = scaled
        grad_input_lowp[tile_s, :, tile_h] = scaled.to(grad_input_lowp.dtype)
        # Inductor sums the fp32 products, not their bf16 roundings.
        column_partials[tile_s, tile_h] = torch.sum(scaled, dim=1)
    return (
        bias_partials,
        weight_partials,
        grad_input,
        grad_input_lowp,
        column_partials,
    )


@helion.kernel(static_shapes=True)
def sum_gradient_partials(partials: torch.Tensor) -> torch.Tensor:
    # partials: [splits, hidden] fp32; returns their per-column sum as fp32
    # [hidden].
    splits, hidden = partials.shape
    out = torch.empty([hidden], dtype=torch.float32, device=partials.device)
    for tile_h in hl.tile(hidden):
        out[tile_h] = torch.sum(partials[:, tile_h], dim=0)
    return out


@helion.kernel(static_shapes=True)
def sum_column_partials(partials: torch.Tensor) -> torch.Tensor:
    # partials: [splits, hidden] fp32; returns their per-column sum as fp32
    # [hidden]. The graph rounds this sum to bf16 and back; Inductor keeps it
    # in fp32.
    splits, hidden = partials.shape
    out = torch.empty([hidden], dtype=torch.float32, device=partials.device)
    for tile_h in hl.tile(hidden):
        out[tile_h] = torch.sum(partials[:, tile_h], dim=0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad, other, x, weight = inputs[:4]
    grad_input_shape = inputs[4]  # _shape_param_0 = [batch, seq, hidden]
    bias_grad_shape = inputs[5]  # _shape_param_1 = [hidden]
    weight_grad_shape = inputs[6]  # _shape_param_2 = [hidden]
    rows, hidden = inputs[7]  # _shape_param_3 = [batch * seq, hidden]
    column_sum_shape = inputs[8]  # _shape_param_4 = [hidden]
    splits = rows // ROWS_PER_SPLIT
    (
        bias_partials,
        weight_partials,
        grad_input,
        grad_input_lowp,
        column_partials,
    ) = nonorm_bwd_column_partials(
        other.view(splits, ROWS_PER_SPLIT, hidden),
        grad.view(splits, ROWS_PER_SPLIT, hidden),
        x.view(splits, ROWS_PER_SPLIT, hidden),
        weight,
    )
    bias_grad = sum_gradient_partials(bias_partials)
    weight_grad = sum_gradient_partials(weight_partials)
    column_sum = sum_column_partials(column_partials)
    grad_input_lowp = grad_input_lowp.view(rows, hidden)
    return (
        bias_grad.view(bias_grad_shape),
        grad_input.view(grad_input_shape),
        weight_grad.view(weight_grad_shape),
        grad_input_lowp,
        grad_input_lowp.permute(1, 0),
        column_sum.view(column_sum_shape),
    )
