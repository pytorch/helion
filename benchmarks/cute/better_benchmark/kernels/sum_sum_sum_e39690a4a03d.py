"""better-benchmark repro sum_sum_sum_e39690a4a03d (hf MobileBertForMaskedLM training).

The backward of one of MobileBERT's ``NoNorm`` layers (``x * weight + bias``),
whose upstream gradient is the sum of four gradients of the same activations,
feeding the backward of the linear layer before it. With the fp32 gradient
``other`` ``[B, T, H]``, the three bf16 gradients ``g_a``, ``g_b``, ``g_c``
``[rows, H]`` (``rows = B*T``), the fp32 layer input ``x`` ``[B, T, H]`` and
the fp32 ``weight`` ``[H]``: ``g = ((other + g_a) + g_b) + g_c`` in fp32,

- ``sum(g, (0, 1))`` and ``sum(g * x, (0, 1))`` in fp32 (the bias and weight
  gradients),
- the input gradient ``g * weight`` in fp32 ``[B, T, H]``, and rounded to
  bf16 as ``[rows, H]`` with its transposed view,
- the column sum of the input gradient over the rows in fp32.

Inductor emits three kernels in four launches:

- ``triton_red_fused_add_convert_element_type_mul_sum_view_0``: the first
  level of the three split reductions over the rows, fused with the
  pointwise work. For every block of ``ROWS_PER_SPLIT = 128`` consecutive
  rows and every column, a looped reduction over the block's rows loads the
  four gradients and ``x``, stores ``g * weight`` in fp32 and in bf16, and
  sums ``g``, ``g * x`` and ``g * weight`` in fp32; the three partials go to
  three fp32 ``[rows / 128, H]`` workspaces. The third sum reads the fp32
  product, not the bf16 values the kernel stores (the graph sums the bf16
  tensor; no ``emulate_precision_casts``).
- ``triton_red_fused_add_convert_element_type_sum_view_1``, launched twice:
  sums the partials of ``g``, then those of ``g * x``, per column.
- ``triton_red_fused_convert_element_type_sum_view_2``: sums the partials of
  ``g * weight`` per column. Like Inductor, the graph's bf16 round trip of
  this sum stays in fp32.

The split divides the rows evenly at the repro's shape point, so the first
kernel reads ``[splits, rows_per_split, H]`` views of the dense inputs and
sums a whole dim of its views.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split of the reductions over the rows for shape point 2394756c:
# 256 blocks of 128 rows.
ROWS_PER_SPLIT = 128


@helion.kernel(static_shapes=True)
def nonorm_bwd_column_partials(
    other: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    grad_c: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # other, x (fp32), grad_a, grad_b, grad_c (bf16):
    # [splits, rows_per_split, hidden] views of the [batch, seq, hidden] /
    # [rows, hidden] inputs; weight: [hidden].
    splits, rows_per_split, hidden = other.shape
    bias_partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    weight_partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    grad_input = torch.empty(
        [splits, rows_per_split, hidden], dtype=torch.float32, device=x.device
    )
    grad_input_lowp = torch.empty(
        [splits, rows_per_split, hidden], dtype=grad_a.dtype, device=x.device
    )
    column_partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s, tile_h in hl.tile([splits, hidden]):
        g = other[tile_s, :, tile_h] + grad_a[tile_s, :, tile_h].to(torch.float32)
        g = g + grad_b[tile_s, :, tile_h].to(torch.float32)
        g = g + grad_c[tile_s, :, tile_h].to(torch.float32)
        bias_partial[tile_s, tile_h] = torch.sum(g, dim=1)
        weight_partial[tile_s, tile_h] = torch.sum(g * x[tile_s, :, tile_h], dim=1)
        y = g * weight[tile_h]
        grad_input[tile_s, :, tile_h] = y
        grad_input_lowp[tile_s, :, tile_h] = y.to(grad_input_lowp.dtype)
        column_partial[tile_s, tile_h] = torch.sum(y, dim=1)
    return bias_partial, weight_partial, grad_input, grad_input_lowp, column_partial


@helion.kernel(static_shapes=True)
def partial_column_sum(partial: torch.Tensor) -> torch.Tensor:
    # partial: [splits, hidden] fp32, the partials of g or of g * x.
    splits, hidden = partial.shape
    out = torch.empty([hidden], dtype=torch.float32, device=partial.device)
    for tile_h in hl.tile(hidden):
        out[tile_h] = torch.sum(partial[:, tile_h], dim=0)
    return out


@helion.kernel(static_shapes=True)
def grad_column_sum(partial: torch.Tensor) -> torch.Tensor:
    # partial: [splits, hidden] fp32, the partials of g * weight. The graph
    # rounds this sum to bf16 and back; Inductor keeps it in fp32.
    splits, hidden = partial.shape
    out = torch.empty([hidden], dtype=torch.float32, device=partial.device)
    for tile_h in hl.tile(hidden):
        out[tile_h] = torch.sum(partial[:, tile_h], dim=0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_a, other, grad_b, grad_c, x, weight = inputs[:6]
    batch, seq, hidden = inputs[6]  # _shape_param_0 = [batch, seq, hidden]
    bias_grad_shape = inputs[9]  # _shape_param_3 = [hidden]
    weight_grad_shape = inputs[10]  # _shape_param_4 = [hidden]
    rows_shape = inputs[11]  # _shape_param_5 = [batch * seq, hidden]
    column_sum_shape = inputs[12]  # _shape_param_6 = [hidden]
    splits = batch * seq // ROWS_PER_SPLIT

    def blocks(t: torch.Tensor) -> torch.Tensor:
        return t.view(splits, ROWS_PER_SPLIT, hidden)

    bias_partial, weight_partial, grad_input, grad_input_lowp, column_partial = (
        nonorm_bwd_column_partials(
            blocks(other),
            blocks(grad_a),
            blocks(grad_b),
            blocks(grad_c),
            blocks(x),
            weight,
        )
    )
    bias_grad = partial_column_sum(bias_partial)
    weight_grad = partial_column_sum(weight_partial)
    column_sum = grad_column_sum(column_partial)
    grad_input_lowp = grad_input_lowp.view(rows_shape)
    return (
        bias_grad.view(bias_grad_shape),
        grad_input.view(batch, seq, hidden),
        weight_grad.view(weight_grad_shape),
        grad_input_lowp,
        grad_input_lowp.permute(1, 0),
        column_sum.view(column_sum_shape),
    )
