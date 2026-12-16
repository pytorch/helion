"""better-benchmark repro sum_sum_sum_127fc8edd5da (hf/train/DistilBertForMaskedLM).

DistilBERT training backward: the backward of a LayerNorm whose upstream
gradient is the sum of two gradients of the same activations, feeding the
backward of the linear layer before it. With the bf16 gradient ``g``
``[rows, hidden]`` (``rows = batch * seq``), the fp32 gradient ``other``
``[batch, seq, hidden]``, the fp32 LayerNorm weight ``w`` ``[hidden]``, the
fp32 normalized input ``x_hat`` ``[batch, seq, hidden]`` and an fp32 per-row
factor ``scale`` ``[batch, seq, 1]``: ``add = other + g``,
``sum_1 = sum(add * w, -1)``, ``sum_2 = sum(add * w * x_hat, -1)``, the
LayerNorm input gradient
``scale * ((add * w * 768 - sum_1) - x_hat * sum_2)`` in fp32 (``768`` is the
graph literal) and in bf16 as ``[rows, hidden]`` with its transposed view,
the LayerNorm weight and bias gradients ``sum(add * x_hat, (0, 1))`` and
``sum(add, (0, 1))`` in fp32, and the fp32 column sums of the bf16 input
gradient over the rows (the bias gradient of the linear layer). Inductor
emits three kernels and finishes two of the sums with ATen reductions:

- ``triton_per_fused_add_convert_element_type_mul_sub_sum_view_0``: a
  mix-order reduction (the ``triton_`` launches in the dump are Inductor's
  benchmarking candidates for the split size): each program owns
  ``RSPLIT_SIZE = 8`` consecutive rows and loops over them in row blocks,
  computing the two per-row persistent reductions over ``hidden``, storing
  the LayerNorm input gradient in fp32 and in bf16, and accumulating the
  per-column partials of the weight and bias gradients over its rows, which
  it stores to its rows of the two ``[rows / 8, hidden]`` halves of one fp32
  ``[2, rows / 8, hidden]`` workspace.
- Inductor's wrapper then sums each half of the workspace over its rows
  with an ATen ``workspace.sum(dim=0)``; the port does each of the two
  column sums with a launch of ``sum_gradient_partials``, on a view of the
  half, instead of on the host.
- ``triton_red_fused_convert_element_type_sum_view_1``: the first level of a
  split column sum of the bf16 input gradient: a looped reduction writes the
  per-column sum of each block of ``ROWS_PER_SPLIT = 128`` consecutive rows
  to an fp32 ``[rows / 128, hidden]`` workspace.
- ``triton_red_fused_convert_element_type_sum_view_2``: a looped reduction
  of those partials per column into the fp32 ``[hidden]`` output. Like
  Inductor, the graph's bf16 round trip of this sum stays in fp32.

Both splits divide the rows evenly at the repro's shape point, so the
kernels read ``[splits, rows_per_split, hidden]`` views of the dense inputs,
and the split reduction sums a whole dim of its view.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's mix-order reduction split at shape point 953b9872: 8 rows per
# workspace row (32768 rows -> two [4096, 768] workspace halves).
RSPLIT_SIZE = 8
# Inductor's split of the input-gradient column sum at that shape point:
# 256 blocks of 128 rows.
ROWS_PER_SPLIT = 128


@helion.kernel(static_shapes=True)
def layernorm_bwd_partials(
    other: torch.Tensor,
    grad: torch.Tensor,
    weight: torch.Tensor,
    x_hat: torch.Tensor,
    scale: torch.Tensor,
    norm_size: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # weight: [hidden]; other, x_hat (fp32) and grad (bf16):
    # [splits, rows_per_split, hidden] and scale: [splits, rows_per_split],
    # views of the [batch, seq, hidden] / [rows, hidden] and [batch, seq, 1]
    # inputs. workspace[0] holds the weight-gradient partials and
    # workspace[1] the bias-gradient partials, as in Inductor's workspace.
    splits, rows_per_split, hidden = grad.shape
    grad_input = torch.empty(
        [splits, rows_per_split, hidden], dtype=torch.float32, device=grad.device
    )
    grad_input_lowp = torch.empty(
        [splits, rows_per_split, hidden], dtype=grad.dtype, device=grad.device
    )
    workspace = torch.empty(
        [2, splits, hidden], dtype=torch.float32, device=grad.device
    )
    for tile_s in hl.tile(splits):
        weight_acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        bias_acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows_per_split):
            g = other[tile_s, tile_r, :] + grad[tile_s, tile_r, :].to(torch.float32)
            xh = x_hat[tile_s, tile_r, :]
            gw = g * weight[None, None, :]
            row_sum = torch.sum(gw, dim=-1, keepdim=True)
            row_dot = torch.sum(gw * xh, dim=-1, keepdim=True)
            centered = gw * norm_size - row_sum
            total = scale[tile_s, tile_r][:, :, None] * (centered - xh * row_dot)
            grad_input[tile_s, tile_r, :] = total
            grad_input_lowp[tile_s, tile_r, :] = total.to(grad_input_lowp.dtype)
            weight_acc = weight_acc + torch.sum(g * xh, dim=1)
            bias_acc = bias_acc + torch.sum(g, dim=1)
        workspace[0, tile_s, :] = weight_acc
        workspace[1, tile_s, :] = bias_acc
    return grad_input, grad_input_lowp, workspace


@helion.kernel(static_shapes=True)
def sum_gradient_partials(partials: torch.Tensor) -> torch.Tensor:
    # partials: [splits, hidden] fp32, one half of the mix-order workspace;
    # returns its per-column sum as fp32 [hidden].
    splits, hidden = partials.shape
    out = torch.empty([hidden], dtype=torch.float32, device=partials.device)
    for tile_h in hl.tile(hidden):
        out[tile_h] = torch.sum(partials[:, tile_h], dim=0)
    return out


@helion.kernel(static_shapes=True)
def column_partial_sums(grad_rows: torch.Tensor) -> torch.Tensor:
    # grad_rows: [splits, rows_per_split, hidden] bf16, a view of the
    # [rows, hidden] input gradient; returns each block's per-column sum as
    # fp32 [splits, hidden].
    splits, rows_per_split, hidden = grad_rows.shape
    partials = torch.empty(
        [splits, hidden], dtype=torch.float32, device=grad_rows.device
    )
    for tile_s, tile_h in hl.tile([splits, hidden]):
        partials[tile_s, tile_h] = torch.sum(
            grad_rows[tile_s, :, tile_h].to(torch.float32), dim=1
        )
    return partials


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
    grad, other, weight, x_hat, scale = inputs[:5]
    grad_input_shape = inputs[5]  # _shape_param_0 = [batch, seq, hidden]
    rows, hidden = inputs[6]  # _shape_param_1 = [batch * seq, hidden]
    bias_grad_shape = inputs[7]  # _shape_param_2 = [hidden]
    splits = rows // RSPLIT_SIZE
    grad_input, grad_input_lowp, workspace = layernorm_bwd_partials(
        other.view(splits, RSPLIT_SIZE, hidden),
        grad.view(splits, RSPLIT_SIZE, hidden),
        weight,
        x_hat.view(splits, RSPLIT_SIZE, hidden),
        scale.view(splits, RSPLIT_SIZE),
        768,
    )
    weight_grad = sum_gradient_partials(workspace[0])
    norm_bias_grad = sum_gradient_partials(workspace[1])
    grad_input_lowp = grad_input_lowp.view(rows, hidden)
    partials = column_partial_sums(
        grad_input_lowp.view(rows // ROWS_PER_SPLIT, ROWS_PER_SPLIT, hidden)
    )
    linear_bias_grad = sum_column_partials(partials)
    return (
        grad_input.view(grad_input_shape),
        weight_grad,
        norm_bias_grad,
        grad_input_lowp,
        grad_input_lowp.permute(1, 0),
        linear_bias_grad.view(bias_grad_shape),
    )
