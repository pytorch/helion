"""better-benchmark repro sum_sum_sum_56a68a521d26 (hf/train/YituTechConvBert).

ConvBert training backward from a LayerNorm output back through the
LayerNorm and the dropout of the sublayer before it. The upstream gradient
``g`` of the LayerNorm output is the sum of six contributions: an fp32
``[batch, seq, hidden]`` one, four bf16 ``[rows, hidden]`` ones
(``rows = batch * seq``) and a bf16 ``[batch, hidden, seq]`` one (the
gradient of the span-based convolution's input, permuted to
``[batch, seq, hidden]``):
``((((g_fp32 + g_a) + g_b) + g_conv) + g_c) + g_d`` in fp32. With the fp32
LayerNorm weight ``w`` ``[hidden]``, the saved fp32 normalized input
``x_hat`` ``[batch, seq, hidden]``, the fp32 per-row ``scale``
``[batch, seq, 1]`` and the bool dropout mask ``keep``:

- ``sum_1 = sum(g * w, -1)`` and ``sum_2 = sum(g * w * x_hat, -1)``,
- the LayerNorm input gradient
  ``grad_in = scale * ((g * w * 768 - sum_1) - x_hat * sum_2)`` in fp32
  (``768`` is the graph literal, the hidden size of the captured ConvBert),
- ``sum(g * x_hat, (0, 1))`` and ``sum(g, (0, 1))`` in fp32 (the LayerNorm
  weight and bias gradients),
- the dropout backward ``grad_in * (keep * 1.1111111111111112)`` in bf16 as
  ``[rows, hidden]``, and its transposed view,
- the fp32 column sum of that bf16 tensor over the rows (the bias gradient of
  the linear layer before the dropout).

Inductor emits four kernels and finishes two of the sums with ATen
reductions:

- ``triton_poi_fused_add_convert_element_type_permute_view_0``: pointwise
  ``g`` into an fp32 ``[batch, seq, hidden]`` buffer. The kernel runs over
  the buffer in two dimensions (rows and hidden), takes the batch and the
  sequence position from the row (``row // seq``, ``row % seq``) and reads,
  per element, the fp32 contribution and the four bf16 ``[rows, hidden]``
  ones at the output's position and the convolution's at
  ``s + seq * h + seq * hidden * b``. The port indexes the permuted
  ``[batch, seq, hidden]`` view of the convolution's gradient directly,
  tiling the three dimensions of the output (the other contributions are
  ``[batch, seq, hidden]`` views as in the graph), with the same six loads
  and the same store.
- ``triton_per_fused_convert_element_type_mul_sub_sum_1``: a mix-order
  reduction (the ``triton_`` launches in the dump are Inductor's benchmarking
  candidates for the split size): each program owns ``RSPLIT_SIZE = 8``
  consecutive rows and loops over them in row blocks, computing the two
  per-row persistent reductions of ``g * w`` over ``hidden``, storing the
  LayerNorm input gradient and the dropout backward, and accumulating the
  per-column partials of ``g * x_hat`` and ``g`` over its rows, which it
  stores to its rows of the two ``[rows / 8, hidden]`` halves of one fp32
  ``[2, rows / 8, hidden]`` workspace.
- Inductor's wrapper then sums each half of the workspace over its rows with
  an ATen ``workspace.sum(dim=0)``; the port does each of the two column sums
  with a launch of ``sum_gradient_partials`` instead of on the host.
- ``triton_red_fused_convert_element_type_mul_sum_view_2``: the first level
  of a split column sum of the bf16 dropout backward: a looped reduction
  writes the per-column sum of each of 128 blocks of ``rows / 128`` (128)
  rows to an fp32 ``[128, hidden]`` workspace.
- ``triton_red_fused_convert_element_type_mul_sum_view_3``: a looped
  reduction of those partials per column into the fp32 ``[hidden]`` output.

As in Inductor (no ``emulate_precision_casts``), the math stays in fp32
between loads and stores: the dropout backward multiplies the fp32
``grad_in`` by the fp32 scaled mask and rounds once to bf16 (the graph rounds
``grad_in`` and the scaled mask to bf16 first), and the graph's bf16 round
trip of the last column sum is not materialized.

Inductor's fp fusion contracts both products of the input gradient with their
subtractions, ``fma(g * w, 768, -sum_1)`` and ``fma(-x_hat, sum_2, .)``,
which the port states with ``torch.add`` with ``alpha`` and
``torch.addcmul``. Written as products and subtractions, at the default
configs the Triton backend rounds both products and the CuTe backend the
first (768 is not a power of two), and the rms error of the fp32 input
gradient is 1.1 times Inductor's; stated, a row whose two sums come out as
Inductor's is Inductor's in every element.

Both splits divide the rows evenly at the repro's shape point, so the
reductions read ``[splits, rows_per_split, hidden]`` views of the dense
buffers, and the split column sum sums a whole dim of its view.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's mix-order reduction split at shape point 730e8332: 8 rows per
# workspace row (16384 rows -> two [2048, 768] workspace halves).
RSPLIT_SIZE = 8
# Inductor's split of the dropout-backward column sum at that shape point:
# 128 blocks of rows / 128 (128) rows.
COLUMN_SUM_SPLITS = 128


@helion.kernel(static_shapes=True)
def summed_grad(
    grad_fp32: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    grad_conv: torch.Tensor,
    grad_c: torch.Tensor,
    grad_d: torch.Tensor,
) -> torch.Tensor:
    # grad_fp32 (fp32) and grad_a, grad_b, grad_c, grad_d (bf16):
    # [batch, seq, hidden], contiguous (views of the [rows, hidden] inputs);
    # grad_conv: [batch, seq, hidden] bf16, the permuted view of the
    # [batch, hidden, seq] input.
    batch, seq, hidden = grad_fp32.shape
    out = torch.empty(
        [batch, seq, hidden], dtype=torch.float32, device=grad_fp32.device
    )
    for tile_b, tile_s, tile_h in hl.tile([batch, seq, hidden]):
        g = grad_fp32[tile_b, tile_s, tile_h] + grad_a[tile_b, tile_s, tile_h].to(
            torch.float32
        )
        g = g + grad_b[tile_b, tile_s, tile_h].to(torch.float32)
        g = g + grad_conv[tile_b, tile_s, tile_h].to(torch.float32)
        g = g + grad_c[tile_b, tile_s, tile_h].to(torch.float32)
        g = g + grad_d[tile_b, tile_s, tile_h].to(torch.float32)
        out[tile_b, tile_s, tile_h] = g
    return out


@helion.kernel(static_shapes=True)
def layernorm_bwd_dropout_partials(
    grad: torch.Tensor,
    weight: torch.Tensor,
    x_hat: torch.Tensor,
    scale: torch.Tensor,
    keep: torch.Tensor,
    norm_size: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # weight: [hidden]; grad, x_hat (fp32) and keep (bool):
    # [splits, rows_per_split, hidden] and scale: [splits, rows_per_split],
    # views of the [batch, seq, hidden] and [batch, seq, 1] buffers.
    # workspace[0] holds the weight-gradient partials and workspace[1] the
    # bias-gradient partials, as in Inductor's workspace.
    splits, rows_per_split, hidden = grad.shape
    grad_input = torch.empty(
        [splits, rows_per_split, hidden], dtype=torch.float32, device=grad.device
    )
    grad_dropout = torch.empty(
        [splits, rows_per_split, hidden], dtype=torch.bfloat16, device=grad.device
    )
    workspace = torch.empty(
        [2, splits, hidden], dtype=torch.float32, device=grad.device
    )
    for tile_s in hl.tile(splits):
        weight_acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        bias_acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows_per_split):
            g = grad[tile_s, tile_r, :]
            xh = x_hat[tile_s, tile_r, :]
            gw = g * weight[None, None, :]
            row_sum = torch.sum(gw, dim=-1, keepdim=True)
            row_dot = torch.sum(gw * xh, dim=-1, keepdim=True)
            # (gw * 768 - row_sum) - xh * row_dot as Inductor's kernel computes
            # it: fp fusion contracts both products with their subtractions,
            # fma(gw, 768, -row_sum) and fma(-xh, row_dot, .).
            centered = torch.add(-row_sum, gw, alpha=norm_size)
            grad_in = scale[tile_s, tile_r][:, :, None] * torch.addcmul(
                centered, xh, -row_dot
            )
            grad_input[tile_s, tile_r, :] = grad_in
            kept = keep[tile_s, tile_r, :].to(torch.float32) * 1.1111111111111112
            grad_dropout[tile_s, tile_r, :] = (grad_in * kept).to(grad_dropout.dtype)
            weight_acc = weight_acc + torch.sum(g * xh, dim=1)
            bias_acc = bias_acc + torch.sum(g, dim=1)
        workspace[0, tile_s, :] = weight_acc
        workspace[1, tile_s, :] = bias_acc
    return grad_input, grad_dropout, workspace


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
    # [rows, hidden] dropout backward; returns each block's per-column sum
    # as fp32 [splits, hidden].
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
    grad_a, grad_fp32, grad_b, grad_conv, grad_c, grad_d = inputs[:6]
    weight, x_hat, scale, keep = inputs[6:10]
    batch, seq, hidden = inputs[10]  # _shape_param_0 = [batch, seq, hidden]
    rows, _ = inputs[14]  # _shape_param_4 = [batch * seq, hidden]
    bias_grad_shape = inputs[15]  # _shape_param_5 = [hidden]
    splits = rows // RSPLIT_SIZE
    grad = summed_grad(
        grad_fp32,
        grad_a.view(batch, seq, hidden),
        grad_b.view(batch, seq, hidden),
        grad_conv.permute(0, 2, 1),
        grad_c.view(batch, seq, hidden),
        grad_d.view(batch, seq, hidden),
    )
    grad_input, grad_dropout, workspace = layernorm_bwd_dropout_partials(
        grad.view(splits, RSPLIT_SIZE, hidden),
        weight,
        x_hat.view(splits, RSPLIT_SIZE, hidden),
        scale.view(splits, RSPLIT_SIZE),
        keep.view(splits, RSPLIT_SIZE, hidden),
        768,
    )
    weight_grad = sum_gradient_partials(workspace[0])
    norm_bias_grad = sum_gradient_partials(workspace[1])
    grad_dropout = grad_dropout.view(rows, hidden)
    partials = column_partial_sums(
        grad_dropout.view(COLUMN_SUM_SPLITS, rows // COLUMN_SUM_SPLITS, hidden)
    )
    linear_bias_grad = sum_column_partials(partials)
    return (
        grad_input.view(batch, seq, hidden),
        weight_grad,
        norm_bias_grad,
        grad_dropout,
        grad_dropout.permute(1, 0),
        linear_bias_grad.view(bias_grad_shape),
    )
