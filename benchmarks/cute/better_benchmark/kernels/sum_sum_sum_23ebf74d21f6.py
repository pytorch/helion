"""better-benchmark repro sum_sum_sum_23ebf74d21f6 (torchbench/train/BERT_pytorch).

The backward of BERT_pytorch's hand-written LayerNorm,
``a_2 * (x - mean) / (std + eps) + b_2``, behind a three-way gradient add and
in front of two dropout backwards, feeding the backward of the linear layer
before it. With the upstream gradient ``g = (g0 + g1) + g2`` (three bf16
``[rows, H]`` tensors added in fp32, ``rows = B*T``), the fp32 weight ``a_2``
``[H]``, the fp32 centered activations ``xc`` and residual gradient ``res``
``[B, T, H]``, the fp32 per-row ``std`` ``[B, T, 1]``, the 0-d fp32 ``fill``
and the boolean dropout masks ``keep_0`` and ``keep_1`` ``[B, T, H]``:

- ``sum(g, (0, 1))`` and ``sum(g / (std + 1e-6) * xc, (0, 1))`` in fp32 (the
  LayerNorm bias and weight gradients),
- with ``gw = g / (std + 1e-6) * a_2``, ``std_grad = sum(-g * (a_2 * xc /
  (std + 1e-6) / (std + 1e-6)), -1)`` and ``mean_grad = sum(-gw, -1)``, the
  input gradient behind the first dropout, in fp32:
  ``y = (res + gw + where(std == 0, fill, std_grad / (std * 2)) *
  0.002607561929595828 * xc + mean_grad / 768) * (keep_0 *
  1.1111111111111112)`` (``768`` and ``0.002607561929595828 = 2 / 767`` are
  graph literals, the hidden size of the captured BERT and the factor of its
  unbiased standard deviation's derivative),
- ``y * (keep_1 * 1.1111111111111112)`` in bf16 as ``[rows, H]``, and its
  transposed view,
- the column sum of that bf16 tensor in fp32.

Inductor emits five kernels in six launches:

- ``triton_red_fused_add_convert_element_type_div_mul_sum_view_0``: the first
  level of the split reductions of the bias and weight gradients over the
  rows: blocks of ``ROWS_PER_SPLIT = 128`` consecutive rows write their
  per-column partials of ``g`` and of ``g / (std + 1e-6) * xc`` to two fp32
  ``[rows / 128, H]`` workspaces.
- ``triton_per_fused_add_convert_element_type_sum_view_1``, launched once per
  workspace: sums the partials per column.
- ``triton_per_fused_add_convert_element_type_div_eq_expand_mul_neg_sum_view_where_2``:
  a persistent reduction over ``H`` per row: recomputes ``g``, takes the two
  row sums and stores ``y`` in fp32 and the second dropout's product in bf16.
- ``triton_red_fused_convert_element_type_mul_sum_view_3``: the first level
  of the split reduction of the bf16 output over the rows, blocks of 128 rows
  again, into an fp32 ``[rows / 128, H]`` workspace.
- ``triton_per_fused_convert_element_type_mul_sum_view_4``: sums those
  partials per column.

As in Inductor (no ``emulate_precision_casts``), the graph's bf16 values
between the loads and the stores stay in fp32: ``y`` and the second mask's
scale (``keep_1`` in bf16 times 1.1111111111111112, which eager rounds to
1.109375) are multiplied in fp32 and rounded once at the bf16 store, and the
bf16 round trip of the last column sum is skipped.

Inductor's fp fusion contracts two products of ``y`` with their adds: ``gw``
with ``res`` (``mean_grad`` still sums the rounded ``gw``) and the ``std``
term's product with ``xc``. The port states both with ``torch.addcmul``. With
one nonzero gradient per row, so that each row sum has one term, the Triton
backend's ``y`` then equals Inductor's bit for bit. CuTe's compiler also
contracts ``mean_grad * (1 / 768)`` with its add, where Inductor's kernel
adds the rounded product: about 0.3% of the elements of ``y`` differ from
Inductor's there, by one rounding fewer.

The split divides the rows evenly at the repro's shape point, so the split
kernels read ``[splits, rows_per_split, H]`` views of the dense inputs and sum
a whole dim of their views.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split of the looped reductions over the rows for shape point
# 6b5bc342: 16 blocks of 128 rows.
ROWS_PER_SPLIT = 128


@helion.kernel(static_shapes=True)
def bias_weight_grad_partials(
    grad_0: torch.Tensor,
    grad_1: torch.Tensor,
    grad_2: torch.Tensor,
    std: torch.Tensor,
    centered: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # grad_0, grad_1, grad_2 (bf16), centered (fp32):
    # [splits, rows_per_split, hidden] views of the [rows, hidden] /
    # [batch, seq, hidden] inputs; std: [splits, rows_per_split], a view of
    # [batch, seq, 1].
    splits, rows_per_split, hidden = grad_0.shape
    bias_partial = torch.empty(
        [splits, hidden], dtype=torch.float32, device=grad_0.device
    )
    weight_partial = torch.empty(
        [splits, hidden], dtype=torch.float32, device=grad_0.device
    )
    for tile_s, tile_h in hl.tile([splits, hidden]):
        g = (
            grad_0[tile_s, :, tile_h].to(torch.float32)
            + grad_1[tile_s, :, tile_h].to(torch.float32)
        ) + grad_2[tile_s, :, tile_h].to(torch.float32)
        bias_partial[tile_s, tile_h] = torch.sum(g, dim=1)
        normalized = g / (std[tile_s, :][:, :, None] + 1e-06)
        weight_partial[tile_s, tile_h] = torch.sum(
            normalized * centered[tile_s, :, tile_h], dim=1
        )
    return bias_partial, weight_partial


@helion.kernel(static_shapes=True)
def partial_column_sum(partial: torch.Tensor) -> torch.Tensor:
    splits, hidden = partial.shape
    out = torch.empty([hidden], dtype=torch.float32, device=partial.device)
    for tile_h in hl.tile(hidden):
        out[tile_h] = torch.sum(partial[:, tile_h], dim=0)
    return out


@helion.kernel(static_shapes=True)
def layernorm_bwd_dropout(
    grad_0: torch.Tensor,
    grad_1: torch.Tensor,
    grad_2: torch.Tensor,
    std: torch.Tensor,
    weight: torch.Tensor,
    centered: torch.Tensor,
    residual: torch.Tensor,
    fill: torch.Tensor,
    keep_0: torch.Tensor,
    keep_1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # grad_0, grad_1, grad_2 (bf16): [rows, hidden]; centered, residual (fp32)
    # and keep_0, keep_1 (bool): [rows, hidden] views of [batch, seq, hidden];
    # std: [rows], a view of [batch, seq, 1]; weight: [hidden]; fill: 0-d.
    rows, hidden = grad_0.shape
    grad_input = torch.empty([rows, hidden], dtype=torch.float32, device=grad_0.device)
    grad_dropout = torch.empty([rows, hidden], dtype=grad_0.dtype, device=grad_0.device)
    for tile_r in hl.tile(rows):
        g = (
            grad_0[tile_r, :].to(torch.float32) + grad_1[tile_r, :].to(torch.float32)
        ) + grad_2[tile_r, :].to(torch.float32)
        s = std[tile_r]
        denom = s[:, None] + 1e-06
        w = weight[None, :]
        xc = centered[tile_r, :]
        normalized = g / denom
        gw = normalized * w
        std_grad = torch.sum(-g * (((w * xc) / denom) / denom), dim=-1)
        mean_grad = torch.sum(-gw, dim=-1)
        std_term = torch.where(s == 0, fill[()], std_grad / (s * 2))
        # res + gw + std_term * (2 / 767) * xc as Inductor's kernel computes
        # it: fp fusion contracts both products with their adds,
        # fma(normalized, w, res), while mean_grad sums the rounded gw, and
        # fma(std_term * (2 / 767), xc, res + gw).
        y = torch.addcmul(residual[tile_r, :], normalized, w)
        y = torch.addcmul(y, (std_term * 0.002607561929595828)[:, None], xc)
        y = y + (mean_grad / 768)[:, None]
        y = y * (keep_0[tile_r, :].to(torch.float32) * 1.1111111111111112)
        grad_input[tile_r, :] = y
        # The graph rounds y and the scaled mask to bf16 before this product;
        # Inductor multiplies them in fp32 and rounds once at the store.
        kept = keep_1[tile_r, :].to(torch.float32) * 1.1111111111111112
        grad_dropout[tile_r, :] = (y * kept).to(grad_dropout.dtype)
    return grad_input, grad_dropout


@helion.kernel(static_shapes=True)
def grad_column_partials(grad_blocks: torch.Tensor) -> torch.Tensor:
    # grad_blocks: [splits, rows_per_split, hidden] bf16, a view of the
    # [rows, hidden] gradient.
    splits, rows_per_split, hidden = grad_blocks.shape
    partial = torch.empty(
        [splits, hidden], dtype=torch.float32, device=grad_blocks.device
    )
    for tile_s, tile_h in hl.tile([splits, hidden]):
        partial[tile_s, tile_h] = torch.sum(
            grad_blocks[tile_s, :, tile_h].to(torch.float32), dim=1
        )
    return partial


@helion.kernel(static_shapes=True)
def grad_column_sum(partial: torch.Tensor) -> torch.Tensor:
    # The graph rounds this sum to bf16 and back; Inductor keeps it in fp32.
    splits, hidden = partial.shape
    out = torch.empty([hidden], dtype=torch.float32, device=partial.device)
    for tile_h in hl.tile(hidden):
        out[tile_h] = torch.sum(partial[:, tile_h], dim=0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_0, grad_1, grad_2, weight, centered, std, residual, fill, keep_0, keep_1 = (
        inputs[:10]
    )
    batch, seq, hidden = inputs[10]  # _shape_param_0 = [batch, seq, hidden]
    rows = batch * seq
    splits = rows // ROWS_PER_SPLIT
    bias_partial, weight_partial = bias_weight_grad_partials(
        grad_0.view(splits, ROWS_PER_SPLIT, hidden),
        grad_1.view(splits, ROWS_PER_SPLIT, hidden),
        grad_2.view(splits, ROWS_PER_SPLIT, hidden),
        std.view(splits, ROWS_PER_SPLIT),
        centered.view(splits, ROWS_PER_SPLIT, hidden),
    )
    bias_grad = partial_column_sum(bias_partial)
    weight_grad = partial_column_sum(weight_partial)
    grad_input, grad_dropout = layernorm_bwd_dropout(
        grad_0,
        grad_1,
        grad_2,
        std.view(rows),
        weight,
        centered.view(rows, hidden),
        residual.view(rows, hidden),
        fill,
        keep_0.view(rows, hidden),
        keep_1.view(rows, hidden),
    )
    column_sum = grad_column_sum(
        grad_column_partials(grad_dropout.view(splits, ROWS_PER_SPLIT, hidden))
    )
    return (
        bias_grad,
        weight_grad,
        grad_input.view(batch, seq, hidden),
        grad_dropout,
        grad_dropout.permute(1, 0),
        column_sum,
    )
