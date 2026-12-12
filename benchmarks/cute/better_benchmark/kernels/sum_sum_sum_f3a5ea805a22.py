"""better-benchmark repro sum_sum_sum_f3a5ea805a22 (hf Blenderbot, M2M100, MBart, Pegasus, XGLM; training).

The backward of a decoder block's ``LayerNorm(residual + dropout(h))`` and of
that dropout, feeding the backward of the linear layer before it. The
LayerNorm's normalized input is recomputed from the forward's tensors: with
the bf16 ``h`` ``[rows, H]`` (``rows = B*T``), the bool dropout mask ``keep``
and the fp32 ``residual`` ``[B, T, H]`` and the fp32 per-row ``mean`` and
``rstd`` ``[B, T, 1]``, ``x_hat = ((residual + keep * h *
1.1111111111111112) - mean) * rstd``. With the bf16 upstream gradient ``g``
``[rows, H]``, the fp32 LayerNorm weight ``w`` ``[H]`` and the fp32 gradient
``other`` ``[B, T, H]`` of the residual branch:

- ``sum(g * x_hat, (0, 1))`` and ``sum(g, (0, 1))`` in fp32 (the LayerNorm
  weight and bias gradients),
- ``add = other + rstd / 2560 * ((g * w * 2560 - sum(g * w, -1)) - x_hat *
  sum(g * w * x_hat, -1))`` in fp32 (``2560`` is the graph literal, the
  hidden size of the captured Blenderbot, at every shape point),
- the dropout backward ``add * (keep * 1.1111111111111112)`` in bf16 as
  ``[rows, H]``, and its transposed view,
- the column sum of that bf16 tensor in fp32.

Inductor emits four kernels and finishes two outputs with ATen reductions:

- ``triton_poi_fused_add_mul_sub_view_0``: the pointwise ``x_hat``, stored in
  fp32. Inductor indexes the dense tensors as one flat dimension and takes
  the row of ``mean`` and ``rstd`` with a division by ``H``; the port tiles
  the rows and the columns of ``[rows, H]`` views.
- ``triton_per_fused_add_convert_element_type_div_mul_sub_sum_view_1``: a
  mix-order reduction (the ``triton_`` launches in the dump are Inductor's
  benchmarking candidates for the split size): each program owns
  ``RSPLIT_SIZE = 8`` consecutive rows and loops over them in row blocks,
  computing the two per-row persistent reductions over ``H``, storing ``add``
  in fp32 and the dropout backward in bf16, and accumulating the per-column
  partials of ``g * x_hat`` and ``g`` over its rows, which it stores to its
  rows of the two halves of one fp32 ``[2, rows / 8, H]`` workspace.
- Inductor's wrapper then sums each half of the workspace over its rows with
  an ATen ``workspace.sum(dim=0)``; the port does these two column sums with
  two launches of a kernel, on views of the halves, instead of on the host.
- ``triton_red_fused_convert_element_type_mul_sum_view_2``: the first level
  of the split reduction of the bf16 dropout backward over the rows: blocks
  of ``ROWS_PER_SPLIT = 128`` consecutive rows write their per-column partial
  to an fp32 ``[rows / 128, H]`` workspace.
- ``triton_per_fused_convert_element_type_mul_sum_view_3``: sums those
  partials per column. Like Inductor, the graph's bf16 round trip of this sum
  stays in fp32.

As in Inductor (no ``emulate_precision_casts``), the math stays in fp32
between loads and stores: the dropped ``h`` is not rounded to bf16 before it
is added to the residual, and the dropout backward multiplies the fp32
``add`` by the fp32 scaled mask and rounds once to bf16 (the graph rounds
both to bf16 first).

Both splits divide the rows evenly at every shape point of the repro, so the
kernels read ``[splits, rows_per_split, H]`` views of the dense tensors, and
the split reduction sums a whole dim of its view.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's mix-order reduction split for shape point 1dd4e44b: 8 rows per
# workspace row (4096 rows -> a [2, 512, 2560] workspace).
RSPLIT_SIZE = 8
# Inductor's split of the looped reduction over the rows for this shape:
# 32 blocks of 128 rows.
ROWS_PER_SPLIT = 128


@helion.kernel(static_shapes=True)
def dropout_residual_normalize(
    residual: torch.Tensor,
    keep: torch.Tensor,
    hidden_in: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
) -> torch.Tensor:
    # residual (fp32), keep (bool): [rows, hidden] views of the
    # [batch, seq, hidden] inputs; hidden_in: [rows, hidden] bf16; mean, rstd:
    # [rows], views of [batch, seq, 1].
    rows, hidden = hidden_in.shape
    x_hat = torch.empty([rows, hidden], dtype=torch.float32, device=residual.device)
    for tile_r, tile_h in hl.tile([rows, hidden]):
        h = hidden_in[tile_r, tile_h].to(torch.float32)
        dropped = keep[tile_r, tile_h].to(torch.float32) * h
        y = residual[tile_r, tile_h] + dropped * 1.1111111111111112
        y = (y - mean[tile_r][:, None]) * rstd[tile_r][:, None]
        x_hat[tile_r, tile_h] = y
    return x_hat


@helion.kernel(static_shapes=True)
def layernorm_bwd_residual_dropout_partials(
    grad: torch.Tensor,
    weight: torch.Tensor,
    x_hat: torch.Tensor,
    other: torch.Tensor,
    rstd: torch.Tensor,
    keep: torch.Tensor,
    norm_size: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # grad (bf16), x_hat, other (fp32), keep (bool):
    # [splits, rows_per_split, hidden] views of the [rows, hidden] /
    # [batch, seq, hidden] tensors; weight: [hidden]; rstd:
    # [splits, rows_per_split], a view of [batch, seq, 1].
    # workspace: Inductor's [2, splits, hidden] buffer; half 0 holds the
    # partials of g * x_hat, half 1 those of g.
    splits, rows_per_split, hidden = grad.shape
    grad_sum = torch.empty(
        [splits, rows_per_split, hidden], dtype=torch.float32, device=grad.device
    )
    grad_dropout = torch.empty(
        [splits, rows_per_split, hidden], dtype=grad.dtype, device=grad.device
    )
    workspace = torch.empty(
        [2, splits, hidden], dtype=torch.float32, device=grad.device
    )
    for tile_s in hl.tile(splits):
        dot = hl.zeros([tile_s, hidden], dtype=torch.float32)
        total = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows_per_split):
            g = grad[tile_s, tile_r, :].to(torch.float32)
            gw = g * weight[None, None, :]
            xh = x_hat[tile_s, tile_r, :]
            r = rstd[tile_s, tile_r][:, :, None]
            row_sum = torch.sum(gw, dim=-1, keepdim=True)
            row_dot = torch.sum(gw * xh, dim=-1, keepdim=True)
            y = other[tile_s, tile_r, :] + (r / norm_size) * (
                (gw * norm_size - row_sum) - xh * row_dot
            )
            grad_sum[tile_s, tile_r, :] = y
            kept = keep[tile_s, tile_r, :].to(torch.float32) * 1.1111111111111112
            grad_dropout[tile_s, tile_r, :] = (y * kept).to(grad_dropout.dtype)
            dot = dot + torch.sum(g * xh, dim=1)
            total = total + torch.sum(g, dim=1)
        workspace[0, tile_s, :] = dot
        workspace[1, tile_s, :] = total
    return grad_sum, grad_dropout, workspace


@helion.kernel(static_shapes=True)
def workspace_column_sum(partial: torch.Tensor) -> torch.Tensor:
    # Inductor's ATen ``workspace.sum(dim=0)`` over one workspace half;
    # partial: [splits, hidden], a view of that half.
    splits, hidden = partial.shape
    out = torch.empty([hidden], dtype=torch.float32, device=partial.device)
    for tile_h in hl.tile(hidden):
        out[tile_h] = torch.sum(partial[:, tile_h], dim=0)
    return out


@helion.kernel(static_shapes=True)
def grad_column_partials(grad_blocks: torch.Tensor) -> torch.Tensor:
    # grad_blocks: [splits, rows_per_split, hidden] bf16, a view of the
    # [rows, hidden] dropout backward.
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
    grad, weight, hidden_in, keep, residual, mean, rstd, other = inputs[:8]
    batch, seq, hidden = inputs[8]  # _shape_param_0 = [batch, seq, hidden]
    column_sum_shape = inputs[11]  # _shape_param_3 = [hidden]
    rows = batch * seq
    x_hat = dropout_residual_normalize(
        residual.view(rows, hidden),
        keep.view(rows, hidden),
        hidden_in,
        mean.view(rows),
        rstd.view(rows),
    )
    splits = rows // RSPLIT_SIZE
    grad_sum, grad_dropout, workspace = layernorm_bwd_residual_dropout_partials(
        grad.view(splits, RSPLIT_SIZE, hidden),
        weight,
        x_hat.view(splits, RSPLIT_SIZE, hidden),
        other.view(splits, RSPLIT_SIZE, hidden),
        rstd.view(splits, RSPLIT_SIZE),
        keep.view(splits, RSPLIT_SIZE, hidden),
        2560,
    )
    weight_grad = workspace_column_sum(workspace[0])
    bias_grad = workspace_column_sum(workspace[1])
    grad_dropout = grad_dropout.view(rows, hidden)
    column_sum = grad_column_sum(
        grad_column_partials(
            grad_dropout.view(rows // ROWS_PER_SPLIT, ROWS_PER_SPLIT, hidden)
        )
    )
    return (
        weight_grad,
        bias_grad,
        grad_sum.view(batch, seq, hidden),
        grad_dropout,
        grad_dropout.permute(1, 0),
        column_sum.view(column_sum_shape),
    )
