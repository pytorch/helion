"""better-benchmark repro sum_sum_sum_836354f50614 (hf Blenderbot, M2M100, MBart, OPT, Pegasus, XGLM; training).

A step of these models' training backward: a LayerNorm backward added to
another gradient of the same activations (the graph reads like a block's
skip connection). The upstream gradient ``g`` of the LayerNorm output is the
sum of three bf16 ``[rows, hidden]`` contributions (``rows = batch * seq``),
``(g0 + g1) + g2`` in fp32, and the normalized input is recomputed from the
saved fp32 LayerNorm input ``x`` ``[batch, seq, hidden]`` and the fp32
per-row ``mean`` and ``rstd`` ``[batch, seq, 1]``:
``x_hat = (x - mean) * rstd``. With the fp32 LayerNorm weight ``w``
``[hidden]`` and the fp32 gradient ``residual`` ``[batch, seq, hidden]``:

- ``sum(g * x_hat, (0, 1))`` and ``sum(g, (0, 1))`` in fp32 (the LayerNorm
  weight and bias gradients),
- ``sum_1 = sum(g * w, -1)`` and ``sum_2 = sum(g * w * x_hat, -1)``,
- the summed gradient ``residual + rstd / 2560 * ((g * w * 2560 - sum_1) -
  x_hat * sum_2)`` in fp32 (``2560`` is the graph literal, the hidden size
  of the captured Blenderbot, at every shape point).

Inductor emits two kernels and finishes the two column sums with ATen
reductions:

- ``triton_per_fused_add_convert_element_type_mul_sub_sum_view_0``: a
  mix-order reduction (the ``triton_`` launches in the dump are Inductor's
  benchmarking candidates for the split size): each program owns
  ``RSPLIT_SIZE = 8`` consecutive rows and loops over them in row blocks,
  summing the three gradient contributions, computing ``x_hat`` and the two
  per-row persistent reductions over ``hidden`` into two fp32 ``[rows]``
  buffers, and accumulating the per-column partials of ``g * x_hat`` and
  ``g`` over its rows, which it stores to its rows of the two
  ``[rows / 8, hidden]`` halves of one fp32 ``[2, rows / 8, hidden]``
  workspace.
- Inductor's wrapper then sums each half of the workspace over its rows with
  an ATen ``workspace.sum(dim=0)``; the port does each of the two column sums
  with a launch of ``sum_gradient_partials``, on a view of the half, instead
  of on the host.
- ``triton_poi_fused_add_convert_element_type_div_mul_sub_view_1``: the
  pointwise summed gradient, from ``g`` recomputed from its three
  contributions, the weight, the two per-row sums, ``x_hat`` recomputed from
  ``x``, ``mean`` and ``rstd``, and ``residual``, stored in fp32. The graph's
  ``div(rstd, 2560)`` is a multiply by the literal's reciprocal in Inductor's
  kernel, as a division by a literal is in the port.

The split divides the rows evenly at every shape point of the repro, so the
reduction reads ``[splits, rows_per_split, hidden]`` views of the dense
inputs.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's mix-order reduction split at shape point 13570cda: 8 rows per
# workspace row (4096 rows -> two [512, 2560] workspace halves).
RSPLIT_SIZE = 8


@helion.kernel(static_shapes=True)
def layernorm_bwd_row_sums_partials(
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    grad_c: torch.Tensor,
    weight: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # grad_a, grad_b, grad_c (bf16) and x (fp32):
    # [splits, rows_per_split, hidden] and mean, rstd:
    # [splits, rows_per_split], views of the [rows, hidden] /
    # [batch, seq, hidden] and [batch, seq, 1] inputs; weight: [hidden].
    # workspace[0] holds the weight-gradient partials and workspace[1] the
    # bias-gradient partials, as in Inductor's workspace.
    splits, rows_per_split, hidden = grad_a.shape
    row_sum = torch.empty(
        [splits, rows_per_split], dtype=torch.float32, device=grad_a.device
    )
    row_dot = torch.empty(
        [splits, rows_per_split], dtype=torch.float32, device=grad_a.device
    )
    workspace = torch.empty(
        [2, splits, hidden], dtype=torch.float32, device=grad_a.device
    )
    for tile_s in hl.tile(splits):
        weight_acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        bias_acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows_per_split):
            g = (
                grad_a[tile_s, tile_r, :].to(torch.float32)
                + grad_b[tile_s, tile_r, :].to(torch.float32)
            ) + grad_c[tile_s, tile_r, :].to(torch.float32)
            gw = g * weight[None, None, :]
            xh = (x[tile_s, tile_r, :] - mean[tile_s, tile_r][:, :, None]) * rstd[
                tile_s, tile_r
            ][:, :, None]
            row_sum[tile_s, tile_r] = torch.sum(gw, dim=-1)
            row_dot[tile_s, tile_r] = torch.sum(gw * xh, dim=-1)
            weight_acc = weight_acc + torch.sum(g * xh, dim=1)
            bias_acc = bias_acc + torch.sum(g, dim=1)
        workspace[0, tile_s, :] = weight_acc
        workspace[1, tile_s, :] = bias_acc
    return row_sum, row_dot, workspace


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
def layernorm_bwd_residual(
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    grad_c: torch.Tensor,
    weight: torch.Tensor,
    row_sum: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    row_dot: torch.Tensor,
    residual: torch.Tensor,
    norm_size: hl.constexpr,
) -> torch.Tensor:
    # grad_a, grad_b, grad_c (bf16), x and residual (fp32): [rows, hidden];
    # weight: [hidden]; row_sum, mean, rstd, row_dot: [rows] fp32. Returns
    # the summed gradient in fp32 [rows, hidden].
    rows, hidden = grad_a.shape
    out = torch.empty([rows, hidden], dtype=torch.float32, device=grad_a.device)
    for tile_r, tile_h in hl.tile([rows, hidden]):
        g = (
            grad_a[tile_r, tile_h].to(torch.float32)
            + grad_b[tile_r, tile_h].to(torch.float32)
        ) + grad_c[tile_r, tile_h].to(torch.float32)
        gw = g * weight[tile_h]
        centered = gw * norm_size - row_sum[tile_r][:, None]
        r = rstd[tile_r][:, None]
        xh = (x[tile_r, tile_h] - mean[tile_r][:, None]) * r
        out[tile_r, tile_h] = residual[tile_r, tile_h] + (r / norm_size) * (
            centered - xh * row_dot[tile_r][:, None]
        )
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_a, grad_b, grad_c, weight, x, mean, rstd, residual = inputs[:8]
    batch, seq, hidden = inputs[8]  # _shape_param_0 = [batch, seq, hidden]
    rows = batch * seq
    splits = rows // RSPLIT_SIZE
    row_sum, row_dot, workspace = layernorm_bwd_row_sums_partials(
        grad_a.view(splits, RSPLIT_SIZE, hidden),
        grad_b.view(splits, RSPLIT_SIZE, hidden),
        grad_c.view(splits, RSPLIT_SIZE, hidden),
        weight,
        x.view(splits, RSPLIT_SIZE, hidden),
        mean.view(splits, RSPLIT_SIZE),
        rstd.view(splits, RSPLIT_SIZE),
    )
    weight_grad = sum_gradient_partials(workspace[0])
    bias_grad = sum_gradient_partials(workspace[1])
    grad_residual = layernorm_bwd_residual(
        grad_a,
        grad_b,
        grad_c,
        weight,
        row_sum.view(rows),
        x.view(rows, hidden),
        mean.view(rows),
        rstd.view(rows),
        row_dot.view(rows),
        residual.view(rows, hidden),
        2560,
    )
    return weight_grad, bias_grad, grad_residual.view(batch, seq, hidden)
