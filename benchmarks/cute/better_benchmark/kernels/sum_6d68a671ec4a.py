"""better-benchmark repro sum_6d68a671ec4a (timm DeiT, ViT and MobileViT).

The backward of an attention block's ``qkv`` split: the bf16 gradients of the
query, the key and the value (``[B, heads, T, head_dim]``, each the permuted
view of a contiguous ``[B, T, heads, head_dim]`` buffer) are concatenated to
the gradient of the ``qkv`` linear layer's output,
``[B*T, 3 * heads * head_dim]`` with the query's columns first (the graph's
``cat``, ``view``, ``permute`` and contiguous ``clone``). It is returned with
its transposed view, together with its fp32 column sums over the rows (the
layer's bias gradient). Inductor emits three kernels:

- ``triton_poi_fused_cat_clone_permute_view_0``: the concatenation. Inductor
  indexes it as one flat dimension that runs over the three gradients one
  after another, each in its memory order: an element is one load of each
  gradient masked to that gradient's range of the ``cat`` dim, merged with
  two ``where`` and stored in bf16 at ``[row, part * width + column]`` of the
  contiguous output. The port tiles the same space as ``[3, B*T, width]``
  (``width = heads * head_dim``) with the same masked loads.
- ``triton_red_fused_cat_clone_permute_sum_view_1``: the first level of a
  split column sum. The rows of the bf16 concatenation are cut into blocks of
  ``ROWS_PER_SPLIT`` (384) rows, and a looped reduction writes each block's
  per-column sum to an fp32 ``[splits, 3 * width]`` workspace.
- ``triton_red_fused_cat_clone_convert_element_type_permute_sum_view_2``: a
  reduction of the partial sums per column into the fp32 ``[3 * width]``
  output. As in Inductor (no ``emulate_precision_casts``), the graph's bf16
  round trip of that sum stays in fp32.

The split is Inductor's at shape point ae8c34ef: 66 blocks of 384 rows (25344
rows). The blocks divide the rows evenly there, so the split kernel reads a
``[splits, rows_per_split, 3 * width]`` view of the concatenation and sums a
whole dim of it; ``forward()`` rejects row counts the blocks do not divide.

The port allocates the concatenation on the host and passes the first kernel
its ``[3, B*T, width]`` permuted view, the order in which Inductor's flat
index runs over it.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point ae8c34ef: blocks of 384 rows (66 of them).
ROWS_PER_SPLIT = 384


@helion.kernel(static_shapes=True)
def cat_qkv(
    grad_q: torch.Tensor,
    grad_k: torch.Tensor,
    grad_v: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    # grad_q, grad_k, grad_v: [1, rows, width] bf16, views of the inputs in
    # their memory order; out: [3, rows, width] bf16, the permuted view of
    # the contiguous [rows, 3, width] concatenation. Writes
    # cat([grad_q, grad_k, grad_v], 0).
    parts, rows, width = out.shape
    for tile_p, tile_r, tile_c in hl.tile([parts, rows, width]):
        p = tile_p.index
        from_q = (p < 1)[:, None, None]
        from_k = ((p >= 1) & (p < 2))[:, None, None]
        from_v = (p >= 2)[:, None, None]
        q = hl.load(grad_q, [tile_p, tile_r, tile_c], extra_mask=from_q).to(
            torch.float32
        )
        k = hl.load(grad_k, [p - 1, tile_r, tile_c], extra_mask=from_k).to(
            torch.float32
        )
        v = hl.load(grad_v, [p - 2, tile_r, tile_c], extra_mask=from_v).to(
            torch.float32
        )
        merged = torch.where(from_q, q, torch.where(from_k, k, v))
        out[tile_p, tile_r, tile_c] = merged.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def column_partial_sums(grad_rows: torch.Tensor) -> torch.Tensor:
    # grad_rows: [splits, rows_per_split, hidden] bf16, a view of the
    # [rows, hidden] gradient; returns each block's per-column sum as fp32
    # [splits, hidden].
    splits, rows_per_split, hidden = grad_rows.shape
    partials = torch.empty(
        [splits, hidden], dtype=torch.float32, device=grad_rows.device
    )
    for tile_s, tile_c in hl.tile([splits, hidden]):
        partials[tile_s, tile_c] = torch.sum(
            grad_rows[tile_s, :, tile_c].to(torch.float32), dim=1
        )
    return partials


@helion.kernel(static_shapes=True)
def sum_partials(partials: torch.Tensor) -> torch.Tensor:
    # partials: [splits, hidden] fp32; returns their per-column sum as fp32
    # [hidden].
    splits, hidden = partials.shape
    out = torch.empty([hidden], dtype=torch.float32, device=partials.device)
    for tile_c in hl.tile(hidden):
        out[tile_c] = torch.sum(partials[:, tile_c], dim=0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_q, grad_k, grad_v = inputs[:3]
    rows, hidden = inputs[5]  # _shape_param_2 = [B*T, 3 * heads * head_dim]
    bias_grad_shape = inputs[6]  # _shape_param_3 = [3 * heads * head_dim]
    parts = 3
    width = hidden // parts
    if rows % ROWS_PER_SPLIT != 0:
        raise ValueError(f"{rows} rows are not whole blocks of {ROWS_PER_SPLIT}")
    # Before the first launch: the gradients' [B, T, heads * head_dim] memory
    # order; an input laid out otherwise has no such view.
    grad_q, grad_k, grad_v = (
        g.permute(0, 2, 1, 3).view(1, rows, width) for g in (grad_q, grad_k, grad_v)
    )
    cat = torch.empty([rows, parts, width], dtype=grad_q.dtype, device=grad_q.device)
    cat_qkv(grad_q, grad_k, grad_v, cat.permute(1, 0, 2))
    grad = cat.view(rows, hidden)
    partials = column_partial_sums(
        grad.view(rows // ROWS_PER_SPLIT, ROWS_PER_SPLIT, hidden)
    )
    bias_grad = sum_partials(partials)
    return grad, grad.permute(1, 0), bias_grad.view(bias_grad_shape)
