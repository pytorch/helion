"""better-benchmark repro sum_59fc6f384249 (timm beit_base_patch16_224).

The backward of a BEiT attention block's ``qkv`` split: the bf16 gradients of
the query, the key and the value (``[B, heads, T, head_dim]``, each the
permuted view of a contiguous ``[B, T, heads, head_dim]`` buffer) are
concatenated to the gradient of the ``qkv`` linear layer's output,
``[B*T, 3 * heads * head_dim]`` with the query's columns first (the graph's
``cat``, ``view``, ``permute`` and contiguous ``clone``). It is returned with
its transposed view, together with the fp32 column sums over the rows of the
query's and the value's thirds (BEiT's ``qkv`` has a query and a value bias
and no key bias). Inductor emits three kernels:

- ``triton_poi_fused_cat_clone_permute_view_0``: the concatenation. Inductor
  indexes it as one flat dimension that runs over the three gradients one
  after another, each in its memory order: an element is one load of each
  gradient masked to that gradient's range of the ``cat`` dim, merged with
  two ``where`` and stored in bf16 at ``[row, part * width + column]`` of the
  contiguous output. The port tiles the same space as ``[3, B*T, width]``
  (``width = heads * head_dim``) with the same masked loads.
- ``triton_red_fused_cat_clone_permute_sum_view_1``: the first level of a
  split column sum over all ``3 * width`` columns. The rows of the bf16
  concatenation are cut into blocks of ``rows_per_split`` (383) rows, the
  last one partial, and a looped reduction writes each block's per-column sum
  to an fp32 ``[splits, 3 * width]`` workspace.
- ``triton_red_fused_cat_clone_convert_element_type_permute_sum_view_2``: a
  reduction of the partial sums per column into the fp32 ``[3 * width]``
  bias gradient, whose first and last thirds are the outputs. As in Inductor
  (no ``emulate_precision_casts``), the graph's bf16 round trip of that sum
  stays in fp32.

The split is Inductor's at shape point 96e55468: 66 blocks of 383 rows (25216
rows). Elsewhere the port keeps 383-row blocks. The blocks are not whole
tensor dims (the last one is partial), so the split kernel loops over a
block's rows with an explicit ``hl.tile`` and masked loads, as Inductor's
looped split reduction does.

The port allocates the concatenation on the host and passes the first kernel
its ``[3, B*T, width]`` permuted view, the order in which Inductor's flat
index runs over it.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point 96e55468: blocks of 383 rows (66 of them).
ROWS_PER_SPLIT = 383

# The graph's literal slices of the bias gradient: ``slice(sum, 0, 0, 768)``
# and ``slice(sum, 0, 1536, 2304)``.
QUERY_BIAS = slice(0, 768)
VALUE_BIAS = slice(1536, 2304)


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
def column_partial_sums(
    grad: torch.Tensor, rows_per_split: hl.constexpr
) -> torch.Tensor:
    # grad: [rows, hidden] bf16; returns the per-column sums of each block of
    # rows_per_split rows as fp32 [splits, hidden].
    rows, hidden = grad.shape
    splits = (rows + rows_per_split - 1) // rows_per_split
    partials = torch.empty([splits, hidden], dtype=torch.float32, device=grad.device)
    for tile_s, tile_c in hl.tile([splits, hidden]):
        total = hl.zeros([tile_s, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows_per_split):
            row = tile_s.index[:, None] * rows_per_split + tile_r.index[None, :]
            valid = (row < rows) & (tile_r.index[None, :] < rows_per_split)
            mask = valid[:, :, None]
            values = hl.load(grad, [row, tile_c], extra_mask=mask).to(torch.float32)
            values = torch.where(mask, values, 0.0)
            total = total + torch.sum(values, dim=1)
        partials[tile_s, tile_c] = total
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
    parts = 3
    width = hidden // parts
    # Before the first launch: the gradients' [B, T, heads * head_dim] memory
    # order; an input laid out otherwise has no such view.
    grad_q, grad_k, grad_v = (
        g.permute(0, 2, 1, 3).view(1, rows, width) for g in (grad_q, grad_k, grad_v)
    )
    cat = torch.empty([rows, parts, width], dtype=grad_q.dtype, device=grad_q.device)
    cat_qkv(grad_q, grad_k, grad_v, cat.permute(1, 0, 2))
    grad = cat.view(rows, hidden)
    partials = column_partial_sums(grad, ROWS_PER_SPLIT)
    bias_grad = sum_partials(partials)
    return grad, grad.permute(1, 0), bias_grad[QUERY_BIAS], bias_grad[VALUE_BIAS]
