"""better-benchmark repro sum_e93685de7228 (hf GPT-2: DistillGPT2, GPT2ForSequenceClassification).

The backward of a GPT-2 attention block's query/key/value split: the bf16
gradients of the query, the key and the value (``[B, heads, T, head_dim]``,
each the permuted view of a contiguous ``[B, T, heads * head_dim]`` buffer)
are concatenated along the last dim to the gradient of the ``c_attn``
layer's output, returned as ``[B*T, 3 * heads * head_dim]`` together with
its fp32 column sums over the rows (the layer's bias gradient). The graph
concatenates ``[arg0_1, arg2_1, arg1_1]``. Inductor emits three kernels:

- ``triton_poi_fused_cat_permute_view_0``: a pointwise kernel over the dense
  ``[B*T, 3 * width]`` concatenation (``width = heads * head_dim``), indexed
  as one flat dimension with ``column = index % (3 * width)`` and
  ``row = index // (3 * width)``. An element is one load of each gradient
  masked to that gradient's column range, merged with two ``where`` and
  stored in bf16. The port tiles the same storage as ``[B*T, 3 * width]``
  (the gradients are ``[B*T, width]`` views) with the same masked loads.
- ``triton_red_fused_cat_permute_sum_view_1``: the first level of a split
  column sum. The rows of the bf16 concatenation are cut into blocks of
  ``ROWS_PER_SPLIT`` (128) rows, and a looped reduction writes each block's
  per-column sum to an fp32 ``[splits, 3 * width]`` workspace.
- ``triton_per_fused_cat_convert_element_type_permute_sum_view_2``: a
  persistent reduction of the partial sums per column into the fp32
  ``[3 * width]`` output. As in Inductor (no ``emulate_precision_casts``),
  the graph's bf16 round trip of that sum stays in fp32.

The split is Inductor's at shape point ce8e60c0: 64 blocks of 128 rows (8192
rows). The blocks divide the rows evenly there, so the split kernel reads a
``[splits, rows_per_split, 3 * width]`` view of the concatenation and sums a
whole dim of it; ``forward()`` rejects row counts the blocks do not divide.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point ce8e60c0: blocks of 128 rows (64 of them).
ROWS_PER_SPLIT = 128


@helion.kernel(static_shapes=True)
def cat_qkv(
    grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor
) -> torch.Tensor:
    # grad_q, grad_k, grad_v: [rows, width_i] bf16, views of the inputs in
    # their memory order. Returns cat([grad_q, grad_k, grad_v], 1).
    rows, k_start = grad_q.shape
    v_start = k_start + grad_k.size(1)
    hidden = v_start + grad_v.size(1)
    out = torch.empty([rows, hidden], dtype=grad_q.dtype, device=grad_q.device)
    for tile_r, tile_c in hl.tile([rows, hidden]):
        c = tile_c.index
        from_q = (c < k_start)[None, :]
        from_k = ((c >= k_start) & (c < v_start))[None, :]
        from_v = (c >= v_start)[None, :]
        q = hl.load(grad_q, [tile_r, tile_c], extra_mask=from_q).to(torch.float32)
        k = hl.load(grad_k, [tile_r, c - k_start], extra_mask=from_k).to(torch.float32)
        v = hl.load(grad_v, [tile_r, c - v_start], extra_mask=from_v).to(torch.float32)
        merged = torch.where(from_q, q, torch.where(from_k, k, v))
        out[tile_r, tile_c] = merged.to(out.dtype)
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
    # The graph's cat([view, view_2, view_1], 2): arg0_1, arg2_1, arg1_1.
    grad_q, grad_v, grad_k = inputs[:3]
    rows, hidden = inputs[6]  # _shape_param_3 = [B*T, 3 * heads * head_dim]
    bias_grad_shape = inputs[7]  # _shape_param_4 = [3 * heads * head_dim]
    if rows % ROWS_PER_SPLIT != 0:
        raise ValueError(f"{rows} rows are not whole blocks of {ROWS_PER_SPLIT}")
    # Before the first launch: the gradients' [B*T, heads * head_dim] memory
    # order; an input laid out otherwise has no such view.
    grad_q, grad_k, grad_v = (
        g.permute(0, 2, 1, 3).view(rows, -1) for g in (grad_q, grad_k, grad_v)
    )
    grad = cat_qkv(grad_q, grad_k, grad_v)
    partials = column_partial_sums(
        grad.view(rows // ROWS_PER_SPLIT, ROWS_PER_SPLIT, hidden)
    )
    bias_grad = sum_partials(partials)
    return grad.view(rows, hidden), bias_grad.view(bias_grad_shape)
